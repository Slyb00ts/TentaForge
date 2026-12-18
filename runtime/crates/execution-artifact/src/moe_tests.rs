// =============================================================================
// File: moe_tests.rs
// Description: The routed-experts profile's codec tests: the profile body and the routed block against their independent goldens, OLMoE-1B-7B's tensor list rebuilt from the model's facts with its byte total recomputed independently, the rank-3 placement, the metadata encoded, finalized into a manifest and decoded back, and the refusals the amendment adds.
// Example: cargo test -p tenta-execution-artifact moe
// =============================================================================

use super::*;
use crate::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, ExecutionManifest, ResidentProfile,
    ResidentProfileKind, chunk_count, decode_resident_profile_body, resident_profiles,
};
use tenta_core_types::SchemaId;

const PROFILE_GOLDEN: &[u8] = include_bytes!("../goldens/routed-experts-v1.bin");
const BLOCK_GOLDEN: &[u8] = include_bytes!("../goldens/olmoe-routed-v6.bin");

fn hash(name: &str, value: u8) -> ContentHash {
    ContentHash::new(SchemaId::new(name, 1).expect("schema"), [value; 32])
}

fn profile() -> &'static ResidentProfile {
    resident_profiles()
        .expect("profiles")
        .iter()
        .find(|profile| profile.name == "routed-experts")
        .expect("the routed-experts profile is registered")
}

fn routed_binding() -> BindingSchemaExpectation {
    BindingSchemaExpectation {
        id: MOE_BINDING_SCHEMA_ID.to_owned(),
        version: MOE_BINDING_SCHEMA_VERSION,
        hash: ContentHash::new(
            SchemaId::new("binding-schema", 1).expect("schema"),
            MOE_BINDING_SCHEMA_DIGEST,
        ),
    }
}

/// The GGUF type codes of the test's own tables: `F32`, `Q4_K`, `Q6_K`.
const GGUF_F32: u32 = 0;
const Q4K: u32 = 3;
const Q6K: u32 = 4;

/// **Bytes of a tensor, from the GGUF type table** written out here, not read from the code under
/// test: `F32` four bytes a value; `Q4_K` 144 bytes and `Q6_K` 210 bytes a block of 256 values.
fn gguf_bytes(dimensions: &[u64], encoding: u32) -> u64 {
    let values: u64 = dimensions.iter().product();
    match encoding {
        GGUF_F32 => values * 4,
        Q4K => values / 256 * 144,
        Q6K => values / 256 * 210,
        _ => unreachable!("the test's table"),
    }
}

/// **OLMoE-1B-7B-0924-Instruct `Q4_K_M`'s tensor list, from the model's facts** (ADR-0066's header
/// table and the design note §2; the `Q6_K` layers are the file header's, read on 2026-11-05):
/// sixteen layers of `attn_q`, `attn_k`, `attn_output` (`Q4_K` `[2048, 2048]`), `attn_v` (`Q6_K` in
/// layers 0, 1, 4, 8, 11, 13, 14, 15, else `Q4_K`), `ffn_gate_exps` and `ffn_up_exps` (`Q4_K`
/// `[2048, 1024, 64]`), `ffn_down_exps` (`[1024, 2048, 64]`, `Q6_K` in layers 0, 1, 4, 7, 10, 13, 14,
/// 15, else `Q4_K`), the router `ffn_gate_inp` (`F32` `[2048, 64]`) and four `F32` norms of 2,048;
/// then the `Q4_K` embedding and the `Q6_K` head, both `[2048, 50304]`, and the `F32` output norm.
/// Spans are laid back to back in this order from offset 4,096.
fn olmoe_spans() -> Vec<MoeSourceSpan> {
    let attn_v_q6 = [0, 1, 4, 8, 11, 13, 14, 15];
    let down_q6 = [0, 1, 4, 7, 10, 13, 14, 15];
    let mut tensors: Vec<(String, Vec<u64>, u32)> = Vec::new();
    for layer in 0..16_u32 {
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        tensors.push((name("attn_q.weight"), vec![2048, 2048], Q4K));
        tensors.push((name("attn_k.weight"), vec![2048, 2048], Q4K));
        tensors.push((
            name("attn_v.weight"),
            vec![2048, 2048],
            if attn_v_q6.contains(&layer) { Q6K } else { Q4K },
        ));
        tensors.push((name("attn_output.weight"), vec![2048, 2048], Q4K));
        tensors.push((name("ffn_gate_exps.weight"), vec![2048, 1024, 64], Q4K));
        tensors.push((name("ffn_up_exps.weight"), vec![2048, 1024, 64], Q4K));
        tensors.push((
            name("ffn_down_exps.weight"),
            vec![1024, 2048, 64],
            if down_q6.contains(&layer) { Q6K } else { Q4K },
        ));
        tensors.push((name("ffn_gate_inp.weight"), vec![2048, 64], GGUF_F32));
        for norm in [
            "attn_norm.weight",
            "ffn_norm.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
        ] {
            tensors.push((name(norm), vec![2048], GGUF_F32));
        }
    }
    tensors.push(("token_embd.weight".to_owned(), vec![2048, 50304], Q4K));
    tensors.push(("output.weight".to_owned(), vec![2048, 50304], Q6K));
    tensors.push(("output_norm.weight".to_owned(), vec![2048], GGUF_F32));
    let mut offset = 4_096_u64;
    tensors
        .into_iter()
        .enumerate()
        .map(|(index, (name, dimensions, encoding))| {
            let length = gguf_bytes(&dimensions, encoding);
            let span = MoeSourceSpan {
                name,
                offset,
                length,
                dimensions,
                encoding,
                content_hash: hash("tentaforge-model-source", (index % 250 + 1) as u8),
            };
            offset += length;
            span
        })
        .collect()
}

fn admitted(spans: &[MoeSourceSpan]) -> AdmittedSourceDescriptor {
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

fn olmoe_shape() -> ModelShape {
    moe_shapes()[0]
}

fn olmoe_metadata(spans: &[MoeSourceSpan]) -> ResidentMetadata {
    moe_resident_metadata(
        MoeMetadata::olmoe(),
        olmoe_shape(),
        hash("model-snapshot", 9),
        &admitted(spans).identity,
        spans,
    )
    .expect("OLMoE metadata")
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

/// **The profile body is kind 11, recipe kind 11, the mixed profile's `Q4_K` and `Q6_K` rows, and
/// the independent golden byte for byte**; the kind runs schedule class 4, interleaves, and is not
/// the mixed recurrence schedule.
///
/// **Mutation caught.** Another kind code, recipe row or class; a body the Python packer did not
/// produce.
#[test]
fn the_routed_experts_profile_is_kind_eleven_on_schedule_class_four() {
    let profile = profile();
    assert_eq!(profile.version, 1);
    assert_eq!(profile.body, PROFILE_GOLDEN);
    let body = profile.decode_body().expect("profile body");
    assert_eq!(body.profile_kind, ResidentProfileKind::RoutedExperts);
    assert_eq!(body.recipes.len(), 1);
    assert_eq!(body.recipes[0].recipe_kind, 11);
    assert_eq!(body.recipes[0].formats, moe_format_recipes());
    let mixed = resident_profiles()
        .expect("profiles")
        .iter()
        .find(|candidate| candidate.name == "amd-qwen38-mixed")
        .expect("mixed")
        .decode_body()
        .expect("mixed body");
    assert_eq!(
        body.recipes[0].formats.as_slice(),
        &mixed.recipes[0].formats[1..],
        "the mixed profile's Q4_K and Q6_K rows, unchanged"
    );
    let kind = body.profile_kind;
    assert_eq!(kind.schedule_class(), MOE_SCHEDULE_CLASS);
    assert_eq!(MOE_SCHEDULE_CLASS, 4);
    assert!(kind.interleaves());
    assert!(!kind.is_mixed());
    assert_eq!(
        decode_resident_profile_body(PROFILE_GOLDEN).expect("golden"),
        body
    );
    // No other kind runs class 4.
    for code in 0..11 {
        let other = ResidentProfileKind::from_code(code).expect("registered kind");
        assert_ne!(other.schedule_class(), MOE_SCHEDULE_CLASS, "kind {code}");
    }
}

/// **The routed block is the independent golden** and decodes back to OLMoE's record, which the
/// codec admits; its counts are the ABI 40 shape block's.
#[test]
fn the_olmoe_routed_block_is_the_golden() {
    let block = MoeMetadata::olmoe();
    assert_eq!(block.to_bytes(), BLOCK_GOLDEN);
    assert_eq!(MoeMetadata::encoded_len(), BLOCK_GOLDEN.len());
    let mut reader = crate::Reader {
        bytes: BLOCK_GOLDEN,
        pos: 0,
    };
    assert_eq!(MoeMetadata::decode(&mut reader).expect("decoded"), block);
    block.admit().expect("OLMoE's record is admitted");
    assert_eq!(
        block.moe_shape(),
        MoeShape {
            expert_count: 64,
            top_k: 8,
            expert_width: 1024,
            shared_experts: 0,
            shared_width: 0,
            moe_layers: 16,
            shared_gate: false,
        }
    );
}

/// **OLMoE's tensors total 4,211,730,432 bytes, recomputed from the shapes and quant types** (the
/// figure ADR-0066 states from the file), and the routed-experts metadata of that list keeps every
/// source's bytes, places each expert tensor as 64 planes end to end, and lays the weights arena
/// out as the total less the `F32` constants: every plane is a whole number of 256 bytes, so no gap.
///
/// **Mutation caught.** A wrong block size, a plane length that is not `rows * steps * block`, an
/// expert count dropped from a length, a padded or gapped constructor.
#[test]
fn olmoe_tensors_total_their_file_bytes_and_place_as_expert_planes() {
    let spans = olmoe_spans();
    assert_eq!(spans.len(), 195);
    let total: u64 = spans.iter().map(|span| span.length).sum();
    assert_eq!(total, 4_211_730_432);
    // The same total by hand, term by term (design note §3.4).
    let q4_plane = 1024 * (2048 / 256) * 144_u64;
    let q6_down_plane = 2048 * (1024 / 256) * 210_u64;
    assert_eq!(q4_plane, 1_179_648);
    assert_eq!(q6_down_plane, 1_720_320);
    let experts = 16 * 64 * 2 * q4_plane + 8 * 64 * q4_plane + 8 * 64 * q6_down_plane;
    assert_eq!(experts, 3_900_702_720);
    let attention = 16 * 3 * 2_359_296 + 8 * 2_359_296 + 8 * 3_440_640_u64;
    let constants = 16 * (4 * 2048 * 4 + 2048 * 64 * 4) + 2048 * 4_u64;
    assert_eq!(
        experts + attention + 57_950_208 + 84_510_720 + constants,
        4_211_730_432
    );

    let metadata = olmoe_metadata(&spans);
    assert_eq!(metadata.sources.len(), 195);
    assert_eq!(
        metadata
            .sources
            .iter()
            .map(|source| source.source_byte_length)
            .sum::<u64>(),
        total
    );
    for source in &metadata.sources {
        if source.name.contains("_exps.") {
            // The rank-3 rule: one source, the record describing one plane.
            let [columns, rows, planes] = source.source_dimensions[..] else {
                panic!("{} is rank 3", source.name);
            };
            assert_eq!(planes, 64);
            assert_eq!(u64::from(source.destination_columns), columns);
            assert_eq!(u64::from(source.destination_rows), rows, "no padding row");
            assert_eq!(source.destination_row_padding, 0);
            assert_eq!(u64::from(source.destination_groups), rows / 32);
            let block = if source.source_encoding == Q6K {
                210
            } else {
                144
            };
            let plane = rows * (columns / 256) * block;
            assert_eq!(plane % 256, 0);
            assert_eq!(source.destination_length, planes * plane);
            assert_eq!(source.destination_length, source.source_byte_length);
            assert_eq!(
                source.destination_encoding,
                if source.source_encoding == Q6K { 8 } else { 7 }
            );
            assert_eq!(source.destination_offset % 256, 0);
        }
    }
    let (weights, metadata_offset) = moe_layout(&metadata).expect("layout");
    assert_eq!(weights, total - constants);
    assert_eq!(metadata_offset, constants);
    // The embedding is the mixed engine's row-major Q4_K gather; the head is interleaved Q6_K.
    let find = |name: &str| {
        metadata
            .sources
            .iter()
            .find(|source| source.name == name)
            .expect(name)
    };
    assert_eq!(find("token_embd.weight").destination_encoding, 3);
    assert_eq!(find("output.weight").destination_encoding, 8);
    // Constructor order: layer 0's planes first, the embedding last.
    assert_eq!(find("blk.0.attn_q.weight").destination_offset, 0);
    assert_eq!(
        find("token_embd.weight").destination_offset + find("token_embd.weight").destination_length,
        weights
    );
    assert_eq!(
        find("blk.0.ffn_gate_exps.weight").destination_offset,
        3 * 2_359_296 + 3_440_640
    );
}

/// **Every routed layer names roles 0-3 and 55-57, then 12-15 and the router 54**, in constructor
/// order, as `layer_kind` 5; the two regions hold the KV cache of every layer.
#[test]
fn routed_layers_name_the_expert_and_router_roles() {
    let metadata = olmoe_metadata(&olmoe_spans());
    assert_eq!(metadata.layers.len(), 16);
    for (ordinal, layer) in metadata.layers.iter().enumerate() {
        assert_eq!(layer.layer_ordinal as usize, ordinal);
        assert_eq!(layer.layer_kind, ROUTED_ATTENTION_LAYER);
        let planes: Vec<u32> = layer.planes.iter().map(|plane| plane.field_role).collect();
        let norms: Vec<u32> = layer.norms.iter().map(|norm| norm.field_role).collect();
        assert_eq!(planes, [0, 1, 2, 3, 55, 56, 57]);
        assert_eq!(norms, [12, 13, 14, 15, 54]);
        let router = &metadata.sources[layer.norms[4].source_index as usize];
        assert_eq!(router.name, format!("blk.{ordinal}.ffn_gate_inp.weight"));
        assert_eq!(router.source_dimensions, [2048, 64]);
        assert_eq!(router.destination_span, 1);
    }
    assert_eq!(metadata.schedule_class, 4);
    assert_eq!(metadata.metadata_version, 6);
    assert_eq!(metadata.regions.len(), 2);
    assert!(metadata.regions.iter().all(|region| region.state_role == 1));
}

/// **The metadata encodes under version 6 with the routed block in place, finalizes into a class-4
/// manifest under `decode-routed`, and both decode back** as a backend would read them.
#[test]
fn routed_metadata_and_manifest_round_trip() {
    let spans = olmoe_spans();
    let metadata = olmoe_metadata(&spans);
    let admitted = admitted(&spans);
    let snapshot = hash("model-snapshot", 9);
    let binding = routed_binding();
    let context = encode_context(&admitted, &snapshot, &binding);
    let bytes = metadata.encode(&context).expect("encoded");
    assert_eq!(&bytes[..27], MOE_METADATA_DOMAIN);
    assert_eq!(&bytes[27..31], &6_u32.to_le_bytes());
    // domain 27, version 4, snapshot 72, "olmoe" 2 + 5, shape 44, rope and epsilon 8, flag 1
    assert_eq!(&bytes[163..243], BLOCK_GOLDEN);
    let manifest =
        moe_manifest(&metadata, &bytes, profile(), &binding, leaves(&metadata)).expect("manifest");
    assert_eq!(manifest.schedule_class, 4);
    assert_eq!(manifest.binding_schema_id, "decode-routed");
    let decoded = ExecutionManifest::decode(&manifest.encode().expect("manifest bytes"))
        .expect("the manifest codec admits class 4");
    assert_eq!(decoded, manifest);
    let read = ResidentMetadata::decode(
        &bytes,
        &ResidentMetadataContext {
            manifest: Some(&decoded),
            ..encode_context(&admitted, &snapshot, &binding)
        },
    )
    .expect("decoded metadata");
    assert_eq!(read, metadata);
    assert_eq!(read.shape.moe, Some(MoeMetadata::olmoe().moe_shape()));
}

/// **The class-4 schedule hash is not a class-1 one**: the same manifest named class 1 derives
/// another schedule hash, and the manifest codec admits classes 0 to 5 and refuses 6.
#[test]
fn the_schedule_hash_names_class_four() {
    let spans = olmoe_spans();
    let metadata = olmoe_metadata(&spans);
    let admitted = admitted(&spans);
    let snapshot = hash("model-snapshot", 9);
    let binding = routed_binding();
    let bytes = metadata
        .encode(&encode_context(&admitted, &snapshot, &binding))
        .expect("encoded");
    let manifest =
        moe_manifest(&metadata, &bytes, profile(), &binding, leaves(&metadata)).expect("manifest");
    let mut class_one = manifest.clone();
    class_one.schedule_class = 1;
    let class_one = class_one.with_derived_hashes().expect("rehashed");
    assert_ne!(class_one.schedule_hash, manifest.schedule_hash);
    // Class 5 is the routed-stream schedule since the ADR-0016 amendment of 2026-11-12 and 6 VoxCPM2's since the
    // amendment of 2026-12-18; the first class past the grammar is 7.
    let mut class_seven = manifest;
    class_seven.schedule_class = 7;
    let class_seven = class_seven.with_derived_hashes().expect("rehashed");
    assert!(ExecutionManifest::decode(&class_seven.encode().unwrap_or_default()).is_err());
}

/// **Roles 54 to 60 are refused under every other kind**, and the reserved shared-expert roles 58
/// to 60 under this one too.
#[test]
fn routed_roles_are_refused_under_every_other_kind() {
    for code in 0..11 {
        let kind = ResidentProfileKind::from_code(code).expect("kind");
        for role in 54..=60 {
            assert!(
                super::super::expected_name_for_role(0, role, kind).is_err(),
                "kind {code} role {role}"
            );
            for layer_kind in 0..6 {
                let (planes, norms) = super::super::expected_roles(kind, layer_kind);
                assert!(!planes.contains(&role) && !norms.contains(&role));
            }
        }
    }
    for role in SHARED_EXPERT_ROLES {
        assert!(role_suffix(role).is_err(), "role {role} is reserved");
    }
}

/// **The routed block and a routed shape are refused under another profile**, and version 6 is
/// refused without its block.
#[test]
fn the_routed_block_is_refused_under_another_profile() {
    let spans = olmoe_spans();
    let metadata = olmoe_metadata(&spans);
    let admitted = admitted(&spans);
    let snapshot = hash("model-snapshot", 9);
    let binding = routed_binding();
    let mixed = resident_profiles()
        .expect("profiles")
        .iter()
        .find(|candidate| candidate.name == "amd-qwen38-mixed")
        .expect("mixed");
    let context = ResidentMetadataContext {
        profile: mixed,
        ..encode_context(&admitted, &snapshot, &binding)
    };
    let error = metadata.encode(&context).expect_err("refused");
    assert!(error.to_string().contains("routed block"), "{error}");
    let mut no_block = metadata;
    no_block.moe = None;
    assert!(
        no_block
            .encode(&encode_context(&admitted, &snapshot, &binding))
            .is_err()
    );
}

/// **A routed-experts manifest is bound to `decode-routed`**: `decode-v1`, another version or
/// another hash is refused by the metadata codec and by the manifest builder.
#[test]
fn another_binding_schema_is_refused() {
    let spans = olmoe_spans();
    let metadata = olmoe_metadata(&spans);
    let admitted = admitted(&spans);
    let snapshot = hash("model-snapshot", 9);
    let decoder = BindingSchemaExpectation {
        id: "decode-v1".to_owned(),
        version: 1,
        hash: hash("binding-schema", 3),
    };
    let mut other_version = routed_binding();
    other_version.version = 2;
    let mut other_hash = routed_binding();
    other_hash.hash = hash("binding-schema", 3);
    for binding in [decoder, other_version, other_hash] {
        let error = metadata
            .encode(&encode_context(&admitted, &snapshot, &binding))
            .expect_err("refused");
        assert!(error.to_string().contains("decode-routed"), "{error}");
        assert!(moe_manifest(&metadata, &[], profile(), &binding, leaves(&metadata)).is_err());
    }
}

/// **The hostile blocks**: `top_k` past the experts, a shared expert (roles 58 to 60 reserved), a
/// softmax over the chosen experts renormalised, a selection bias, group routing, a non-finite or
/// non-positive scale, an unknown enumerated value, and counts that are not the shape's.
#[test]
fn hostile_routed_blocks_are_refused() {
    let mutations: [fn(&mut MoeMetadata); 12] = [
        |block| block.top_k = 65,
        |block| block.top_k = 0,
        |block| block.expert_width = 1000,
        |block| {
            block.shared_experts = 1;
            block.shared_width = 1024;
        },
        |block| {
            block.softmax_scope = SCOPE_CHOSEN_ONLY;
            block.normalise_topk = 1;
        },
        |block| block.selection_bias = 1,
        |block| block.expert_groups = 8,
        |block| block.routed_scale_bits = f32::NAN.to_bits(),
        |block| block.routed_scale_bits = 0,
        |block| block.scoring = 2,
        |block| block.qk_norm = 0,
        |block| block.tie_break = 1,
    ];
    for (index, mutate) in mutations.iter().enumerate() {
        let mut block = MoeMetadata::olmoe();
        mutate(&mut block);
        assert!(block.admit().is_err(), "mutation {index}");
    }
    // An admitted record whose counts are not the shape's.
    let mut fewer = MoeMetadata::olmoe();
    fewer.top_k = 4;
    fewer.admit().expect("a router of four is a router");
    let spans = olmoe_spans();
    assert!(
        moe_resident_metadata(
            fewer,
            olmoe_shape(),
            hash("model-snapshot", 9),
            &admitted(&spans).identity,
            &spans,
        )
        .is_err()
    );
}

/// **The rank-3 rule's refusals**: an expert tensor of 63 planes, of rank 2, a payload that is not
/// its planes, and a matrix type the profile does not read.
#[test]
fn a_wrong_expert_tensor_is_refused() {
    let build = |spans: &[MoeSourceSpan]| {
        moe_resident_metadata(
            MoeMetadata::olmoe(),
            olmoe_shape(),
            hash("model-snapshot", 9),
            &admitted(spans).identity,
            spans,
        )
    };
    let gate = |spans: &mut Vec<MoeSourceSpan>| -> usize {
        spans
            .iter()
            .position(|span| span.name == "blk.3.ffn_gate_exps.weight")
            .expect("gate")
    };
    let mut fewer = olmoe_spans();
    let index = gate(&mut fewer);
    fewer[index].dimensions = vec![2048, 1024, 63];
    fewer[index].length = gguf_bytes(&fewer[index].dimensions, Q4K);
    assert!(build(&fewer).is_err());
    let mut flat = olmoe_spans();
    let index = gate(&mut flat);
    flat[index].dimensions = vec![2048, 65_536];
    assert!(build(&flat).is_err());
    let mut short = olmoe_spans();
    let index = gate(&mut short);
    short[index].length -= 144;
    assert!(build(&short).is_err());
    let mut q8 = olmoe_spans();
    let index = gate(&mut q8);
    q8[index].encoding = 9;
    assert!(build(&q8).is_err());
    // A tampered layout is refused at encode: the down tensor one plane short.
    let spans = olmoe_spans();
    let mut metadata = build(&spans).expect("metadata");
    let down = metadata
        .sources
        .iter()
        .position(|source| source.name == "blk.0.ffn_down_exps.weight")
        .expect("down");
    metadata.sources[down].destination_length -= 1_720_320;
    let admitted = admitted(&spans);
    let snapshot = hash("model-snapshot", 9);
    let binding = routed_binding();
    assert!(
        metadata
            .encode(&encode_context(&admitted, &snapshot, &binding))
            .is_err()
    );
}
