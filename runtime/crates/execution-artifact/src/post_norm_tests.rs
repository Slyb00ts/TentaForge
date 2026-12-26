// =============================================================================
// File: post_norm_tests.rs
// Description: The post-norm encoder profile's codec tests: the block against its independent golden, the Polish reranker's 392 sources, a small encoder's metadata built, encoded, finalized into a manifest and decoded back, and the refusals of every rule the amendment adds.
// Example: cargo test -p tenta-execution-artifact post_norm
// =============================================================================

use super::*;
use crate::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, ResidentProfile, chunk_leaves,
    resident_profiles,
};
use tenta_core_types::SchemaId;

fn hash(name: &str, value: u8) -> ContentHash {
    ContentHash::new(SchemaId::of_source(name).expect("schema"), [value; 32])
}

/// The Polish reranker's block, as `goldens/profile-bodies.json` (`post_norm_v9`) packs it.
fn polish_reranker() -> PostNormMetadata {
    PostNormMetadata {
        hidden: 1024,
        heads: 16,
        feed_forward: 4096,
        layers: 24,
        positions: 8192,
        vocabulary: 128_064,
        epsilon_bits: 1e-5_f32.to_bits(),
        classes: 1,
    }
}

/// An encoder small enough to lay out by hand: one layer, width 8 over two heads.
fn small_encoder() -> PostNormMetadata {
    PostNormMetadata {
        hidden: 8,
        heads: 2,
        feed_forward: 16,
        layers: 1,
        positions: 4,
        vocabulary: 6,
        epsilon_bits: 1e-5_f32.to_bits(),
        classes: 1,
    }
}

fn profile() -> &'static ResidentProfile {
    resident_profiles()
        .expect("registry")
        .iter()
        .find(|profile| profile.name == crate::POST_NORM_PROFILE_NAME && profile.version == 1)
        .expect("the post-norm profile")
}

/// The small encoder's tensors as a GGUF would hold them: back to back from offset 64, in an order of the file's own
/// (reverse name order).
fn spans(block: &PostNormMetadata) -> (Vec<PostNormSourceSpan>, u64) {
    let mut names = post_norm_source_names(block);
    names.reverse();
    let mut at = 64_u64;
    let spans = names
        .into_iter()
        .enumerate()
        .map(|(index, name)| {
            let dimensions = post_norm_source_dimensions(block, &name).expect("a name");
            let length = dimensions.iter().product::<u64>() * 4;
            let span = PostNormSourceSpan {
                name,
                offset: at,
                length,
                dimensions,
                content_hash: hash("tentaforge-model-source", index as u8 + 1),
            };
            at += length;
            span
        })
        .collect();
    (spans, at)
}

struct Fixture {
    metadata: ResidentMetadata,
    admitted: AdmittedSourceDescriptor,
    snapshot: ContentHash,
    binding: BindingSchemaExpectation,
}

fn fixture(block: PostNormMetadata) -> Fixture {
    let (spans, length) = spans(&block);
    let admitted = AdmittedSourceDescriptor {
        identity: hash("gguf-artifact", 5),
        length,
    };
    let snapshot = hash("model-snapshot", 6);
    let metadata = post_norm_resident_metadata(block, snapshot.clone(), &admitted.identity, &spans)
        .expect("the metadata");
    Fixture {
        metadata,
        admitted,
        snapshot,
        binding: BindingSchemaExpectation {
            id: "decode-v1".to_owned(),
            version: 1,
            hash: hash("binding-schema", 7),
        },
    }
}

impl Fixture {
    fn context<'a>(
        &'a self,
        profile: &'static ResidentProfile,
        manifest: Option<&'a crate::ExecutionManifest>,
    ) -> ResidentMetadataContext<'a> {
        ResidentMetadataContext {
            profile,
            manifest,
            admitted_source: &self.admitted,
            expected_model_snapshot: &self.snapshot,
            expected_binding_schema: &self.binding,
        }
    }

    fn encode(&self, metadata: &ResidentMetadata) -> ExecutionArtifactResult<Vec<u8>> {
        metadata.encode(&self.context(profile(), None))
    }

    /// Encoded, finalized into a manifest over zero bytes, and decoded back.
    fn round_trip(&self, metadata: &ResidentMetadata) -> ExecutionArtifactResult<ResidentMetadata> {
        let bytes = self.encode(metadata)?;
        let leaves = metadata
            .sources
            .iter()
            .map(|source| chunk_leaves(&vec![0_u8; source.destination_length as usize]))
            .collect();
        let manifest = post_norm_manifest(metadata, &bytes, profile(), &self.binding, leaves)?;
        let encoded = manifest.encode()?;
        let manifest = crate::ExecutionManifest::decode(&encoded)?;
        ResidentMetadata::decode(&bytes, &self.context(profile(), Some(&manifest)))
    }
}

fn reason(result: ExecutionArtifactResult<impl std::fmt::Debug>) -> String {
    format!("{:?}", result.expect_err("a refusal"))
}

/// **The post-norm block's bytes are the independent packer's.** `goldens/pack_profile_bodies.py` builds
/// `post-norm-v9.bin` from `profile-bodies.json` without calling this codec.
///
/// **Mutation caught.** A field moved, a width changed or the epsilon stored as another width.
#[test]
fn the_post_norm_block_is_the_golden_the_python_packer_wrote() {
    let mut writer = Writer::with_capacity(0).expect("writer");
    polish_reranker().encode(&mut writer);
    assert_eq!(
        writer.bytes,
        include_bytes!("../goldens/post-norm-v9.bin").as_slice()
    );
    assert_eq!(PostNormMetadata::encoded_len(), writer.bytes.len());
    assert_eq!(polish_reranker().to_bytes(), writer.bytes);
    let mut reader = Reader {
        bytes: &writer.bytes,
        pos: 0,
    };
    assert_eq!(
        PostNormMetadata::decode(&mut reader).expect("decode"),
        polish_reranker()
    );
    assert_eq!(reader.pos, writer.bytes.len());
}

/// **The reranker's geometry names the converted file's 392 tensors** (`POLISH_RERANKER_F32`'s tensor count) and the
/// shape the loader states.
#[test]
fn the_reranker_block_names_the_converted_files_tensors_and_its_shape() {
    let block = polish_reranker();
    block.admit().expect("admitted");
    let names = post_norm_source_names(&block);
    assert_eq!(names.len(), 392);
    assert!(names.windows(2).all(|pair| pair[0] < pair[1]));
    let dimensions = |name: &str| post_norm_source_dimensions(&block, name).expect(name);
    assert_eq!(dimensions("blk.23.attn_q.weight"), [1024, 1024]);
    assert_eq!(dimensions("blk.0.ffn_up.weight"), [1024, 4096]);
    assert_eq!(dimensions("blk.0.ffn_down.weight"), [4096, 1024]);
    assert_eq!(dimensions("blk.0.ffn_up.bias"), [4096]);
    assert_eq!(dimensions("token_embd.weight"), [1024, 128_064]);
    assert_eq!(dimensions("position_embd.weight"), [1024, 8192]);
    assert_eq!(dimensions("cls.output.weight"), [1024, 1]);
    assert_eq!(dimensions("cls.output.bias"), [1]);
    // a layer past the count, and a non-canonical spelling of a layer number, are no names
    assert!(post_norm_source_dimensions(&block, "blk.24.attn_q.weight").is_err());
    assert!(post_norm_source_dimensions(&block, "blk.01.attn_q.weight").is_err());
    assert!(post_norm_source_dimensions(&block, "blk.0.attn_qkv.weight").is_err());
    let shape = block.model_shape().expect("shape");
    assert_eq!(
        (shape.layers, shape.hidden, shape.head_dim, shape.context),
        (24, 1024, 64, 8192)
    );
    assert_eq!((shape.vocabulary, shape.rotary_dim), (128_064, 0));
    // every tensor F32 as released, counted by hand: a layer holds four 1024² matrices, two 1024x4096, six
    // 1024-vectors of bias and norm plus the four norm vectors, and one 4096-vector (12,596,224 values); outside the
    // layers the word table (1024 x 128,064), the position table (1024 x 8192), the classifier (1024² + 1024 + 1024 + 1)
    // and the embedding norm (2 x 1024): 442,888,193 values in all
    let bytes: u64 = names
        .iter()
        .map(|name| dimensions(name).iter().product::<u64>() * 4)
        .sum();
    assert_eq!(bytes, 442_888_193 * 4);
}

#[test]
fn a_small_encoder_round_trips_through_the_codec_and_its_manifest() {
    let fixture = fixture(small_encoder());
    let decoded = fixture.round_trip(&fixture.metadata).expect("round trip");
    assert_eq!(decoded, fixture.metadata);
    assert_eq!(decoded.schedule_class, 1);
    assert!(decoded.layers.is_empty() && decoded.regions.is_empty());
    let bytes = fixture.encode(&fixture.metadata).expect("bytes");
    assert_eq!(&bytes[..27], POST_NORM_METADATA_DOMAIN);
    // the matrices on 256-byte boundaries in name order, the vectors back to back
    let planes: Vec<(&str, u64)> = decoded
        .sources
        .iter()
        .filter(|s| s.destination_span == WEIGHTS_SPAN_KIND)
        .map(|s| (s.name.as_str(), s.destination_offset))
        .collect();
    assert_eq!(
        planes,
        [
            ("blk.0.attn_k.weight", 0),
            ("blk.0.attn_output.weight", 256),
            ("blk.0.attn_q.weight", 512),
            ("blk.0.attn_v.weight", 768),
            ("blk.0.ffn_down.weight", 1024),
            ("blk.0.ffn_up.weight", 1536),
            ("cls.dense.weight", 2048),
            ("cls.output.weight", 2304),
            ("position_embd.weight", 2560),
            ("token_embd.weight", 2816),
        ]
    );
    let (weights, metadata_offset) = post_norm_layout(&decoded).expect("layout");
    assert_eq!(weights, 3072);
    let constants: u64 = decoded
        .sources
        .iter()
        .filter(|s| s.destination_span == CONSTANTS_SPAN_KIND)
        .map(|s| s.destination_length)
        .sum();
    // twelve vectors of 8 (nine a layer, the classifier's bias and the embedding norm's two), one of 16 and one of
    // 1, four bytes a value
    assert_eq!(constants, (12 * 8 + 16 + 1) * 4);
    assert_eq!(metadata_offset, constants.next_multiple_of(8));
}

#[test]
fn the_profile_is_one_f32_row_on_the_dense_schedule() {
    let body = profile().decode_body().expect("body");
    assert_eq!(
        body.profile_kind,
        crate::ResidentProfileKind::PostNormEncoder
    );
    assert_eq!(body.recipes.len(), 1);
    assert_eq!(body.recipes[0].formats.len(), 1);
    assert_eq!(body.recipes[0].formats[0].source_encoding, 0);
    assert_eq!(body.recipes[0].formats[0].destination_encoding, 0);
    assert_eq!(body.profile_kind.schedule_class(), POST_NORM_SCHEDULE_CLASS);
    assert!(!body.profile_kind.is_mixed() && !body.profile_kind.interleaves());
}

/// **Every rule of the block is held**, each by the block that breaks it.
///
/// **Mutation caught.** A rule dropped from `admit`.
#[test]
fn the_block_refuses_what_the_amendment_refuses() {
    type Break = (&'static str, fn(&mut PostNormMetadata));
    let broken: [Break; 9] = [
        ("heads that do not divide", |b| b.heads = 3),
        ("no heads", |b| b.heads = 0),
        ("no layer", |b| b.layers = 0),
        ("no position", |b| b.positions = 0),
        ("no vocabulary", |b| b.vocabulary = 0),
        ("no class", |b| b.classes = 0),
        ("more classes than the width", |b| b.classes = 9),
        ("a zero epsilon", |b| b.epsilon_bits = 0),
        ("a NaN epsilon", |b| b.epsilon_bits = f32::NAN.to_bits()),
    ];
    for (name, mutate) in broken {
        let mut block = small_encoder();
        mutate(&mut block);
        assert!(block.admit().is_err(), "{name} must be refused");
    }
    assert!(small_encoder().admit().is_ok());
}

#[test]
fn the_structure_refuses_a_moved_plane_a_wrong_storage_and_a_seat_region() {
    let fixture = fixture(small_encoder());
    let mut moved = fixture.metadata.clone();
    let plane = moved
        .sources
        .iter()
        .position(|s| s.name == "blk.0.attn_q.weight")
        .expect("attn_q");
    moved.sources[plane].destination_offset += 256;
    assert!(reason(fixture.encode(&moved)).contains("layout is invalid"));
    let mut half = fixture.metadata.clone();
    half.sources[plane].source_encoding = 2;
    assert!(reason(fixture.encode(&half)).contains("layout is invalid"));
    let mut renamed = fixture.metadata.clone();
    renamed.sources[0].name = "blk.0.attn_qkv.bias".to_owned();
    assert!(reason(fixture.encode(&renamed)).contains("name set is not canonical"));
    let mut seated = fixture.metadata.clone();
    seated
        .regions
        .push(crate::metadata::ResidentRegionMetadata {
            region_ordinal: 0,
            region_kind: 0,
            state_role: 1,
            layer_start: 0,
            layer_count: 0,
        });
    assert!(reason(fixture.encode(&seated)).contains("header is not canonical"));
    let mut shaped = fixture.metadata.clone();
    shaped.shape.context += 1;
    assert!(reason(fixture.encode(&shaped)).contains("header is not canonical"));
    let mut overlapping = fixture.metadata.clone();
    // the file's first tensor is at 64; the first source moved there lies across it and the next
    overlapping.sources[0].source_byte_offset = 64;
    assert!(reason(fixture.encode(&overlapping)).contains("overlap"));
    let short = Fixture {
        admitted: AdmittedSourceDescriptor {
            identity: fixture.admitted.identity.clone(),
            length: fixture.admitted.length - 1,
        },
        ..fixture
    };
    assert!(reason(short.encode(&short.metadata)).contains("bounds are invalid"));
}

/// **A file whose tensors are not the block's set** is refused by the builder.
#[test]
fn the_builder_refuses_a_missing_or_reshaped_tensor() {
    let block = small_encoder();
    let (mut spans, _) = spans(&block);
    let identity = hash("gguf-artifact", 5);
    let snapshot = hash("model-snapshot", 6);
    let last = spans.pop().expect("a span");
    assert!(
        post_norm_resident_metadata(block.clone(), snapshot.clone(), &identity, &spans).is_err()
    );
    spans.push(PostNormSourceSpan {
        dimensions: vec![1, 1],
        ..last
    });
    assert!(post_norm_resident_metadata(block, snapshot, &identity, &spans).is_err());
}

/// **The post-norm block and version 9 are the encoder's alone**, and the encoder's profile takes no other.
#[test]
fn a_post_norm_block_is_refused_under_another_profile() {
    let fixture = fixture(small_encoder());
    let dense = resident_profiles()
        .expect("registry")
        .iter()
        .find(|profile| profile.name == "amd-dense-native")
        .expect("dense");
    assert!(
        reason(fixture.metadata.encode(&fixture.context(dense, None)))
            .contains("the post-norm block is not admitted under this profile")
    );
    let mut blockless = fixture.metadata.clone();
    blockless.post_norm = None;
    assert!(
        reason(fixture.encode(&blockless))
            .contains("a post-norm manifest carries the post-norm block")
    );
    // version 9's bytes decoded under another profile's context are refused by the block's own rule
    let bytes = fixture.encode(&fixture.metadata).expect("bytes");
    let leaves = fixture
        .metadata
        .sources
        .iter()
        .map(|source| chunk_leaves(&vec![0_u8; source.destination_length as usize]))
        .collect();
    let manifest = post_norm_manifest(&fixture.metadata, &bytes, dense, &fixture.binding, leaves)
        .expect("a manifest under the dense profile's name");
    assert!(
        reason(ResidentMetadata::decode(
            &bytes,
            &fixture.context(dense, Some(&manifest))
        ))
        .contains("the post-norm block is not admitted under this profile")
    );
}

/// **The pass rule is sixteen sequences of the window, at most 16,384 rows, never fewer than the window** (ADR-0043
/// amendment of 2026-12-01), a function of the window alone.
#[test]
fn a_pass_holds_sixteen_windows_within_its_ceiling() {
    assert_eq!(post_norm_pass_rows(512), 8192);
    assert_eq!(post_norm_pass_rows(1024), 16_384);
    assert_eq!(post_norm_pass_rows(8192), 16_384);
    assert_eq!(post_norm_pass_rows(40_960), 40_960);
    assert_eq!(post_norm_pass_rows(usize::MAX), usize::MAX);
}
