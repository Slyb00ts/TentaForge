// =============================================================================
// File: muse_glimmer_tests.rs
// Description: The Muse Glimmer text profile's codec tests: the block against its independent golden, its key/value layout and shape, the 30B's 731 sources, a small decoder's metadata built, encoded, finalized into a manifest and decoded back, and the refusals of every rule the amendment adds.
// Example: cargo test -p tenta-execution-artifact muse_glimmer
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

/// A decoder small enough to lay out by hand: four layers (sliding, sliding, sliding, full), width 256 over four query
/// heads and two key/value heads of 64, feed-forward 512.
fn small_decoder() -> MuseGlimmerMetadata {
    MuseGlimmerMetadata {
        hidden: 256,
        query_heads: 4,
        kv_heads: 2,
        head_width: 64,
        feed_forward: 512,
        vocabulary: 8,
        context: 64,
        sliding_window: 8,
        rotary_pairs: MUSE_GLIMMER_PAIRS_INTERLEAVED,
        rope_base_bits: 500_000.0_f32.to_bits(),
        epsilon_bits: 1e-5_f32.to_bits(),
        post_epsilon_bits: MUSE_GLIMMER_POST_NORM_EPSILON.to_bits(),
        logit_scale_bits: 0.25_f32.to_bits(),
        soft_cap_bits: 20.0_f32.to_bits(),
        layers: muse_glimmer_layer_table(&[true, true, true, false]),
    }
}

fn profile() -> &'static ResidentProfile {
    resident_profiles()
        .expect("registry")
        .iter()
        .find(|profile| {
            profile.name == crate::MUSE_GLIMMER_TEXT_PROFILE_NAME && profile.version == 1
        })
        .expect("the muse-glimmer-text profile")
}

/// The small decoder's tensors as a GGUF would hold them: back to back from offset 64, in an order of the file's own
/// (reverse name order).
fn spans(block: &MuseGlimmerMetadata) -> (Vec<MuseGlimmerSourceSpan>, u64) {
    let mut names = muse_glimmer_source_names(block);
    names.reverse();
    let mut at = 64_u64;
    let spans = names
        .into_iter()
        .enumerate()
        .map(|(index, name)| {
            let (dimensions, encoding) = muse_glimmer_source_tensor(block, &name).expect("a name");
            let (.., length) = muse_glimmer_destination(&dimensions, encoding).expect("kept");
            let span = MuseGlimmerSourceSpan {
                name,
                offset: at,
                length,
                dimensions,
                encoding,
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

fn fixture(block: MuseGlimmerMetadata) -> Fixture {
    let (spans, length) = spans(&block);
    let admitted = AdmittedSourceDescriptor {
        identity: hash("gguf-artifact", 5),
        length,
    };
    let snapshot = hash("model-snapshot", 6);
    let metadata =
        muse_glimmer_resident_metadata(block, snapshot.clone(), &admitted.identity, &spans)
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

    fn manifest(
        &self,
        metadata: &ResidentMetadata,
        bytes: &[u8],
        profile: &'static ResidentProfile,
    ) -> ExecutionArtifactResult<crate::ExecutionManifest> {
        let leaves = metadata
            .sources
            .iter()
            .map(|source| chunk_leaves(&vec![0_u8; source.destination_length as usize]))
            .collect();
        let manifest = muse_glimmer_manifest(metadata, bytes, profile, &self.binding, leaves)?;
        crate::ExecutionManifest::decode(&manifest.encode()?)
    }

    /// Encoded, finalized into a manifest over zero bytes, and decoded back.
    fn round_trip(&self, metadata: &ResidentMetadata) -> ExecutionArtifactResult<ResidentMetadata> {
        let bytes = self.encode(metadata)?;
        let manifest = self.manifest(metadata, &bytes, profile())?;
        ResidentMetadata::decode(&bytes, &self.context(profile(), Some(&manifest)))
    }
}

fn reason(result: ExecutionArtifactResult<impl std::fmt::Debug>) -> String {
    format!("{:?}", result.expect_err("a refusal"))
}

/// **The Muse Glimmer text block's bytes are the independent packer's.** `goldens/pack_profile_bodies.py` builds
/// `muse-glimmer-text-v13.bin` from `profile-bodies.json`, deriving the per-layer table from the file's pattern itself,
/// without calling this codec.
///
/// **Mutation caught.** A header word moved, a full layer marked as rotating, or the post-norms' epsilon taken as the
/// block's other epsilon.
#[test]
fn the_muse_glimmer_block_is_the_golden_the_python_packer_wrote() {
    let block = muse_glimmer_30b_block();
    block.admit().expect("the 30B's block is admitted");
    let mut writer = Writer::with_capacity(0).expect("writer");
    block.encode(&mut writer);
    assert_eq!(
        writer.bytes,
        include_bytes!("../goldens/muse-glimmer-text-v13.bin").as_slice()
    );
    assert_eq!(block.encoded_len(), writer.bytes.len());
    assert_eq!(block.encoded_len(), (15 + 2 * 52) * 4);
    assert_eq!(block.to_bytes(), writer.bytes);
    let mut reader = Reader {
        bytes: &writer.bytes,
        pos: 0,
    };
    assert_eq!(
        MuseGlimmerMetadata::decode(&mut reader).expect("decode"),
        block
    );
    assert_eq!(reader.pos, writer.bytes.len());
}

/// **The 30B's key/value layout** (decision 4): 52 owning layers, 39 sliding rings of 2,048 positions turning 64 pairs
/// and 13 full layers keeping every position and turning none, one attention width (2 heads of 128); 256 key/value
/// elements a position of every layer. Its shape is the widths, a whole-head rotary by 5e5 and no recurrence.
///
/// **Mutation caught.** A full layer given the sliding kind's rotated pairs, or the window put on the full kind.
#[test]
fn the_30b_block_states_its_rings_and_its_unrotated_full_layers() {
    let block = muse_glimmer_30b_block();
    let layout = block.kv_layout().expect("a layout");
    assert_eq!((layout.layers(), layout.owning_layers()), (52, 52));
    assert_eq!(
        layout.windowed_kind(),
        AttentionWidths {
            kv_elements: 256,
            head_dim: 128,
            rotated_pairs: 64,
            window: Some(2048),
        }
    );
    assert_eq!(
        layout.full_kind(),
        AttentionWidths {
            kv_elements: 256,
            head_dim: 128,
            rotated_pairs: 0,
            window: None,
        }
    );
    assert_eq!(
        (0..52).filter(|layer| layout.is_windowed(*layer)).count(),
        39
    );
    assert!((0..52).all(|layer| layout.is_windowed(layer) == (layer % 4 != 3)));
    assert!((0..52).all(|layer| layout.producer(layer) == Some(layer)));
    let shape = block.model_shape().expect("a shape");
    assert_eq!(shape.kv_layout, Some(layout));
    assert_eq!(
        (
            shape.layers,
            shape.hidden,
            shape.feed_forward,
            shape.query_heads,
            shape.kv_heads,
            shape.head_dim,
            shape.kv_elements,
            shape.rotary_dim,
            shape.context,
            shape.vocabulary,
        ),
        (52, 6656, 19_968, 32, 2, 128, 256, 128, 1_048_576, 202_048)
    );
    assert_eq!(shape.rope_base.to_bits(), 500_000.0_f32.to_bits());
    assert_eq!(shape.epsilon.to_bits(), 1e-5_f32.to_bits());
    assert!(shape.recurrence.is_none() && shape.moe.is_none() && shape.stream.is_none());
}

/// **The 30B's block names the file's 731 tensors**: fourteen a layer and the model's three, every matrix `Q4_K` of
/// whole 256-value blocks and every vector `F32`, the head untied from the word table.
#[test]
fn the_30b_block_names_the_files_731_tensors_in_their_encodings() {
    let block = muse_glimmer_30b_block();
    let names = muse_glimmer_source_names(&block);
    assert_eq!(names.len(), 731);
    let mut matrices = 0;
    for name in &names {
        let (dimensions, encoding) = muse_glimmer_source_tensor(&block, name).expect("named");
        let (span, ..) = muse_glimmer_destination(&dimensions, encoding).expect("kept");
        match encoding {
            MUSE_GLIMMER_Q4_K => {
                matrices += 1;
                assert_eq!((dimensions.len(), span), (2, WEIGHTS_SPAN_KIND));
            }
            MUSE_GLIMMER_F32 => assert_eq!((dimensions.len(), span), (1, CONSTANTS_SPAN_KIND)),
            other => panic!("{name} in {other}"),
        }
    }
    assert_eq!(matrices, 418);
    let tensor = |name: &str| muse_glimmer_source_tensor(&block, name).expect(name);
    assert_eq!(tensor("output.weight"), (vec![6656, 202_048], 3));
    assert_eq!(tensor("token_embd.weight"), (vec![6656, 202_048], 3));
    assert_eq!(tensor("blk.3.attn_gate.weight"), (vec![6656, 4096], 3));
    assert_eq!(tensor("blk.3.attn_k.weight"), (vec![6656, 256], 3));
    assert_eq!(tensor("blk.3.attn_output.weight"), (vec![4096, 6656], 3));
    assert_eq!(tensor("blk.51.ffn_down.weight"), (vec![19_968, 6656], 3));
    assert_eq!(tensor("blk.0.attn_q_norm.weight"), (vec![128], 0));
    assert!(muse_glimmer_source_tensor(&block, "blk.52.attn_q.weight").is_err());
    assert!(muse_glimmer_source_tensor(&block, "blk.01.attn_q.weight").is_err());
    assert!(muse_glimmer_source_tensor(&block, "rope_freqs.weight").is_err());
    assert!(muse_glimmer_source_tensor(&block, "blk.0.layer_output_scale.weight").is_err());
}

#[test]
fn a_small_decoder_round_trips_through_the_codec_and_its_manifest() {
    let fixture = fixture(small_decoder());
    let decoded = fixture.round_trip(&fixture.metadata).expect("round trip");
    assert_eq!(decoded, fixture.metadata);
    assert_eq!(decoded.schedule_class, 1);
    assert_eq!(decoded.metadata_version, 13);
    assert!(decoded.layers.is_empty());
    assert_eq!(decoded.regions.len(), 2);
    assert!(
        decoded
            .regions
            .iter()
            .all(|region| region.state_role == 1 && region.layer_count == 4)
    );
    // the decoded shape carries the block's layout, which the wire shape does not
    assert_eq!(
        decoded.shape.kv_layout,
        Some(small_decoder().kv_layout().expect("a layout"))
    );
    let bytes = fixture.encode(&fixture.metadata).expect("bytes");
    assert_eq!(&bytes[..28], MUSE_GLIMMER_METADATA_DOMAIN);
    // the head is its own record, the embedding the word table's
    assert_eq!(
        decoded.sources[decoded.head_source_index as usize].name,
        "output.weight"
    );
    assert_eq!(
        decoded.sources[decoded.embedding_source_index as usize].name,
        "token_embd.weight"
    );
    assert_eq!(
        decoded.sources[decoded.output_norm_source_index as usize].name,
        "output_norm.weight"
    );
    // every encoding kept as stored, byte for byte
    for source in &decoded.sources {
        assert_eq!(source.source_encoding, source.destination_encoding);
        assert_eq!(source.source_byte_length, source.destination_length);
        assert_eq!(source.destination_group_shift, 0);
    }
    let (weights, metadata_offset) = muse_glimmer_layout(&decoded).expect("layout");
    let matrices: u64 = decoded
        .sources
        .iter()
        .filter(|s| s.destination_span == WEIGHTS_SPAN_KIND)
        .map(|s| s.destination_length.next_multiple_of(256))
        .sum();
    assert_eq!(weights, matrices);
    assert!(
        decoded
            .sources
            .iter()
            .filter(|s| s.destination_span == WEIGHTS_SPAN_KIND)
            .all(|s| s.destination_offset % 256 == 0)
    );
    let constants: u64 = decoded
        .sources
        .iter()
        .filter(|s| s.destination_span == CONSTANTS_SPAN_KIND)
        .map(|s| s.destination_length)
        .sum();
    // four layers of four width vectors and two head gains of 64; the output norm
    assert_eq!(constants, (4 * (4 * 256 + 2 * 64) + 256) * 4);
    assert_eq!(metadata_offset, constants.next_multiple_of(8));
}

/// **A layer's query, key, value and gate lie back to back in the weights span**, in that order; the sources stay in
/// name order. A backend reads the four products of the layer's normed input as one plane of their rows.
///
/// **Mutation caught.** The gate left in name order (before the key) or the constructor order taken as the name order.
#[test]
fn a_layers_query_key_value_and_gate_lie_back_to_back() {
    let fixture = fixture(small_decoder());
    let find = |name: &str| {
        fixture
            .metadata
            .sources
            .iter()
            .find(|source| source.name == name)
            .expect(name)
    };
    for layer in 0..4 {
        let [q, k, v, gate] = ["attn_q", "attn_k", "attn_v", "attn_gate"]
            .map(|suffix| find(&format!("blk.{layer}.{suffix}.weight")));
        assert_eq!(
            k.destination_offset,
            q.destination_offset + q.destination_length
        );
        assert_eq!(
            v.destination_offset,
            k.destination_offset + k.destination_length
        );
        assert_eq!(
            gate.destination_offset,
            v.destination_offset + v.destination_length
        );
    }
    let names: Vec<&str> = fixture
        .metadata
        .sources
        .iter()
        .map(|source| source.name.as_str())
        .collect();
    assert!(names.is_sorted());
}

#[test]
fn the_profile_is_two_rows_kept_as_stored() {
    let body = profile().decode_body().expect("body");
    assert_eq!(
        body.profile_kind,
        crate::ResidentProfileKind::MuseGlimmerText
    );
    let rows: Vec<[u32; 4]> = body.recipes[0]
        .formats
        .iter()
        .map(|row| {
            [
                row.source_encoding,
                row.destination_encoding,
                row.block_elements,
                row.block_bytes,
            ]
        })
        .collect();
    assert_eq!(rows, [[0, 0, 1, 4], [3, 3, 256, 144]]);
    assert!(
        body.recipes[0]
            .formats
            .iter()
            .all(|row| row.interleave_rows == 1 && row.group_shift == 0)
    );
    assert_eq!(body.recipes[0].recipe_kind, 18);
    assert_eq!(
        body.profile_kind.schedule_class(),
        MUSE_GLIMMER_SCHEDULE_CLASS
    );
    assert!(!body.profile_kind.is_mixed() && !body.profile_kind.interleaves());
}

/// **Every rule of the block is held**, each by the block that breaks it.
///
/// **Mutation caught.** A rule dropped from `admit`.
#[test]
fn the_block_refuses_what_the_amendment_refuses() {
    type Break = (&'static str, fn(&mut MuseGlimmerMetadata));
    let broken: [Break; 16] = [
        ("query heads not a multiple", |b| b.kv_heads = 3),
        ("no key/value head", |b| b.kv_heads = 0),
        ("an odd head width", |b| b.head_width = 63),
        ("no feed-forward", |b| b.feed_forward = 0),
        ("no vocabulary", |b| b.vocabulary = 0),
        ("no window", |b| b.sliding_window = 0),
        ("a window past the context", |b| b.sliding_window = 65),
        ("no layer", |b| b.layers.clear()),
        ("an unknown rotary order", |b| b.rotary_pairs = 2),
        ("a NaN soft cap", |b| b.soft_cap_bits = f32::NAN.to_bits()),
        ("a zero post-norm epsilon", |b| b.post_epsilon_bits = 0),
        ("a negative head multiplier", |b| {
            b.logit_scale_bits = (-0.25_f32).to_bits()
        }),
        ("an infinite rotary base", |b| {
            b.rope_base_bits = f32::INFINITY.to_bits()
        }),
        ("an unknown attention", |b| b.layers[1].attention = 2),
        ("an unknown rotation word", |b| b.layers[3].rotates = 2),
        ("a kind that rotates on one layer only", |b| {
            b.layers[0].rotates = 0
        }),
    ];
    for (name, mutate) in broken {
        let mut block = small_decoder();
        mutate(&mut block);
        assert!(block.admit().is_err(), "{name} must be refused");
    }
    assert!(small_decoder().admit().is_ok());
    // a Hugging Face release's order and full layers that rotate are both descriptions the block admits
    let mut halves = small_decoder();
    halves.rotary_pairs = MUSE_GLIMMER_PAIRS_HALVES;
    halves.layers[3].rotates = 1;
    assert!(halves.admit().is_ok());
    assert_eq!(
        halves
            .kv_layout()
            .expect("a layout")
            .full_kind()
            .rotated_pairs,
        32
    );
}

#[test]
fn the_structure_refuses_a_moved_plane_a_wrong_encoding_and_a_layer_record() {
    let fixture = fixture(small_decoder());
    let mut moved = fixture.metadata.clone();
    let plane = moved
        .sources
        .iter()
        .position(|s| s.name == "blk.0.attn_q.weight")
        .expect("attn_q");
    moved.sources[plane].destination_offset += 256;
    assert!(reason(fixture.encode(&moved)).contains("layout is invalid"));
    let mut widened = fixture.metadata.clone();
    widened.sources[plane].destination_encoding = 7;
    assert!(reason(fixture.encode(&widened)).contains("layout is invalid"));
    let mut renamed = fixture.metadata.clone();
    let key = renamed
        .sources
        .iter()
        .position(|s| s.name == "blk.0.attn_k_norm.weight")
        .expect("attn_k_norm");
    renamed.sources[key].name = "blk.0.attn_k_normed.weight".to_owned();
    let refused = reason(fixture.encode(&renamed));
    assert!(refused.contains("name set is not canonical"), "{refused}");
    let mut regionless = fixture.metadata.clone();
    regionless.regions.pop();
    assert!(reason(fixture.encode(&regionless)).contains("header is not canonical"));
    let mut shaped = fixture.metadata.clone();
    shaped.shape.context += 1;
    assert!(reason(fixture.encode(&shaped)).contains("header is not canonical"));
    let mut layered = fixture.metadata.clone();
    layered.layers.push(crate::ResidentLayerMetadata {
        layer_ordinal: 0,
        layer_kind: 0,
        planes: Vec::new(),
        norms: Vec::new(),
    });
    assert!(reason(fixture.encode(&layered)).contains("header is not canonical"));
    let mut tied = fixture.metadata.clone();
    tied.head_source_index = tied.embedding_source_index;
    assert!(reason(fixture.encode(&tied)).contains("head, embedding or output norm"));
    let mut overlapping = fixture.metadata.clone();
    overlapping.sources[0].source_byte_offset = overlapping.sources[1].source_byte_offset;
    assert!(reason(fixture.encode(&overlapping)).contains("overlap"));
}

/// **A file whose tensors are not the block's set** is refused by the builder, naming the tensor: a missing tensor, a
/// reshaped one, a matrix in another encoding (`Q6_K`), and a tensor the block does not name.
#[test]
fn the_builder_refuses_a_missing_reshaped_or_reencoded_tensor() {
    let block = small_decoder();
    let (spans, _) = spans(&block);
    let identity = hash("gguf-artifact", 5);
    let snapshot = hash("model-snapshot", 6);
    let build = |spans: &[MuseGlimmerSourceSpan]| {
        muse_glimmer_resident_metadata(block.clone(), snapshot.clone(), &identity, spans)
    };
    assert!(build(&spans).is_ok());
    let mut missing = spans.clone();
    missing.pop();
    assert!(build(&missing).is_err());
    let mut reshaped = spans.clone();
    let up = reshaped
        .iter()
        .position(|s| s.name == "blk.0.ffn_up.weight")
        .expect("ffn_up");
    reshaped[up].dimensions = vec![256, 256];
    assert!(reason(build(&reshaped)).contains("blk.0.ffn_up.weight"));
    let mut reencoded = spans.clone();
    reencoded[up].encoding = 4;
    let refused = reason(build(&reencoded));
    assert!(refused.contains("blk.0.ffn_up.weight") && refused.contains("encoding 4"));
    let mut foreign = spans.clone();
    let key = foreign
        .iter()
        .position(|s| s.name == "blk.0.attn_k.weight")
        .expect("attn_k");
    foreign[key].name = "rope_freqs.weight".to_owned();
    assert!(reason(build(&foreign)).contains("blk.0.attn_k.weight"));
}

/// **The Muse Glimmer text block and version 13 are the profile's alone**, and the profile takes no other block.
#[test]
fn a_muse_glimmer_block_is_refused_under_another_profile() {
    let fixture = fixture(small_decoder());
    let dense = resident_profiles()
        .expect("registry")
        .iter()
        .find(|profile| profile.name == "amd-dense-native")
        .expect("dense");
    assert!(
        reason(fixture.metadata.encode(&fixture.context(dense, None)))
            .contains("the Muse Glimmer text block is not admitted under this profile")
    );
    let mut blockless = fixture.metadata.clone();
    blockless.muse_glimmer = None;
    assert!(
        reason(fixture.encode(&blockless))
            .contains("a Muse Glimmer text manifest carries the Muse Glimmer text block")
    );
    let mut gemma = fixture.metadata.clone();
    gemma.gemma4 = Some(crate::gemma4_e2b_block().expect("E2B"));
    assert!(reason(fixture.encode(&gemma)).contains("not admitted under this profile"));
    let bytes = fixture.encode(&fixture.metadata).expect("bytes");
    let manifest = fixture
        .manifest(&fixture.metadata, &bytes, dense)
        .expect("a manifest under the dense profile's name");
    assert!(
        reason(ResidentMetadata::decode(
            &bytes,
            &fixture.context(dense, Some(&manifest))
        ))
        .contains("the Muse Glimmer text block is not admitted under this profile")
    );
    // version 1's domain followed by its version word is not read as version 13's
    let mut version_one = bytes.clone();
    version_one.remove(27);
    assert!(
        ResidentMetadata::decode(&version_one, &fixture.context(profile(), Some(&manifest)))
            .is_err()
    );
}

#[test]
fn layer_slots_cover_only_destination_weights_in_whole_copy_quads() {
    super::super::gemma4::check_layer_slots(fixture(small_decoder()).metadata);
}
