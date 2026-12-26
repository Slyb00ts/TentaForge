// =============================================================================
// File: gemma4_tests.rs
// Description: The Gemma 4 text profile's codec tests: the block against its independent golden, the per-layer table derived from a file's keys, E2B's 541 sources, a small decoder's metadata built, encoded, finalized into a manifest and decoded back with its two weights parts, and the refusals of every rule the amendment adds.
// Example: cargo test -p tenta-execution-artifact gemma4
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

/// E2B's pattern: four sliding layers then one full, seven times.
fn e2b_pattern() -> Vec<bool> {
    (0..35).map(|layer| layer % 5 != 4).collect()
}

/// Gemma 4 E2B's block from the QAT file's keys, as `goldens/profile-bodies.json` (`gemma4_text_v10`) holds them.
fn e2b() -> Gemma4Metadata {
    let feed_forward: Vec<u32> = (0..35)
        .map(|layer| if layer < 15 { 6144 } else { 12_288 })
        .collect();
    Gemma4Metadata {
        hidden: 1536,
        query_heads: 8,
        vocabulary: 262_144,
        context: 131_072,
        sliding_window: 512,
        per_layer_input: 256,
        sliding_rope_base_bits: 10_000.0_f32.to_bits(),
        full_rope_base_bits: 1_000_000.0_f32.to_bits(),
        soft_cap_bits: 30.0_f32.to_bits(),
        embedding_scale_bits: 39.25_f32.to_bits(),
        epsilon_bits: 1e-6_f32.to_bits(),
        layers: gemma4_layer_table(
            &e2b_pattern(),
            20,
            (&feed_forward, &[1; 35], &[false; 35]),
            (256, 512),
        )
        .expect("E2B"),
    }
}

/// A decoder small enough to lay out by hand: four layers (sliding, full, sliding, full), the last two reading the
/// first two's keys and values, width 256 over two query heads and one key/value head.
fn small_decoder() -> Gemma4Metadata {
    Gemma4Metadata {
        hidden: 256,
        query_heads: 2,
        vocabulary: 4,
        context: 64,
        sliding_window: 8,
        per_layer_input: 64,
        sliding_rope_base_bits: 10_000.0_f32.to_bits(),
        full_rope_base_bits: 1_000_000.0_f32.to_bits(),
        soft_cap_bits: 30.0_f32.to_bits(),
        embedding_scale_bits: 16.0_f32.to_bits(),
        epsilon_bits: 1e-6_f32.to_bits(),
        layers: gemma4_layer_table(
            &[true, false, true, false],
            2,
            (&[64, 64, 128, 128], &[1; 4], &[false; 4]),
            (32, 64),
        )
        .expect("the small table"),
    }
}

fn profile() -> &'static ResidentProfile {
    resident_profiles()
        .expect("registry")
        .iter()
        .find(|profile| profile.name == crate::GEMMA4_TEXT_PROFILE_NAME && profile.version == 4)
        .expect("the gemma4-text profile")
}

/// The small decoder's tensors as a GGUF would hold them: back to back from offset 64, in an order of the file's own
/// (reverse name order).
fn spans(block: &Gemma4Metadata) -> (Vec<Gemma4SourceSpan>, u64) {
    let mut names = gemma4_source_names(block);
    names.reverse();
    let mut at = 64_u64;
    let spans = names
        .into_iter()
        .enumerate()
        .map(|(index, name)| {
            let (dimensions, encoding) = gemma4_source_tensor(block, &name).expect("a name");
            let (.., length) = gemma4_destination(&name, &dimensions, encoding).expect("kept");
            let span = Gemma4SourceSpan {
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

fn fixture(block: Gemma4Metadata) -> Fixture {
    let (spans, length) = spans(&block);
    let admitted = AdmittedSourceDescriptor {
        identity: hash("gguf-artifact", 5),
        length,
    };
    let snapshot = hash("model-snapshot", 6);
    let metadata = gemma4_resident_metadata(block, snapshot.clone(), &admitted.identity, &spans)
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
        let manifest = gemma4_manifest(metadata, bytes, profile, &self.binding, leaves)?;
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

/// **The Gemma 4 text block's bytes are the independent packer's.** `goldens/pack_profile_bodies.py` builds
/// `gemma4-text-v10.bin` from `profile-bodies.json`, deriving the per-layer table from the pattern and the shared count
/// itself, without calling this codec.
///
/// **Mutation caught.** A field moved, a producer derived from the first owning layer instead of the last, or the
/// embedding scale left unrounded.
#[test]
fn the_gemma4_block_is_the_golden_the_python_packer_wrote() {
    let block = e2b();
    block.admit().expect("E2B's block is admitted");
    let mut writer = Writer::with_capacity(0).expect("writer");
    block.encode(&mut writer);
    assert_eq!(
        writer.bytes,
        include_bytes!("../goldens/gemma4-text-v10.bin").as_slice()
    );
    assert_eq!(block.encoded_len(), writer.bytes.len());
    assert_eq!(block.encoded_len(), (12 + 6 * 35) * 4);
    assert_eq!(block.to_bytes(), writer.bytes);
    let mut reader = Reader {
        bytes: &writer.bytes,
        pos: 0,
    };
    assert_eq!(Gemma4Metadata::decode(&mut reader).expect("decode"), block);
    assert_eq!(reader.pos, writer.bytes.len());
}

/// **The closed E2B block is the one the file's keys give** (the CPU's placement words read the per-layer table from it).
#[test]
fn the_closed_e2b_block_is_the_files() {
    assert_eq!(gemma4_e2b_block().expect("E2B"), e2b());
    let shapes = gemma4_text_shapes().expect("the closed shapes");
    assert_eq!(shapes.len(), GEMMA4_TEXT_SHAPE_NAMES.len());
    assert_eq!(shapes[0].0, e2b().model_shape().expect("a shape"));
    assert_eq!(shapes[0].1.owning_layers(), 15);
}

/// **E4B's closed block** (slice 9): 42 layers, five sliding then one full; layers 0 to 23 own their keys and values of
/// two heads, layers 24 to 41 read layer 22 where they are sliding and layer 23 where they are full; one feed-forward
/// width of 10,240; 24 owning layers, 20 sliding of 2 x 256 and 4 full of 2 x 1,024, 14,336 key/value elements a
/// position. Its closed shape is the second row, and is not E2B's.
///
/// **Mutation caught:** E4B's pattern as E2B's (four sliding then one full), or its key/value heads as one.
#[test]
fn the_closed_e4b_block_shares_layers_22_and_23() {
    let block = gemma4_e4b_block().expect("E4B");
    block.admit().expect("admitted");
    assert_eq!(
        (block.hidden, block.query_heads, block.uniform_kv_heads()),
        (2560, 8, Some(2))
    );
    assert_eq!(block.layers.len(), 42);
    assert_eq!(block.owning_layers(), 24);
    for (index, layer) in block.layers.iter().enumerate() {
        let full = index % 6 == 5;
        assert_eq!(layer.head_width, if full { 512 } else { 256 }, "{index}");
        assert_eq!(layer.feed_forward, 10_240, "{index}");
        let producer = match (index, full) {
            (0..=23, _) => index as u32,
            (_, true) => 23,
            (_, false) => 22,
        };
        assert_eq!(layer.producer, producer, "{index}");
    }
    assert_eq!(f32::from_bits(block.embedding_scale_bits), 50.5);
    let shape = block.model_shape().expect("a shape");
    assert_eq!(shape.kv_layers(), 24);
    assert_eq!(shape.kv_elements_per_position(), 20 * 512 + 4 * 1024);
    let shapes = gemma4_text_shapes().expect("the closed shapes");
    assert_eq!(
        GEMMA4_TEXT_SHAPE_NAMES,
        ["gemma4-e2b", "gemma4-e4b", "gemma4-12b", "gemma4-31b"]
    );
    assert_eq!(shapes[1], (shape, block));
    assert_ne!(shapes[0].0, shapes[1].0);
}

/// **E2B's per-layer table, derived from its keys, is the amendment's**: layers 0 to 14 own their keys and values;
/// layers 15 to 34 read layer 13 where they are sliding and layer 14 where they are full, the last of each kind before
/// layer 15; the full layers are 4, 9, ..., 34 with heads of 512, the sliding ones heads of 256; the feed-forward is
/// 6,144 wide on the owning layers and 12,288 on the shared ones.
#[test]
fn e2b_shared_layers_read_layers_13_and_14() {
    let block = e2b();
    assert_eq!(block.owning_layers(), 15);
    for (index, layer) in block.layers.iter().enumerate() {
        let full = index % 5 == 4;
        assert_eq!(
            layer.attention,
            if full {
                GEMMA4_FULL_ATTENTION
            } else {
                GEMMA4_SLIDING_ATTENTION
            },
            "{index}"
        );
        assert_eq!(layer.head_width, if full { 512 } else { 256 }, "{index}");
        let producer = match (index, full) {
            (0..=14, _) => index as u32,
            (_, true) => 14,
            (_, false) => 13,
        };
        assert_eq!(layer.producer, producer, "{index}");
        assert_eq!(
            layer.feed_forward,
            if index < 15 { 6144 } else { 12_288 },
            "{index}"
        );
    }
    assert_eq!(block.layers[13].attention, GEMMA4_SLIDING_ATTENTION);
    assert_eq!(block.layers[14].attention, GEMMA4_FULL_ATTENTION);
    // sqrt(1536) = 39.1918...; bfloat16 keeps seven fraction bits, so the steps near it are a quarter apart
    assert_eq!(f32::from_bits(gemma4_embedding_scale_bits(1536)), 39.25);
    assert_eq!(f32::from_bits(gemma4_embedding_scale_bits(2560)), 50.5);
    assert_eq!(f32::from_bits(gemma4_embedding_scale_bits(256)), 16.0);
    let shape = block.model_shape().expect("shape");
    assert_eq!(
        (
            shape.layers,
            shape.hidden,
            shape.feed_forward,
            shape.head_dim
        ),
        (35, 1536, 12_288, 512)
    );
    assert_eq!(
        (shape.query_heads, shape.kv_heads, shape.kv_elements),
        (8, 1, 512)
    );
    assert_eq!((shape.context, shape.vocabulary), (131_072, 262_144));
    assert_eq!(shape.rope_base, 1e6);
    assert!(shape.recurrence.is_none() && shape.moe.is_none());
}

/// **The derivation refuses a table it cannot read**: lengths that disagree, no owning layer, and a shared layer whose
/// attention no owning layer has. A shared layer reads the *last* owning layer of its kind, not the first.
#[test]
fn the_layer_table_derivation_refuses_what_it_cannot_read() {
    let ones = [1_u32; 6];
    let own = [false; 6];
    let per = |n: usize| (&ones[..n], &own[..n]);
    assert!(gemma4_layer_table(&[true, false], 0, (&[64], per(2).0, per(2).1), (32, 64)).is_err());
    assert!(gemma4_layer_table(&[true, false], 0, (&[64, 64], &[1], per(2).1), (32, 64)).is_err());
    assert!(
        gemma4_layer_table(&[true, false], 0, (&[64, 64], per(2).0, &[false]), (32, 64)).is_err()
    );
    assert!(gemma4_layer_table(&[], 0, (&[], &[], &[]), (32, 64)).is_err());
    assert!(
        gemma4_layer_table(&[true, false], 2, (&[64, 64], per(2).0, per(2).1), (32, 64)).is_err()
    );
    assert!(
        gemma4_layer_table(
            &[true, true, false],
            1,
            (&[64, 64, 64], per(3).0, per(3).1),
            (32, 64)
        )
        .is_err()
    );
    let table = gemma4_layer_table(
        &[true, true, false, false, true, false],
        2,
        (&[64; 6], per(6).0, per(6).1),
        (32, 64),
    )
    .expect("a table");
    let producers: Vec<u32> = table.iter().map(|layer| layer.producer).collect();
    assert_eq!(producers, [0, 1, 2, 3, 1, 3]);
    // no layer shared: every layer its own producer
    let owning = gemma4_layer_table(&[true, false], 0, (&[64, 64], per(2).0, per(2).1), (32, 64))
        .expect("a table");
    assert!(
        owning
            .iter()
            .enumerate()
            .all(|(i, l)| l.producer == i as u32)
    );
}

/// **E2B's block names the QAT file's 541 tensors** (`Gemma4E2bQatQ4_0`'s tensor count), with no key or value tensor on
/// a shared layer, each in the encoding the file stores it in.
#[test]
fn the_e2b_block_names_the_files_541_tensors_in_their_encodings() {
    let block = e2b();
    let names = gemma4_source_names(&block);
    assert_eq!(names.len(), 541);
    assert!(names.windows(2).all(|pair| pair[0] < pair[1]));
    for layer in 15..35 {
        for suffix in OWNING_SUFFIXES {
            assert!(!names.contains(&format!("blk.{layer}.{suffix}")), "{layer}");
        }
    }
    let tensor = |name: &str| gemma4_source_tensor(&block, name).expect(name);
    assert_eq!(
        tensor("blk.0.attn_q.weight"),
        (vec![1536, 2048], Q4_0_SOURCE)
    );
    assert_eq!(
        tensor("blk.4.attn_q.weight"),
        (vec![1536, 4096], Q4_0_SOURCE)
    );
    assert_eq!(
        tensor("blk.4.attn_k.weight"),
        (vec![1536, 512], Q4_0_SOURCE)
    );
    assert_eq!(
        tensor("blk.0.attn_v.weight"),
        (vec![1536, 256], Q4_0_SOURCE)
    );
    assert_eq!(
        tensor("blk.19.attn_output.weight"),
        (vec![4096, 1536], Q4_0_SOURCE)
    );
    assert_eq!(
        tensor("blk.15.ffn_down.weight"),
        (vec![12_288, 1536], Q4_0_SOURCE)
    );
    assert_eq!(tensor("blk.0.proj.weight"), (vec![256, 1536], Q4_0_SOURCE));
    assert_eq!(
        tensor("blk.0.inp_gate.weight"),
        (vec![1536, 256], Q4_0_SOURCE)
    );
    assert_eq!(tensor("token_embd.weight"), (vec![1536, 262_144], 4));
    assert_eq!(tensor(GEMMA4_TABLE_SOURCE), (vec![8960, 262_144], 4));
    assert_eq!(tensor("per_layer_model_proj.weight"), (vec![1536, 8960], 2));
    assert_eq!(tensor("rope_freqs.weight"), (vec![256], 0));
    assert_eq!(tensor("blk.4.attn_k_norm.weight"), (vec![512], 0));
    assert_eq!(tensor("blk.7.layer_output_scale.weight"), (vec![1], 0));
    for name in [
        "blk.15.attn_k.weight",
        "blk.34.attn_v.weight",
        "blk.20.attn_k_norm.weight",
        "blk.35.attn_q.weight",
        "blk.01.attn_q.weight",
        "output.weight",
    ] {
        assert!(gemma4_source_tensor(&block, name).is_err(), "{name}");
    }
    // a Q4_0 row is whole 32-value blocks of 18 bytes; a Q6_K row whole 256-value blocks of 210 bytes
    let (.., length) = gemma4_destination("blk.0.attn_q.weight", &[1536, 2048], Q4_0_SOURCE)
        .expect("a Q4_0 plane");
    assert_eq!(length, 1536 / 32 * 18 * 2048);
    let (_, _, _, _, alignment, length) =
        gemma4_destination(GEMMA4_TABLE_SOURCE, &[8960, 262_144], 4).expect("the table");
    assert_eq!((alignment, length), (4096, 8960 / 256 * 210 * 262_144));
    assert!(gemma4_destination("blk.0.attn_q.weight", &[1530, 2048], Q4_0_SOURCE).is_err());
    assert!(gemma4_destination("blk.0.attn_q.weight", &[1536, 2048], 3).is_err());
    assert!(gemma4_destination("output_norm.weight", &[1536], 2).is_err());
}

#[test]
fn a_small_decoder_round_trips_through_the_codec_and_its_manifest() {
    let fixture = fixture(small_decoder());
    let decoded = fixture.round_trip(&fixture.metadata).expect("round trip");
    assert_eq!(decoded, fixture.metadata);
    assert_eq!(decoded.schedule_class, 1);
    assert!(decoded.layers.is_empty());
    assert_eq!(decoded.regions.len(), 2);
    assert!(
        decoded
            .regions
            .iter()
            .all(|region| region.state_role == 1 && region.layer_count == 4)
    );
    let bytes = fixture.encode(&fixture.metadata).expect("bytes");
    assert_eq!(&bytes[..28], GEMMA4_METADATA_DOMAIN);
    // the head is the word table's record, the embedding the same one
    let head = &decoded.sources[decoded.head_source_index as usize];
    assert_eq!(head.name, "token_embd.weight");
    assert_eq!(decoded.embedding_source_index, decoded.head_source_index);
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
    // the matrices on 256-byte boundaries in name order, the per-layer token table last, on its page
    let (weights, metadata_offset) = gemma4_layout(&decoded).expect("layout");
    let table = decoded
        .sources
        .iter()
        .find(|s| s.name == GEMMA4_TABLE_SOURCE)
        .expect("the table");
    assert_eq!(table.destination_offset % 4096, 0);
    assert!(
        decoded
            .sources
            .iter()
            .filter(|s| s.destination_span == WEIGHTS_SPAN_KIND && s.name != GEMMA4_TABLE_SOURCE)
            .all(|s| s.destination_offset % 256 == 0
                && s.destination_offset + s.destination_length <= table.destination_offset)
    );
    assert_eq!(
        weights,
        (table.destination_offset + table.destination_length).next_multiple_of(256)
    );
    let [rest, ple] = gemma4_weight_parts(&decoded).expect("parts");
    assert_eq!(
        (rest.name, rest.offset, rest.length),
        (GEMMA4_WEIGHTS_PART, 0, table.destination_offset)
    );
    assert_eq!(
        (ple.name, ple.offset, ple.offset + ple.length),
        (GEMMA4_TABLE_PART, table.destination_offset, weights)
    );
    // a gather reads one token's row: the table's bytes over its rows
    assert_eq!(rest.row_bytes, 0);
    assert_eq!(
        ple.row_bytes * u64::from(table.destination_rows),
        table.destination_length
    );
    let constants: u64 = decoded
        .sources
        .iter()
        .filter(|s| s.destination_span == CONSTANTS_SPAN_KIND)
        .map(|s| s.destination_length)
        .sum();
    // four layers of five width vectors, a query norm and a scalar; two owning layers' key norms (32 and 64); the
    // query norms 32, 64, 32, 64; the output norm, the per-layer projection norm (64) and the rotary factors (32)
    let values = 4 * 5 * 256 + 4 + (32 + 64) + (32 + 64 + 32 + 64) + 256 + 64 + 32;
    assert_eq!(constants, values * 4);
    assert_eq!(metadata_offset, constants.next_multiple_of(8));
}

#[test]
fn the_profile_is_five_rows_kept_as_stored_the_mlx_affine_rows_and_the_four_bit_rows() {
    let body = profile().decode_body().expect("body");
    assert_eq!(body.profile_kind, crate::ResidentProfileKind::Gemma4Text);
    let formats = &body.recipes[0].formats;
    let rows: Vec<(u32, u32, u32, u32)> = formats
        .iter()
        .take(5)
        .map(|row| {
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
            (2, 2, 1, 2),
            (4, 4, 256, 210),
            (108, 108, 32, 18),
            (1, 1, 1, 2)
        ]
    );
    assert!(
        formats[..5]
            .iter()
            .all(|row| row.interleave_rows == 1 && row.group_shift == 0)
    );
    let affine = crate::affine_format_recipes();
    assert_eq!(formats[5..5 + affine.len()], affine[..]);
    // version 3: the Quark MXFP4 release's BF16 word table and MXFP4 matrices, resident as `amd-qwen38-mxfp4` keeps them
    let mxfp4 = crate::mxfp4_format_recipes();
    assert_eq!(formats[5 + affine.len()..][..mxfp4.len()], mxfp4[..]);
    // version 4: the ModelOpt NVFP4 release's feed-forward matrices, resident as `amd-qwen36-nvfp4` keeps them
    assert_eq!(
        formats[5 + affine.len() + mxfp4.len()..],
        [crate::nvfp4_resident_recipe()]
    );
    assert_eq!(body.profile_kind.schedule_class(), GEMMA4_SCHEDULE_CLASS);
    assert!(!body.profile_kind.is_mixed() && !body.profile_kind.interleaves());
}

/// **Every rule of the block is held**, each by the block that breaks it.
///
/// **Mutation caught.** A rule dropped from `admit`.
#[test]
fn the_block_refuses_what_the_amendment_refuses() {
    type Break = (&'static str, fn(&mut Gemma4Metadata));
    let broken: [Break; 16] = [
        ("query heads not a multiple", |b| {
            b.layers.iter_mut().for_each(|layer| layer.kv_heads = 3)
        }),
        ("no key/value head", |b| {
            b.layers.iter_mut().for_each(|layer| layer.kv_heads = 0)
        }),
        ("no vocabulary", |b| b.vocabulary = 0),
        ("no window", |b| b.sliding_window = 0),
        ("a window past the context", |b| b.sliding_window = 65),
        ("an unknown value road", |b| b.layers[1].values = 2),
        ("a sliding layer's values read from its keys", |b| {
            b.layers.iter_mut().for_each(|layer| layer.values = 1)
        }),
        ("two key/value head counts an attention", |b| {
            b.layers[0].kv_heads = 2
        }),
        ("an unrounded scale", |b| {
            b.embedding_scale_bits = 16.5_f32.to_bits()
        }),
        ("a NaN soft-cap", |b| b.soft_cap_bits = f32::NAN.to_bits()),
        ("a zero epsilon", |b| b.epsilon_bits = 0),
        ("an unknown attention", |b| b.layers[1].attention = 2),
        ("a shared layer reading another kind", |b| {
            b.layers[2].producer = 1
        }),
        ("an owning layer after a shared one", |b| {
            b.layers[3].producer = 3
        }),
        ("two head widths for one kind", |b| {
            b.layers[2].head_width = 64
        }),
        ("no feed-forward", |b| b.layers[0].feed_forward = 0),
    ];
    for (name, mutate) in broken {
        let mut block = small_decoder();
        mutate(&mut block);
        assert!(block.admit().is_err(), "{name} must be refused");
    }
    assert!(small_decoder().admit().is_ok());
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
    widened.sources[plane].destination_encoding = 2;
    assert!(reason(fixture.encode(&widened)).contains("layout is invalid"));
    let mut renamed = fixture.metadata.clone();
    let key = renamed
        .sources
        .iter()
        .position(|s| s.name == "blk.0.attn_k.weight")
        .expect("attn_k");
    renamed.sources[key].name = "blk.2.attn_k.weight".to_owned();
    assert!(reason(fixture.encode(&renamed)).contains("name set is not canonical"));
    let mut regionless = fixture.metadata.clone();
    regionless.regions.pop();
    assert!(reason(fixture.encode(&regionless)).contains("header is not canonical"));
    let mut shaped = fixture.metadata.clone();
    shaped.shape.context += 1;
    assert!(reason(fixture.encode(&shaped)).contains("header is not canonical"));
    let mut headless = fixture.metadata.clone();
    headless.head_source_index = 0;
    assert!(reason(fixture.encode(&headless)).contains("head, embedding or output norm"));
    let mut overlapping = fixture.metadata.clone();
    overlapping.sources[0].source_byte_offset = 64;
    assert!(reason(fixture.encode(&overlapping)).contains("overlap"));
}

/// **A file whose tensors are not the block's set** is refused by the builder: a missing tensor, a reshaped one, one in
/// another encoding, and a shared layer's key tensor.
#[test]
fn the_builder_refuses_a_missing_reshaped_or_reencoded_tensor() {
    let block = small_decoder();
    let (spans, _) = spans(&block);
    let identity = hash("gguf-artifact", 5);
    let snapshot = hash("model-snapshot", 6);
    let build = |spans: &[Gemma4SourceSpan]| {
        gemma4_resident_metadata(block.clone(), snapshot.clone(), &identity, spans)
    };
    assert!(build(&spans).is_ok());
    let mut missing = spans.clone();
    missing.pop();
    assert!(build(&missing).is_err());
    let mut reshaped = spans.clone();
    reshaped[0].dimensions = vec![1, 1];
    assert!(build(&reshaped).is_err());
    let mut reencoded = spans.clone();
    let plane = reencoded
        .iter()
        .position(|s| s.name == "blk.0.ffn_up.weight")
        .expect("ffn_up");
    reencoded[plane].encoding = 4;
    assert!(build(&reencoded).is_err());
    let mut shared_key = spans.clone();
    let key = shared_key
        .iter()
        .position(|s| s.name == "blk.0.attn_k.weight")
        .expect("attn_k");
    shared_key[key].name = "blk.2.attn_k.weight".to_owned();
    assert!(build(&shared_key).is_err());
}

/// **The Gemma 4 text block and version 10 are the profile's alone**, and the profile takes no other block.
#[test]
fn a_gemma4_block_is_refused_under_another_profile() {
    let fixture = fixture(small_decoder());
    let dense = resident_profiles()
        .expect("registry")
        .iter()
        .find(|profile| profile.name == "amd-dense-native")
        .expect("dense");
    assert!(
        reason(fixture.metadata.encode(&fixture.context(dense, None)))
            .contains("the Gemma 4 text block is not admitted under this profile")
    );
    let mut blockless = fixture.metadata.clone();
    blockless.gemma4 = None;
    assert!(
        reason(fixture.encode(&blockless))
            .contains("a Gemma 4 text manifest carries the Gemma 4 text block")
    );
    let bytes = fixture.encode(&fixture.metadata).expect("bytes");
    let manifest = fixture
        .manifest(&fixture.metadata, &bytes, dense)
        .expect("a manifest under the dense profile's name");
    assert!(
        reason(ResidentMetadata::decode(
            &bytes,
            &fixture.context(dense, Some(&manifest))
        ))
        .contains("the Gemma 4 text block is not admitted under this profile")
    );
    // version 1's domain followed by its version word is not read as version 10's
    let mut version_one = bytes.clone();
    version_one.remove(27);
    assert!(
        ResidentMetadata::decode(&version_one, &fixture.context(profile(), Some(&manifest)))
            .is_err()
    );
}

/// **An owning layer's query, key and value lie back to back in the weights span**, in that order, and a shared
/// layer's query among its other tensors; the sources stay in name order. A backend reads an owning layer's three as
/// one plane of their rows (one product a pass).
///
/// **Mutation caught.** The constructor order taken as the name order (the key before the output, the query, the value)
/// leaves the key's offset before the query's.
#[test]
fn an_owning_layers_query_key_and_value_lie_back_to_back() {
    let fixture = fixture(small_decoder());
    let sources = &fixture.metadata.sources;
    assert!(
        sources
            .windows(2)
            .all(|pair| pair[0].name.as_bytes() < pair[1].name.as_bytes())
    );
    let source = |name: String| {
        sources
            .iter()
            .find(|source| source.name == name)
            .expect("a source")
    };
    let owning = small_decoder().owning_layers();
    assert!(owning > 1);
    for layer in 0..owning {
        let (q, k, v) = (
            source(format!("blk.{layer}.attn_q.weight")),
            source(format!("blk.{layer}.attn_k.weight")),
            source(format!("blk.{layer}.attn_v.weight")),
        );
        assert_eq!(
            k.destination_offset,
            q.destination_offset + q.destination_length
        );
        assert_eq!(
            v.destination_offset,
            k.destination_offset + k.destination_length
        );
    }
    // and the image still passes every rule of its structure
    fixture.round_trip(&fixture.metadata).expect("round trip");
}

/// **The 12B's and 31B's blocks name their QAT files' tensors** (667 and 833, the files' tensor counts): every layer
/// owns its keys, a full layer carries no `attn_v` (its values are read from its keys), and no per-layer input tensor is
/// named. Their shapes are not the E series's: key/value heads differ between the kinds and there is no per-layer input.
///
/// **Mutation caught:** an `attn_v` named on a full layer, a per-layer input tensor named at a width of zero, or the
/// full layers' key/value heads taken as the sliding layers'.
#[test]
fn the_large_blocks_name_their_files_tensors() {
    for (block, tensors, (sliding_kv, full_kv), elements) in [
        (
            gemma4_12b_block().expect("12B"),
            667,
            (8, 1),
            40 * 2048 + 8 * 512,
        ),
        (
            gemma4_31b_block().expect("31B"),
            833,
            (16, 4),
            50 * 4096 + 10 * 2048,
        ),
    ] {
        block.admit().expect("admitted");
        assert!(block.uniform_kv_heads().is_none() && !block.has_per_layer_input());
        assert_eq!(block.owning_layers() as usize, block.layers.len());
        let names = gemma4_source_names(&block);
        assert_eq!(names.len(), tensors);
        for (index, layer) in block.layers.iter().enumerate() {
            let full = index % 6 == 5;
            assert_eq!(layer.kv_heads, if full { full_kv } else { sliding_kv });
            assert_eq!(layer.values == GEMMA4_VALUES_FROM_KEYS, full);
            let value = format!("blk.{index}.attn_v.weight");
            assert_eq!(names.contains(&value), !full, "{index}");
        }
        assert!(
            names
                .iter()
                .all(|name| !name.contains("per_layer") && !name.ends_with(".proj.weight"))
        );
        assert!(gemma4_source_tensor(&block, "blk.5.attn_v.weight").is_err());
        assert!(gemma4_source_tensor(&block, GEMMA4_TABLE_SOURCE).is_err());
        let shape = block.model_shape().expect("a shape");
        assert_eq!(shape.kv_elements_per_position(), elements);
        // the wire shape's widest figures hold `ModelShapeRepr`'s rule
        assert_eq!(shape.kv_elements, shape.kv_heads * shape.head_dim);
        let bytes = block.to_bytes();
        let mut reader = Reader {
            bytes: &bytes,
            pos: 0,
        };
        assert_eq!(Gemma4Metadata::decode(&mut reader).expect("decoded"), block);
    }
    for block in [
        gemma4_e2b_block().expect("E2B"),
        gemma4_e4b_block().expect("E4B"),
    ] {
        assert!(block.uniform_kv_heads().is_some() && block.has_per_layer_input());
        assert!(
            block
                .layers
                .iter()
                .all(|layer| layer.values == GEMMA4_VALUES_OWN)
        );
    }
}

/// **A ModelOpt release's NVFP4 feed-forward and `BF16` attention round-trip with each NVFP4 matrix's companions**
/// (profile version 4, ADR-0012 amendment of 2026-12-11): a small decoder whose feed-forward matrices are NVFP4 (code 5,
/// 36 bytes a 64-value block) and whose query matrices are `BF16`, every NVFP4 matrix with its global scale `.scale`
/// and the first layer's gate with its static `.input_scale` too, is placed, encoded, finalized and decoded back: each
/// NVFP4 matrix resident as NVFP4, each `BF16` one as `BF16` resident, each companion an `F32` constant. An NVFP4 matrix
/// without its `.scale` is refused.
///
/// **Mutation caught.** The companions left out of the stored check's name set (the decode refuses the count); the
/// `.scale` taken as optional.
#[test]
fn an_nvfp4_feed_forward_round_trips_with_its_companions() {
    // the small decoder with a feed-forward of 256, whole steps of the resident layout
    let block = Gemma4Metadata {
        layers: gemma4_layer_table(
            &[true, false, true, false],
            2,
            (&[256; 4], &[1; 4], &[false; 4]),
            (32, 64),
        )
        .expect("the table"),
        ..small_decoder()
    };
    let (plain, _) = spans(&block);
    let nvfp4 = |name: &str| {
        name.starts_with("blk.")
            && ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"]
                .iter()
                .any(|matrix| name.ends_with(matrix))
    };
    let mut named: Vec<(String, Vec<u64>, u32, u64)> = Vec::new();
    for span in &plain {
        let values: u64 = span.dimensions.iter().product();
        if nvfp4(&span.name) {
            named.push((
                span.name.clone(),
                span.dimensions.clone(),
                NVFP4_RESIDENT,
                values / 64 * 36,
            ));
            let stem = span.name.strip_suffix(".weight").expect("a matrix");
            named.push((format!("{stem}.scale"), vec![1], GEMMA4_F32, 4));
            if span.name == "blk.0.ffn_gate.weight" {
                named.push((format!("{stem}.input_scale"), vec![1], GEMMA4_F32, 4));
            }
        } else if span.name.ends_with("attn_q.weight") && span.dimensions[1] % 128 == 0 {
            named.push((
                span.name.clone(),
                span.dimensions.clone(),
                GEMMA4_BF16,
                values * 2,
            ));
        } else {
            named.push((
                span.name.clone(),
                span.dimensions.clone(),
                span.encoding,
                span.length,
            ));
        }
    }
    let mut at = 64_u64;
    let spans: Vec<Gemma4SourceSpan> = named
        .into_iter()
        .enumerate()
        .map(|(index, (name, dimensions, encoding, length))| {
            let span = Gemma4SourceSpan {
                name,
                offset: at,
                length,
                dimensions,
                encoding,
                content_hash: hash("tentaforge-model-source", (index % 250) as u8 + 1),
            };
            at += length;
            span
        })
        .collect();
    let admitted = AdmittedSourceDescriptor {
        identity: hash("gguf-artifact", 5),
        length: at,
    };
    let snapshot = hash("model-snapshot", 6);
    let metadata =
        gemma4_resident_metadata(block.clone(), snapshot.clone(), &admitted.identity, &spans)
            .expect("the metadata");
    let fixture = Fixture {
        metadata,
        admitted,
        snapshot,
        binding: BindingSchemaExpectation {
            id: "decode-v1".to_owned(),
            version: 1,
            hash: hash("binding-schema", 7),
        },
    };
    let decoded = fixture.round_trip(&fixture.metadata).expect("round trip");
    assert_eq!(decoded, fixture.metadata);
    let source = |name: &str| {
        decoded
            .sources
            .iter()
            .find(|source| source.name == name)
            .unwrap_or_else(|| panic!("`{name}` is placed"))
    };
    assert_eq!(
        source("blk.1.ffn_down.weight").destination_encoding,
        NVFP4_RESIDENT
    );
    assert_eq!(
        source("blk.1.attn_q.weight").destination_encoding,
        BF16_RESIDENT
    );
    for companion in [
        "blk.0.ffn_gate.scale",
        "blk.0.ffn_gate.input_scale",
        "blk.3.ffn_up.scale",
    ] {
        let companion = source(companion);
        assert_eq!(
            (
                companion.destination_encoding,
                companion.destination_span,
                companion.destination_length
            ),
            (GEMMA4_F32, CONSTANTS_SPAN_KIND, 4)
        );
    }
    assert!(
        decoded
            .sources
            .iter()
            .all(|source| source.name != "blk.0.ffn_up.input_scale")
    );
    // an NVFP4 matrix without its global scale
    let without: Vec<Gemma4SourceSpan> = spans
        .iter()
        .filter(|span| span.name != "blk.2.ffn_down.scale")
        .cloned()
        .collect();
    assert!(
        gemma4_resident_metadata(
            block,
            fixture.snapshot.clone(),
            &fixture.admitted.identity,
            &without
        )
        .is_err(),
        "an NVFP4 matrix without its `.scale`"
    );
}

#[test]
fn layer_slots_cover_only_destination_weights_in_whole_copy_quads() {
    super::super::gemma4::check_layer_slots(fixture(small_decoder()).metadata);
}
