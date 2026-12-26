// =============================================================================
// File: vision_tests.rs
// Description: The vision tower profile's codec tests: the vision block against its independent golden, a small tower's metadata built, encoded, finalized into a manifest and decoded back, and the refusals of every rule the amendment adds.
// Example: cargo test -p tenta-execution-artifact vision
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

/// The Qwen 3.8 mmproj's block, as `goldens/profile-bodies.json` (`qwen_vision_v5`) packs it.
fn qwen38_vision() -> VisionMetadata {
    VisionMetadata {
        hidden: 1152,
        heads: 16,
        feed_forward: 4304,
        blocks: 27,
        channels: 3,
        patch_size: 16,
        position_side: 48,
        spatial_merge: 2,
        projection: 5120,
        min_rows: 8,
        max_rows: 4096,
        epsilon_bits: 1e-6_f32.to_bits(),
        rope_theta_bits: 10_000.0_f32.to_bits(),
        image_mean_bits: [0.5_f32.to_bits(); 3],
        image_std_bits: [0.5_f32.to_bits(); 3],
    }
}

/// A tower small enough to lay out by hand: one block, hidden 8 over two heads.
fn small_vision() -> VisionMetadata {
    VisionMetadata {
        hidden: 8,
        heads: 2,
        feed_forward: 16,
        blocks: 1,
        channels: 3,
        patch_size: 2,
        position_side: 2,
        spatial_merge: 2,
        projection: 4,
        min_rows: 1,
        max_rows: 4,
        epsilon_bits: 1e-6_f32.to_bits(),
        rope_theta_bits: 10_000.0_f32.to_bits(),
        image_mean_bits: [0.5_f32.to_bits(); 3],
        image_std_bits: [0.5_f32.to_bits(); 3],
    }
}

fn profile() -> &'static ResidentProfile {
    resident_profiles()
        .expect("registry")
        .iter()
        .find(|profile| profile.name == "qwen3vl-vision-tower" && profile.version == 1)
        .expect("the vision tower profile")
}

fn profile_v2() -> &'static ResidentProfile {
    resident_profiles()
        .expect("registry")
        .iter()
        .find(|profile| profile.name == "qwen3vl-vision-tower" && profile.version == 2)
        .expect("the vision tower profile, version 2")
}

/// The small tower's tensors as a GGUF would hold them: back to back from offset 64, in an order of
/// the file's own (reverse name order).
fn spans(vision: &VisionMetadata) -> (Vec<VisionSourceSpan>, u64) {
    spans_stored(vision, |_, _| VISION_PLANE_ENCODING)
}

/// The same, each matrix stored as `store(name, dimensions)` says (a constant stays `F32`).
fn spans_stored(
    vision: &VisionMetadata,
    store: impl Fn(&str, &[u64]) -> u32,
) -> (Vec<VisionSourceSpan>, u64) {
    let mut names = vision_source_names(vision);
    names.reverse();
    let mut at = 64_u64;
    let spans = names
        .into_iter()
        .enumerate()
        .map(|(index, name)| {
            let (dimensions, class) = vision_source_dimensions(vision, &name).expect("a name");
            let encoding = if class == VISION_PLANE_ENCODING {
                store(&name, &dimensions)
            } else {
                class
            };
            let length = vision_source_length(&dimensions, encoding).expect("a length");
            let span = VisionSourceSpan {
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
    profile: &'static ResidentProfile,
    metadata: ResidentMetadata,
    admitted: AdmittedSourceDescriptor,
    snapshot: ContentHash,
    binding: BindingSchemaExpectation,
}

fn fixture(vision: VisionMetadata) -> Fixture {
    let (spans, length) = spans(&vision);
    fixture_of(vision, profile(), spans, length)
}

fn fixture_of(
    vision: VisionMetadata,
    profile: &'static ResidentProfile,
    spans: Vec<VisionSourceSpan>,
    length: u64,
) -> Fixture {
    let admitted = AdmittedSourceDescriptor {
        identity: hash("gguf-artifact", 5),
        length,
    };
    let snapshot = hash("model-snapshot", 6);
    let metadata = vision_resident_metadata(vision, snapshot.clone(), &admitted.identity, &spans)
        .expect("the metadata");
    Fixture {
        profile,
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
        manifest: Option<&'a crate::ExecutionManifest>,
    ) -> ResidentMetadataContext<'a> {
        ResidentMetadataContext {
            profile: self.profile,
            manifest,
            admitted_source: &self.admitted,
            expected_model_snapshot: &self.snapshot,
            expected_binding_schema: &self.binding,
        }
    }

    fn encode(&self, metadata: &ResidentMetadata) -> ExecutionArtifactResult<Vec<u8>> {
        metadata.encode(&self.context(None))
    }

    /// Encoded, finalized into a manifest over zero bytes, and decoded back.
    fn round_trip(&self, metadata: &ResidentMetadata) -> ExecutionArtifactResult<ResidentMetadata> {
        let bytes = self.encode(metadata)?;
        let leaves = metadata
            .sources
            .iter()
            .map(|source| chunk_leaves(&vec![0_u8; source.destination_length as usize]))
            .collect();
        let manifest = vision_manifest(metadata, &bytes, self.profile, &self.binding, leaves)?;
        let encoded = manifest.encode()?;
        let manifest = crate::ExecutionManifest::decode(&encoded)?;
        ResidentMetadata::decode(&bytes, &self.context(Some(&manifest)))
    }
}

fn reason(result: ExecutionArtifactResult<impl std::fmt::Debug>) -> String {
    format!("{:?}", result.expect_err("a refusal"))
}

/// **The vision block's bytes are the independent packer's.** `goldens/pack_profile_bodies.py`
/// builds `qwen-vision-v5.bin` from `profile-bodies.json` without calling this codec.
///
/// **Mutation caught.** A field moved, a width changed or a float stored as another width.
#[test]
fn the_vision_block_is_the_golden_the_python_packer_wrote() {
    let mut writer = Writer::with_capacity(0).expect("writer");
    qwen38_vision().encode(&mut writer);
    assert_eq!(
        writer.bytes,
        include_bytes!("../goldens/qwen-vision-v5.bin").as_slice()
    );
    assert_eq!(VisionMetadata::encoded_len(), writer.bytes.len());
    let mut reader = Reader {
        bytes: &writer.bytes,
        pos: 0,
    };
    assert_eq!(
        VisionMetadata::decode(&mut reader).expect("decode"),
        qwen38_vision()
    );
    assert_eq!(reader.pos, writer.bytes.len());
}

/// **The Qwen 3.8 geometry names the mmproj's 334 tensors** and the shape the loader states.
#[test]
fn the_qwen38_block_names_the_mmproj_tensors_and_its_shape() {
    let vision = qwen38_vision();
    vision.admit().expect("admitted");
    let names = vision_source_names(&vision);
    assert_eq!(names.len(), 334);
    assert!(names.windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!(
        vision_source_dimensions(&vision, "v.blk.26.attn_qkv.weight").expect("qkv"),
        (vec![1152, 3456], VISION_PLANE_ENCODING)
    );
    assert_eq!(
        vision_source_dimensions(&vision, "mm.2.weight").expect("mm.2"),
        (vec![4608, 5120], VISION_PLANE_ENCODING)
    );
    assert_eq!(
        vision_source_dimensions(&vision, "v.patch_embd.weight.1").expect("taps"),
        (vec![16, 16, 3, 1152], 0)
    );
    assert_eq!(
        vision_source_dimensions(&vision, "v.position_embd.weight").expect("positions"),
        (vec![1152, 2304], 0)
    );
    // a block past the count, and a non-canonical spelling of a block number, are no names
    assert!(vision_source_dimensions(&vision, "v.blk.27.ln1.weight").is_err());
    assert!(vision_source_dimensions(&vision, "v.blk.01.ln1.weight").is_err());
    let shape = vision.model_shape().expect("shape");
    assert_eq!(
        (shape.layers, shape.hidden, shape.head_dim, shape.context),
        (27, 1152, 72, 16_384)
    );
    assert_eq!(shape.vocabulary, 5120);
    assert_eq!(vision.patch_values(), 768);
    assert_eq!(vision.merged_width(), 4608);
}

#[test]
fn a_small_tower_round_trips_through_the_codec_and_its_manifest() {
    let fixture = fixture(small_vision());
    let decoded = fixture.round_trip(&fixture.metadata).expect("round trip");
    assert_eq!(decoded, fixture.metadata);
    assert_eq!(decoded.schedule_class, 2);
    assert!(decoded.layers.is_empty() && decoded.regions.is_empty());
    let bytes = fixture.encode(&fixture.metadata).expect("bytes");
    assert_eq!(&bytes[..27], VISION_METADATA_DOMAIN);
    // the planes on 256-byte boundaries in name order, the constants back to back
    let planes: Vec<(&str, u64)> = decoded
        .sources
        .iter()
        .filter(|s| s.destination_span == WEIGHTS_SPAN_KIND)
        .map(|s| (s.name.as_str(), s.destination_offset))
        .collect();
    assert_eq!(
        planes,
        [
            ("mm.0.weight", 0),
            ("mm.2.weight", 2048),
            ("v.blk.0.attn_out.weight", 2304),
            ("v.blk.0.attn_qkv.weight", 2560),
            ("v.blk.0.ffn_down.weight", 3072),
            ("v.blk.0.ffn_up.weight", 3328),
        ]
    );
    let (weights, metadata_offset) = vision_layout(&decoded).expect("layout");
    assert_eq!(weights, 3584);
    let constants: u64 = decoded
        .sources
        .iter()
        .filter(|s| s.destination_span == CONSTANTS_SPAN_KIND)
        .map(|s| s.destination_length)
        .sum();
    assert_eq!(metadata_offset, constants.next_multiple_of(8));
}

#[test]
fn the_profile_is_one_bf16_row_on_the_encoder_schedule() {
    let body = profile().decode_body().expect("body");
    assert_eq!(
        body.profile_kind,
        crate::ResidentProfileKind::QwenVisionTower
    );
    assert_eq!(body.recipes.len(), 1);
    assert_eq!(body.recipes[0].formats.len(), 1);
    assert_eq!(body.recipes[0].formats[0].destination_encoding, 1);
    assert_eq!(body.profile_kind.schedule_class(), VISION_SCHEDULE_CLASS);
    assert_eq!(VISION_SCHEDULE_CLASS, 2);
    assert!(!body.profile_kind.is_mixed() && !body.profile_kind.interleaves());
}

/// **Every rule of the block is held**, each by the block that breaks it.
///
/// **Mutation caught.** A rule dropped from `admit`.
#[test]
fn the_block_refuses_what_the_amendment_refuses() {
    type Break = (&'static str, fn(&mut VisionMetadata));
    let broken: [Break; 12] = [
        ("heads that do not divide", |v| v.heads = 7),
        ("no block", |v| v.blocks = 0),
        ("four channels", |v| v.channels = 4),
        ("a patch vector past 1024", |v| v.patch_size = 20),
        ("a position table of one", |v| v.position_side = 1),
        ("no merge", |v| v.spatial_merge = 0),
        ("rows past 4096", |v| v.max_rows = 4097),
        ("bounds out of order", |v| v.min_rows = 4097),
        ("a zero epsilon", |v| v.epsilon_bits = 0),
        ("a NaN rotary base", |v| {
            v.rope_theta_bits = f32::NAN.to_bits()
        }),
        ("a zero deviation", |v| v.image_std_bits[1] = 0),
        ("an infinite mean", |v| {
            v.image_mean_bits[2] = f32::INFINITY.to_bits();
        }),
    ];
    for (name, mutate) in broken {
        let mut vision = qwen38_vision();
        mutate(&mut vision);
        assert!(vision.admit().is_err(), "{name} must be refused");
    }
    assert!(qwen38_vision().admit().is_ok());
}

#[test]
fn the_structure_refuses_a_moved_plane_a_wrong_storage_and_a_seat_region() {
    let fixture = fixture(small_vision());
    let mut moved = fixture.metadata.clone();
    let plane = moved
        .sources
        .iter()
        .position(|s| s.name == "mm.2.weight")
        .expect("mm.2");
    moved.sources[plane].destination_offset += 256;
    assert!(reason(fixture.encode(&moved)).contains("layout is invalid"));
    let mut float = fixture.metadata.clone();
    float.sources[plane].source_encoding = 0;
    assert!(reason(fixture.encode(&float)).contains("layout is invalid"));
    let mut renamed = fixture.metadata.clone();
    renamed.sources[0].name = "mm.1.bias".to_owned();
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
    // the file's first tensor is at 64; `mm.0.bias` moved there lies across it and the next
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
    let vision = small_vision();
    let (mut spans, _) = spans(&vision);
    let identity = hash("gguf-artifact", 5);
    let snapshot = hash("model-snapshot", 6);
    let last = spans.pop().expect("a span");
    assert!(vision_resident_metadata(vision.clone(), snapshot.clone(), &identity, &spans).is_err());
    spans.push(VisionSourceSpan {
        dimensions: vec![1, 1],
        ..last
    });
    assert!(vision_resident_metadata(vision, snapshot, &identity, &spans).is_err());
}

/// **The vision block and version 5 are the tower's alone**, and the tower's profile takes no
/// other.
#[test]
fn a_vision_block_is_refused_under_another_profile() {
    let fixture = fixture(small_vision());
    let dense = resident_profiles()
        .expect("registry")
        .iter()
        .find(|profile| profile.name == "amd-dense-native")
        .expect("dense");
    let context = ResidentMetadataContext {
        profile: dense,
        manifest: None,
        admitted_source: &fixture.admitted,
        expected_model_snapshot: &fixture.snapshot,
        expected_binding_schema: &fixture.binding,
    };
    assert!(fixture.metadata.encode(&context).is_err());
    let mut whisper = fixture.metadata.clone();
    whisper.vision = None;
    assert!(fixture.encode(&whisper).is_err());
}

/// A tower whose matrix rows are whole `Q8_0` blocks: hidden 32 over two heads, a feed-forward of 64.
fn quantizable_vision() -> VisionMetadata {
    VisionMetadata {
        hidden: 32,
        feed_forward: 64,
        projection: 32,
        ..small_vision()
    }
}

/// **Version 2 reads a matrix as `F16` or raw `Q8_0` and keeps both as `F16`**, and version 1 refuses
/// both: the metadata round-trips under version 2 with each source's own length (a `Q8_0` row is
/// `columns / 32` blocks of 34 bytes in the file) and the destination's two bytes a value, and the
/// same sources are refused under version 1 by name.
///
/// **Mutation caught.** A `Q8_0` length computed as 2 bytes a value, a destination that is not
/// `F16`, or a version 1 profile that admits a second row.
#[test]
fn version_2_widens_q8_planes_to_f16_and_version_1_refuses_them() {
    let vision = quantizable_vision();
    let store = |name: &str, _: &[u64]| {
        if name.ends_with("ffn_down.weight") {
            VISION_HALF_ENCODING
        } else {
            VISION_Q8_ENCODING
        }
    };
    let (spans, length) = spans_stored(&vision, store);
    let v2 = fixture_of(vision.clone(), profile_v2(), spans.clone(), length);
    let mut q8 = 0;
    for source in &v2.metadata.sources {
        let elements = u64::from(source.destination_rows) * u64::from(source.destination_columns);
        match source.source_encoding {
            VISION_Q8_ENCODING => {
                q8 += 1;
                assert_eq!(source.source_byte_length, elements / 32 * 34);
                assert_eq!(source.destination_encoding, VISION_HALF_ENCODING);
                assert_eq!(source.destination_block_bytes, 2);
                assert_eq!(source.destination_length, elements * 2);
            }
            VISION_HALF_ENCODING => {
                assert_eq!(source.source_byte_length, elements * 2);
                assert_eq!(source.destination_encoding, VISION_HALF_ENCODING);
                assert_eq!(source.destination_length, elements * 2);
            }
            _ => assert_eq!(source.destination_encoding, source.source_encoding),
        }
    }
    assert_eq!(q8, 5, "qkv, out, ffn_up and the two merger matrices");
    assert_eq!(
        v2.round_trip(&v2.metadata).expect("round trip"),
        v2.metadata
    );
    // the same sources under version 1
    let mut v1 = fixture_of(vision, profile(), spans, length);
    v1.metadata = v2.metadata.clone();
    assert!(reason(v1.encode(&v1.metadata)).contains("layout is invalid"));
}

/// **A `Q8_0` row is whole blocks.** A matrix whose rows are 8 values is refused when it names
/// `Q8_0` (the real mmproj stores such a tensor as `F16`), and `F16` of it is fine.
#[test]
fn a_q8_plane_must_be_whole_blocks() {
    assert!(vision_source_length(&[8, 4], VISION_Q8_ENCODING).is_err());
    assert_eq!(
        vision_source_length(&[64, 4], VISION_Q8_ENCODING).expect("whole blocks"),
        4 * 2 * 34
    );
    assert_eq!(
        vision_source_length(&[8, 4], VISION_HALF_ENCODING).expect("half"),
        64
    );
    let vision = small_vision();
    let (mut spans, _) = spans(&vision);
    for span in spans.iter_mut().filter(|span| span.name == "mm.2.weight") {
        span.encoding = VISION_Q8_ENCODING;
    }
    let admitted = hash("gguf-artifact", 5);
    assert!(
        vision_resident_metadata(vision, hash("model-snapshot", 6), &admitted, &spans).is_err()
    );
}

/// **The widening is `f16(f32(scale) * f32(code))`, round to nearest even.** Every `F16` bit pattern
/// survives `f32` and back (the conversion pair is an identity on the finite values), the rounding
/// ties go to even and overflow to infinity, and a block widens to 32 little-endian halves.
///
/// **Mutation caught.** A rounding that truncates, a tie that goes up, a subnormal half flushed to
/// zero, or a scale read from the wrong bytes.
#[test]
fn the_q8_widening_rounds_to_nearest_even() {
    for bits in 0..=u16::MAX {
        let exponent = (bits >> 10) & 0x1f;
        if exponent == 31 {
            continue;
        }
        assert_eq!(f32_to_f16(f16_to_f32(bits)), bits, "{bits:#06x}");
    }
    // 1 + 2^-11 is the midpoint of 1 and 1 + 2^-10: ties to even keeps 1; 1 + 3 * 2^-11 goes up to 1 + 2^-9
    assert_eq!(f32_to_f16(1.0 + 2.0_f32.powi(-11)), 0x3c00);
    assert_eq!(f32_to_f16(1.0 + 3.0 * 2.0_f32.powi(-11)), 0x3c02);
    assert_eq!(
        f32_to_f16(1.0 + 2.0_f32.powi(-11) + 2.0_f32.powi(-20)),
        0x3c01
    );
    // the largest half, the first value that overflows, the smallest subnormal and half of it (a tie to even: zero)
    assert_eq!(f32_to_f16(65504.0), 0x7bff);
    assert_eq!(f32_to_f16(65520.0), 0x7c00);
    assert_eq!(f32_to_f16(2.0_f32.powi(-24)), 0x0001);
    assert_eq!(f32_to_f16(2.0_f32.powi(-25)), 0x0000);
    assert_eq!(f32_to_f16(-2.0_f32.powi(-24) * 1.5), 0x8002);
    // a block: scale 0.0625 (0x2c00), codes -128, -1, 0, 1, 127 and the rest 3
    let mut block = vec![0x00, 0x2c];
    let codes: Vec<i8> = [-128, -1, 0, 1, 127]
        .into_iter()
        .chain(std::iter::repeat_n(3, 27))
        .collect();
    block.extend(codes.iter().map(|code| *code as u8));
    let widened = vision_widen_q8_to_f16(&block);
    assert_eq!(widened.len(), 64);
    let value = |index: usize| {
        f16_to_f32(u16::from_le_bytes([
            widened[2 * index],
            widened[2 * index + 1],
        ]))
    };
    assert_eq!(
        [value(0), value(1), value(2), value(3), value(4), value(5)],
        [-8.0, -0.0625, 0.0, 0.0625, 7.9375, 0.1875]
    );
}

/// **A scale that is infinite or `NaN` is refused**, and a finite one (zero, subnormal, the largest half) is not: an infinite scale makes all 32 values of
/// its block infinite or `NaN`.
///
/// **Mutation caught.** A test of the sign bit, or of the mantissa alone, in place of the exponent field.
#[test]
fn a_q8_block_with_a_non_finite_scale_is_refused() {
    let block = |scale: u16| {
        let mut bytes = scale.to_le_bytes().to_vec();
        bytes.extend([1_u8; 32]);
        bytes
    };
    for finite in [0x0000_u16, 0x8000, 0x0001, 0x03ff, 0x2c00, 0x7bff, 0xfbff] {
        assert!(vision_q8_scales_are_finite(&block(finite)), "{finite:#06x}");
    }
    for refused in [0x7c00_u16, 0xfc00, 0x7c01, 0x7e00, 0xffff] {
        assert!(
            !vision_q8_scales_are_finite(&block(refused)),
            "{refused:#06x}"
        );
    }
    // one bad block among good ones
    let mut payload = block(0x2c00);
    payload.extend(block(0x7c00));
    payload.extend(block(0x2c00));
    assert!(!vision_q8_scales_are_finite(&payload));
}

/// **Each version holds its own rows.** A profile that says version 1 but lists version 2's three rows, and one that says version 2 with version 1's single
/// row, are refused at the structure; the registry's two bodies are accepted.
///
/// **Mutation caught.** A version 1 manifest that carries an extra `F16` row.
#[test]
fn each_profile_version_holds_its_own_rows() {
    let vision = quantizable_vision();
    let (spans, length) = spans(&vision);
    let with_rows_of =
        |version: u32, rows_of: &'static ResidentProfile| -> &'static ResidentProfile {
            Box::leak(Box::new(ResidentProfile {
                name: "qwen3vl-vision-tower",
                version,
                body: rows_of.body,
                body_hash: rows_of.body_hash.clone(),
                schema_ref: rows_of.schema_ref.clone(),
            }))
        };
    let accepted = fixture_of(vision.clone(), profile(), spans.clone(), length);
    accepted
        .encode(&accepted.metadata)
        .expect("version 1 as registered");
    let extra_row = fixture_of(
        vision.clone(),
        with_rows_of(1, profile_v2()),
        spans.clone(),
        length,
    );
    assert!(reason(extra_row.encode(&extra_row.metadata)).contains("header is not canonical"));
    let missing_rows = fixture_of(vision, with_rows_of(2, profile()), spans, length);
    assert!(
        reason(missing_rows.encode(&missing_rows.metadata)).contains("header is not canonical")
    );
}
