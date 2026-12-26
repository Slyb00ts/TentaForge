// =============================================================================
// File: nemochonk_vision_tests.rs
// Description: The Nano vision tower profile's codec tests: its block against the independent golden, the Preview's 277 tensors and shape, a small tower of three storages built, encoded, finalized into a manifest and decoded back, and the refusals the amendment adds.
// Example: cargo test -p tenta-execution-artifact nemochonk_vision
// =============================================================================

use super::*;
use crate::metadata::{vision_layout, vision_manifest};
use crate::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, NEMOCHONK_VISION_PROFILE_NAME, Reader,
    ResidentProfile, ResidentProfileKind, Writer, chunk_leaves, resident_profiles,
};
use tenta_core_types::SchemaId;

fn hash(name: &str, value: u8) -> ContentHash {
    ContentHash::new(SchemaId::of_source(name).expect("schema"), [value; 32])
}

/// The Preview's block, as `goldens/profile-bodies.json` (`nemochonk_vision_v15`) packs it.
fn preview() -> VisionMetadata {
    VisionMetadata {
        hidden: 2048,
        heads: 16,
        feed_forward: 6144,
        blocks: 30,
        channels: 3,
        patch_size: 14,
        position_side: 110,
        spatial_merge: 2,
        projection: 3072,
        min_rows: 1,
        max_rows: 3079,
        epsilon_bits: 1e-5_f32.to_bits(),
        rope_theta_bits: 10_000.0_f32.to_bits(),
        image_mean_bits: [0.481_454_67_f32, 0.457_827_5, 0.408_210_72].map(f32::to_bits),
        image_std_bits: [0.26862955_f32, 0.261_302_6, 0.275_777_1].map(f32::to_bits),
    }
}

/// One block of width 32 over two heads, an image of at most two merged rows a side.
fn small() -> VisionMetadata {
    VisionMetadata {
        hidden: 32,
        heads: 2,
        feed_forward: 64,
        blocks: 1,
        patch_size: 2,
        position_side: 4,
        projection: 32,
        max_rows: 5,
        ..preview()
    }
}

/// The tower's tensors as a GGUF holds them, back to back from offset 64 in reverse name order,
/// each matrix the graph does not read as `F32` alone stored as `store(name)` says.
fn spans(vision: &VisionMetadata, store: impl Fn(&str) -> u32) -> (Vec<VisionSourceSpan>, u64) {
    let mut at = 64;
    let mut sources = nemochonk_vision_sources(vision);
    sources.reverse();
    let spans = sources
        .into_iter()
        .enumerate()
        .map(|(index, (name, dimensions))| {
            let encoding = if is_f32_alone(&name, &dimensions) {
                CONSTANT_ENCODING
            } else {
                store(&name)
            };
            let format = NEMOCHONK_VISION_FORMATS
                .iter()
                .find(|format| format.1 == encoding)
                .expect("a format");
            let length =
                dimensions.iter().product::<u64>() / u64::from(format.2) * u64::from(format.3);
            let offset = at;
            at += length;
            VisionSourceSpan {
                name,
                offset,
                length,
                dimensions,
                encoding,
                content_hash: hash("tentaforge-model-source", index as u8 + 1),
            }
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

fn profile() -> &'static ResidentProfile {
    resident_profiles()
        .expect("registry")
        .iter()
        .find(|profile| profile.name == NEMOCHONK_VISION_PROFILE_NAME)
        .expect("the Nano tower's profile")
}

/// The small tower with `Q8_0`, `F16` and `BF16` matrices.
fn fixture() -> Fixture {
    let (spans, length) = spans(&small(), |name| match name {
        "mm.1.weight" => 1,
        "mm.2.weight" => 2,
        _ => 9,
    });
    let admitted = AdmittedSourceDescriptor {
        identity: hash("gguf-artifact", 5),
        length,
    };
    let snapshot = hash("model-snapshot", 6);
    Fixture {
        metadata: nemochonk_vision_resident_metadata(
            small(),
            snapshot.clone(),
            &admitted.identity,
            &spans,
        )
        .expect("the metadata"),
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
        profile: &'a ResidentProfile,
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
}

/// **The block's bytes are the independent packer's** (`goldens/pack_profile_bodies.py`), and the
/// Preview's block names the file's 277 tensors.
#[test]
fn the_preview_block_is_the_packers_and_names_the_files_tensors() {
    let mut writer = Writer::with_capacity(0).expect("writer");
    preview().encode(&mut writer);
    assert_eq!(
        writer.bytes,
        include_bytes!("../goldens/nemochonk-vision-v15.bin").as_slice()
    );
    let mut reader = Reader {
        bytes: &writer.bytes,
        pos: 0,
    };
    assert_eq!(VisionMetadata::decode(&mut reader), Ok(preview()));
    let sources = nemochonk_vision_sources(&preview());
    assert_eq!(sources.len(), 277);
    let dimensions = |name: &str| {
        &sources
            .iter()
            .find(|source| source.0 == name)
            .expect("a name")
            .1
    };
    assert_eq!(dimensions("v.patch_embd.weight"), &[14, 14, 3, 2048]);
    assert_eq!(dimensions("mm.patch_merger.weight"), &[8192, 2048]);
    assert_eq!(dimensions("v.blk.29.ffn_down.weight"), &[6144, 2048]);
    let shape = nemochonk_vision_shape(&preview()).expect("a shape");
    assert_eq!(
        (shape.layers, shape.hidden, shape.head_dim),
        (30, 2048, 128)
    );
    assert_eq!((shape.context, shape.vocabulary), (12_100, 3072));
}

/// **A small tower of three storages round-trips**, every matrix on a 256-byte boundary in its
/// file's encoding and every vector in the constants span.
#[test]
fn a_small_nano_tower_keeps_every_storage_through_the_codec_and_its_manifest() {
    let fixture = fixture();
    let metadata = &fixture.metadata;
    let bytes = fixture.encode(metadata).expect("bytes");
    assert_eq!(&bytes[..28], NEMOCHONK_VISION_METADATA_DOMAIN);
    let leaves = metadata
        .sources
        .iter()
        .map(|source| chunk_leaves(&vec![0_u8; source.destination_length as usize]))
        .collect();
    let manifest =
        vision_manifest(metadata, &bytes, profile(), &fixture.binding, leaves).expect("a manifest");
    let manifest = crate::ExecutionManifest::decode(&manifest.encode().expect("its bytes"))
        .expect("the manifest decodes");
    let decoded = ResidentMetadata::decode(&bytes, &fixture.context(profile(), Some(&manifest)))
        .expect("round trip");
    assert_eq!(&decoded, metadata);
    assert_eq!(decoded.schedule_class, 2);
    let source = |name: &str| {
        decoded
            .sources
            .iter()
            .find(|source| source.name == name)
            .expect("a source")
    };
    let placed = |name: &str| {
        let source = source(name);
        (
            source.destination_encoding,
            source.destination_rows,
            source.destination_columns,
            source.destination_length,
        )
    };
    assert_eq!(placed("v.blk.0.ffn_up.weight"), (9, 64, 32, 64 * 34));
    assert_eq!(placed("mm.1.weight"), (1, 32, 32, 32 * 32 * 2));
    assert_eq!(placed("mm.2.weight"), (2, 32, 32, 32 * 32 * 2));
    // the patch embedding is one row of `3 x 2 x 2` values a hidden unit
    assert_eq!(placed("v.patch_embd.weight"), (0, 32, 12, 32 * 12 * 4));
    assert_eq!(
        source("v.patch_embd.weight").destination_span,
        WEIGHTS_SPAN_KIND
    );
    assert_eq!(
        source("v.pre_ln.weight").destination_span,
        CONSTANTS_SPAN_KIND
    );
    assert!(
        decoded
            .sources
            .iter()
            .filter(|source| source.destination_span == WEIGHTS_SPAN_KIND)
            .all(|source| source.destination_offset.is_multiple_of(256))
    );
    let (weights, constants) = vision_layout(&decoded).expect("layout");
    assert_eq!(
        (weights, constants),
        (manifest.spans[0].length, manifest.sections[0].offset)
    );
}

/// **The two towers' profiles take each other's metadata for none of theirs**: kind 20 is its own,
/// on the towers' schedule class, and version 5's profile refuses version 15's section.
#[test]
fn each_tower_profile_refuses_the_others_metadata() {
    let body = profile().decode_body().expect("body");
    assert_eq!(body.profile_kind, ResidentProfileKind::NemoChonkVision);
    assert_eq!(body.profile_kind.schedule_class(), VISION_SCHEDULE_CLASS);
    assert!(!body.profile_kind.is_mixed() && !body.profile_kind.interleaves());
    let fixture = fixture();
    for other in resident_profiles()
        .expect("registry")
        .iter()
        .filter(|other| other.name != NEMOCHONK_VISION_PROFILE_NAME)
    {
        assert!(
            fixture
                .metadata
                .encode(&fixture.context(other, None))
                .is_err(),
            "{} takes a Nano tower",
            other.name
        );
    }
    let mut qwen = fixture.metadata.clone();
    qwen.metadata_version = 5;
    assert!(fixture.encode(&qwen).is_err());
}

/// **What the amendment refuses**: a geometry the tower does not have, a tensor that is missing,
/// foreign, reshaped, cut short or in a storage the tower does not hold there, and a section that is
/// not the one its spans build.
#[test]
fn a_nano_tower_of_another_geometry_storage_or_layout_is_refused() {
    type Break = fn(&mut VisionMetadata);
    let broken: [Break; 5] = [
        |v| v.max_rows += 1,
        |v| v.min_rows = 2,
        |v| v.position_side = 109,
        |v| v.heads = 1024,
        |v| v.epsilon_bits = 0,
    ];
    for (index, mutate) in broken.iter().enumerate() {
        let mut vision = preview();
        mutate(&mut vision);
        assert!(admit_nemochonk_vision(&vision).is_err(), "case {index}");
    }
    let built = |spans: &[VisionSourceSpan]| {
        nemochonk_vision_resident_metadata(
            small(),
            hash("model-snapshot", 6),
            &hash("gguf-artifact", 5),
            spans,
        )
    };
    let (sound, _) = spans(&small(), |_| 9);
    built(&sound).expect("the sound tower");
    let at = |name: &str| sound.iter().position(|s| s.name == name).expect("a name");
    let (embedding, up) = (at("v.patch_embd.weight"), at("v.blk.0.ffn_up.weight"));
    type Spoil<'a> = &'a dyn Fn(&mut Vec<VisionSourceSpan>);
    let refused: [(&str, Spoil<'_>); 7] = [
        ("missing", &|s| drop(s.pop())),
        ("foreign", &|s| {
            s[up].name = "v.blk.0.ffn_up.bias".to_owned()
        }),
        ("reshaped", &|s| s[up].dimensions.reverse()),
        ("cut short", &|s| s[up].length -= 34),
        ("an unknown storage", &|s| s[up].encoding = 180),
        ("a half-precision patch embedding", &|s| {
            s[embedding].encoding = 2;
            s[embedding].length /= 2;
        }),
        ("overlapping", &|s| s[up].offset = s[embedding].offset),
    ];
    for (name, mutate) in refused {
        let mut spans = sound.clone();
        mutate(&mut spans);
        assert!(built(&spans).is_err(), "{name}");
    }
    let fixture = fixture();
    let sections: [fn(&mut ResidentMetadata); 5] = [
        |m| m.sources[0].destination_offset += 256,
        |m| m.sources[0].destination_columns += 1,
        |m| m.shape.context += 1,
        |m| m.sources.swap(0, 1),
        |m| m.sources[0].source_byte_offset = u64::MAX,
    ];
    for (index, mutate) in sections.iter().enumerate() {
        let mut metadata = fixture.metadata.clone();
        mutate(&mut metadata);
        assert!(fixture.encode(&metadata).is_err(), "section {index}");
    }
}
