// =============================================================================
// File: voice_tests.rs
// Description: The Piper profile's codec tests: the voice block against its independent golden, a small voice's metadata built, encoded, finalized into a manifest and decoded back, and the refusals of every rule the amendment adds.
// Example: cargo test -p tenta-execution-artifact voice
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

/// The fixture voice of `goldens/profile-bodies.json` (`piper_voice_v4`).
fn fixture_voice() -> VoiceMetadata {
    VoiceMetadata {
        sample_rate: 22_050,
        hop: 256,
        max_frames_per_id: 64,
        symbol_count: 5,
        speaker_count: 1,
        noise_scale_bits: 0.5_f32.to_bits(),
        length_scale_bits: 1.0_f32.to_bits(),
        noise_w_bits: 0.75_f32.to_bits(),
        language: "en".to_owned(),
        license: "CC0-1.0".to_owned(),
        phonemes: vec![(94, vec![1]), (95, vec![2, 3]), (601, vec![4])],
        convs: vec![
            VoiceConv {
                scope: "/dec/conv_pre".to_owned(),
                weight: "onnx::Conv_1".to_owned(),
                bias: "dec.conv_pre.bias".to_owned(),
                dilation: 1,
                pad: 3,
                stride: 1,
                groups: 1,
                transposed: false,
            },
            VoiceConv {
                scope: "/dec/ups.0".to_owned(),
                weight: "onnx::ConvTranspose_2".to_owned(),
                bias: String::new(),
                dilation: 1,
                pad: 0,
                stride: 8,
                groups: 1,
                transposed: true,
            },
        ],
    }
}

fn profile() -> &'static ResidentProfile {
    resident_profiles()
        .expect("registry")
        .iter()
        .find(|profile| profile.name == "piper-vits")
        .expect("the Piper profile")
}

fn spans() -> Vec<VoiceSourceSpan> {
    // a file's order is its own, not the codec's
    [
        ("onnx::ConvTranspose_2", vec![4_u64, 2, 16]),
        ("onnx::Conv_1", vec![4, 2, 3]),
        ("dec.conv_pre.bias", vec![4]),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, (name, dimensions))| VoiceSourceSpan {
        name: name.to_owned(),
        dimensions,
        content_hash: hash("tentaforge-model-source", index as u8 + 1),
    })
    .collect()
}

struct Fixture {
    metadata: ResidentMetadata,
    admitted: AdmittedSourceDescriptor,
    snapshot: ContentHash,
    binding: BindingSchemaExpectation,
}

fn fixture(voice: VoiceMetadata) -> Fixture {
    let spans = spans();
    let admitted = AdmittedSourceDescriptor {
        identity: hash(VOICE_SOURCE_DOMAIN, 5),
        length: voice_stream_length(&spans).expect("stream length"),
    };
    let snapshot = hash("model-snapshot", 6);
    let metadata = voice_resident_metadata(voice, snapshot.clone(), &admitted.identity, &spans)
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
        manifest: Option<&'a crate::ExecutionManifest>,
    ) -> ResidentMetadataContext<'a> {
        ResidentMetadataContext {
            profile: profile(),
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
        let manifest = voice_manifest(metadata, &bytes, profile(), &self.binding, leaves)?;
        let encoded = manifest.encode()?;
        let manifest = crate::ExecutionManifest::decode(&encoded)?;
        ResidentMetadata::decode(&bytes, &self.context(Some(&manifest)))
    }
}

fn reason(result: ExecutionArtifactResult<impl std::fmt::Debug>) -> String {
    format!("{:?}", result.expect_err("a refusal"))
}

/// **The voice block's bytes are the independent packer's.** `goldens/pack_profile_bodies.py`
/// builds `piper-voice-v4.bin` from `profile-bodies.json` without calling this codec.
///
/// **Mutation caught.** A field moved, a width changed or a scale stored as text.
#[test]
fn the_voice_block_is_the_golden_the_python_packer_wrote() {
    let mut writer = Writer::with_capacity(0).expect("writer");
    fixture_voice().encode(&mut writer).expect("encode");
    assert_eq!(
        writer.bytes,
        include_bytes!("../goldens/piper-voice-v4.bin").as_slice()
    );
    let mut length = 0;
    fixture_voice().encoded_len(&mut length).expect("length");
    assert_eq!(length, writer.bytes.len());
    let mut reader = Reader {
        bytes: &writer.bytes,
        pos: 0,
    };
    assert_eq!(
        VoiceMetadata::decode(&mut reader).expect("decode"),
        fixture_voice()
    );
    assert_eq!(reader.pos, writer.bytes.len());
}

#[test]
fn a_small_voice_round_trips_through_the_codec_and_its_manifest() {
    let fixture = fixture(fixture_voice());
    let decoded = fixture.round_trip(&fixture.metadata).expect("round trip");
    assert_eq!(decoded, fixture.metadata);
    assert_eq!(decoded.schedule_class, 3);
    assert!(decoded.layers.is_empty() && decoded.regions.is_empty());
    let bytes = fixture.encode(&fixture.metadata).expect("bytes");
    assert_eq!(&bytes[..27], VOICE_METADATA_DOMAIN);
    let names: Vec<&str> = decoded.sources.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(
        names,
        ["dec.conv_pre.bias", "onnx::ConvTranspose_2", "onnx::Conv_1"]
    );
    // back to back from zero, in name order
    assert_eq!(decoded.sources[1].destination_offset, 16);
    assert_eq!(decoded.sources[2].destination_offset, 16 + 4 * 2 * 16 * 4);
    assert_eq!(decoded.sources[1].source_byte_offset, 16);
}

#[test]
fn the_profile_is_one_f32_row_on_the_voice_schedule() {
    let body = profile().decode_body().expect("body");
    assert_eq!(body.profile_kind, crate::ResidentProfileKind::PiperVits);
    assert_eq!(body.recipes.len(), 1);
    assert_eq!(body.recipes[0].formats.len(), 1);
    assert_eq!(body.profile_kind.schedule_class(), VOICE_SCHEDULE_CLASS);
    assert!(!body.profile_kind.is_mixed() && !body.profile_kind.interleaves());
}

/// **Every rule of the block is held**, each by the voice that breaks it.
///
/// **Mutation caught.** A rule dropped from `admit`.
#[test]
fn the_block_refuses_what_the_amendment_refuses() {
    type Break = (&'static str, fn(&mut VoiceMetadata));
    let broken: [Break; 10] = [
        ("several speakers", |v| v.speaker_count = 2),
        ("a zero hop", |v| v.hop = 0),
        ("a zero rate", |v| v.sample_rate = 0),
        ("frames past the bound", |v| {
            v.max_frames_per_id = (1 << 16) + 1
        }),
        ("a negative length scale", |v| {
            v.length_scale_bits = (-1.0_f32).to_bits();
        }),
        ("a NaN noise", |v| v.noise_scale_bits = f32::NAN.to_bits()),
        ("an id outside the alphabet", |v| v.phonemes[0].1 = vec![5]),
        ("an unsorted phoneme map", |v| v.phonemes.swap(0, 1)),
        ("a space in the licence", |v| v.license = "CC 0".to_owned()),
        ("an unsorted table", |v| v.convs.swap(0, 1)),
    ];
    for (name, mutate) in broken {
        let mut voice = fixture_voice();
        mutate(&mut voice);
        assert!(voice.admit().is_err(), "{name} must be refused");
    }
    assert!(fixture_voice().admit().is_ok());
}

#[test]
fn the_structure_refuses_a_missing_weight_a_flat_weight_and_a_moved_source() {
    let fixture = fixture(fixture_voice());
    let mut missing = fixture.metadata.clone();
    missing.voice.as_mut().expect("voice").convs[0].weight = "nope".to_owned();
    assert!(reason(fixture.encode(&missing)).contains("names a weight the voice lacks"));
    let mut flat = fixture.metadata.clone();
    flat.voice.as_mut().expect("voice").convs[0].weight = "dec.conv_pre.bias".to_owned();
    assert!(reason(fixture.encode(&flat)).contains("weight or bias is invalid"));
    let mut moved = fixture.metadata.clone();
    moved.sources[1].destination_offset += 4;
    assert!(reason(fixture.encode(&moved)).contains("layout is invalid"));
    let mut half = fixture.metadata.clone();
    half.sources[0].source_encoding = 2;
    assert!(fixture.encode(&half).is_err());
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
    let mut wrong_length = Fixture {
        admitted: AdmittedSourceDescriptor {
            identity: fixture.admitted.identity.clone(),
            length: fixture.admitted.length + 4,
        },
        ..fixture
    };
    wrong_length.snapshot = hash("model-snapshot", 6);
    assert!(reason(wrong_length.encode(&wrong_length.metadata)).contains("canonical stream"));
}

/// **The voice block and version 4 are Piper's alone**, and Piper's profile takes no other.
#[test]
fn a_voice_block_is_refused_under_another_profile() {
    let fixture = fixture(fixture_voice());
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
}
