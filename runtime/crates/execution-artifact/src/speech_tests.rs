// =============================================================================
// File: speech_tests.rs
// Description: The Whisper profile's codec tests: a small encoder-decoder's metadata built, encoded, finalized into a manifest and decoded back, base's source count, and the refusals of every rule the amendment adds.
// Example: cargo test -p tenta-execution-artifact speech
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

fn small() -> SpeechMetadata {
    SpeechMetadata {
        mel_bins: 4,
        audio_context: 3,
        audio_state: 8,
        audio_heads: 2,
        audio_layers: 1,
        text_context: 5,
        text_state: 8,
        text_heads: 2,
        text_layers: 2,
        vocabulary: 12,
        weight_form: WEIGHT_FORM_FP16,
        vocabulary_entries: vec![
            b"a".to_vec(),
            b" the".to_vec(),
            vec![0xff, 0xfe],
            Vec::new(),
        ],
    }
}

fn profile() -> &'static ResidentProfile {
    resident_profiles()
        .expect("registry")
        .iter()
        .find(|profile| profile.name == "whisper-encoder-decoder")
        .expect("the Whisper profile")
}

/// The file's tensors laid out back to back, as a GGML file stores them after its header.
fn spans(speech: &SpeechMetadata) -> (Vec<WhisperSourceSpan>, u64) {
    let mut names = whisper_source_names(speech).expect("names");
    // a file's order is its own, not the codec's
    names.reverse();
    let mut offset = 64_u64;
    let mut spans = Vec::new();
    for (index, name) in names.into_iter().enumerate() {
        let (dimensions, encoding) = whisper_source_dimensions(speech, &name).expect("dimensions");
        let elements: u64 = dimensions.iter().product();
        let length = elements * if encoding == 0 { 4 } else { 2 };
        spans.push(WhisperSourceSpan {
            name,
            offset,
            length,
            dimensions,
            encoding,
            content_hash: hash("tentaforge-model-source", (index % 250) as u8 + 1),
        });
        offset += length + 32;
    }
    (spans, offset)
}

struct Fixture {
    metadata: ResidentMetadata,
    admitted: AdmittedSourceDescriptor,
    snapshot: ContentHash,
    binding: BindingSchemaExpectation,
}

fn fixture(speech: SpeechMetadata) -> Fixture {
    let (spans, file_length) = spans(&speech);
    let admitted = AdmittedSourceDescriptor {
        identity: hash(WHISPER_SOURCE_DOMAIN, 5),
        length: file_length,
    };
    let snapshot = hash("model-snapshot", 6);
    let metadata = whisper_resident_metadata(speech, snapshot.clone(), &admitted.identity, &spans)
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
        let manifest = whisper_manifest(metadata, &bytes, profile(), &self.binding, leaves)?;
        let encoded = manifest.encode()?;
        let manifest = crate::ExecutionManifest::decode(&encoded)?;
        ResidentMetadata::decode(&bytes, &self.context(Some(&manifest)))
    }
}

#[test]
fn a_small_whisper_round_trips_through_the_codec_and_its_manifest() {
    let fixture = fixture(small());
    let decoded = fixture.round_trip(&fixture.metadata).expect("round trip");
    assert_eq!(decoded, fixture.metadata);
    let speech = decoded.speech.as_ref().expect("speech block");
    assert_eq!(speech.vocabulary_entries[2], vec![0xff, 0xfe]);
    assert_eq!(decoded.layers[0].layer_kind, 2);
    assert_eq!(decoded.layers[1].layer_kind, CROSS_ATTENTION_LAYER);
    assert_eq!(decoded.head_source_index, decoded.embedding_source_index);
    assert_eq!(decoded.schedule_class, 2);
    let bytes = fixture.encode(&fixture.metadata).expect("bytes");
    assert_eq!(&bytes[..27], SPEECH_METADATA_DOMAIN);
    // the half-precision planes are row-major copies; the convolutions are rows of `in x kernel`
    let conv = decoded
        .sources
        .iter()
        .find(|source| source.name == "encoder.conv1.weight")
        .expect("conv1");
    assert_eq!((conv.destination_rows, conv.destination_columns), (8, 12));
    assert_eq!(conv.destination_encoding, 2);
    assert_eq!(conv.destination_offset % 256, 0);
}

/// **Base's sources are the GGML file's 245 tensors and the mel filters.**
#[test]
fn base_names_every_tensor_of_its_file_and_the_mel_filters() {
    let base = SpeechMetadata {
        mel_bins: 80,
        audio_context: 1500,
        audio_state: 512,
        audio_heads: 8,
        audio_layers: 6,
        text_context: 448,
        text_state: 512,
        text_heads: 8,
        text_layers: 6,
        vocabulary: 51_865,
        weight_form: WEIGHT_FORM_FP16,
        vocabulary_entries: Vec::new(),
    };
    let names = whisper_source_names(&base).expect("names");
    assert_eq!(names.len(), 246);
    assert!(names.contains(&"decoder.blocks.5.cross_attn.key.weight".to_owned()));
    assert!(names.contains(&MEL_FILTERS_SOURCE.to_owned()));
    assert_eq!(
        whisper_source_dimensions(&base, "decoder.blocks.0.cross_attn.key.weight").expect("key"),
        (vec![512, 512], 2)
    );
    assert_eq!(
        whisper_source_dimensions(&base, MEL_FILTERS_SOURCE).expect("mel"),
        (vec![201, 80], 0)
    );
    let shape = base.model_shape().expect("shape");
    assert_eq!(
        (shape.layers, shape.hidden, shape.vocabulary, shape.context),
        (12, 512, 51_865, 448)
    );
}

/// **A file that is not the shape is refused by the builder**, before any layout.
#[test]
fn the_builder_refuses_a_file_that_is_not_its_shape() {
    let speech = small();
    let (good, _) = spans(&speech);
    let build = |spans: &[WhisperSourceSpan]| {
        whisper_resident_metadata(
            small(),
            hash("model-snapshot", 6),
            &hash(WHISPER_SOURCE_DOMAIN, 5),
            spans,
        )
    };
    assert!(build(&good).is_ok());
    assert!(build(&good[1..]).is_err(), "a missing tensor");
    let mut extra = good.clone();
    extra.push(WhisperSourceSpan {
        name: "decoder.extra".to_owned(),
        ..good[0].clone()
    });
    assert!(build(&extra).is_err(), "an extra tensor");
    let mut f32_matrix = good.clone();
    let at = f32_matrix
        .iter()
        .position(|s| s.name == "decoder.blocks.0.attn.query.weight")
        .expect("q");
    f32_matrix[at].encoding = 0;
    assert!(build(&f32_matrix).is_err(), "an f32 matrix");
    let mut wrong = good.clone();
    wrong[at].dimensions = vec![8, 9];
    assert!(build(&wrong).is_err(), "other dimensions");
    let mut short = good.clone();
    short[at].length -= 2;
    assert!(build(&short).is_err(), "a short payload");
    let wide = SpeechMetadata {
        vocabulary: 3,
        ..small()
    };
    assert!(
        whisper_resident_metadata(
            wide,
            hash("model-snapshot", 6),
            &hash(WHISPER_SOURCE_DOMAIN, 5),
            &good
        )
        .is_err(),
        "more stored entries than the model's vocabulary"
    );
    let odd = SpeechMetadata {
        audio_heads: 3,
        ..small()
    };
    assert!(
        whisper_source_names(&odd).is_err(),
        "heads that do not divide"
    );
}

/// **The codec refuses every rule the amendment adds**, in its own encoder.
#[test]
fn the_codec_refuses_what_the_amendment_does_not_admit() {
    let fixture = fixture(small());
    let refused = |edit: &dyn Fn(&mut ResidentMetadata)| {
        let mut metadata = fixture.metadata.clone();
        edit(&mut metadata);
        fixture.encode(&metadata).is_err()
    };
    assert!(!refused(&|_| {}));
    assert!(refused(&|m| m.metadata_version = 1), "version 1");
    assert!(refused(&|m| m.speech = None), "no speech block");
    assert!(
        refused(&|m| m.architecture_name = "llama".to_owned()),
        "another architecture"
    );
    assert!(refused(&|m| m.schedule_class = 1), "another schedule class");
    assert!(
        refused(&|m| m.shape.context = 6),
        "a shape the block does not determine"
    );
    assert!(
        refused(&|m| m.layers[1].layer_kind = 0),
        "a decoder block of kind 0"
    );
    assert!(
        refused(&|m| m.layers[0].layer_kind = CROSS_ATTENTION_LAYER),
        "an encoder block of kind 4"
    );
    assert!(
        refused(&|m| m.layers[1].planes.swap(4, 5)),
        "roles out of order"
    );
    assert!(
        refused(&|m| m.regions[1].state_role = 1),
        "a cross region of another role"
    );
    assert!(
        refused(&|m| m.regions[0].layer_start = 0),
        "a cache over the encoder"
    );
    assert!(
        refused(&|m| m.head_source_index = m.output_norm_source_index),
        "an untied head"
    );
    assert!(refused(&|m| m.sources.swap(0, 1)), "sources out of order");
    assert!(
        refused(&|m| m.sources[3].destination_offset += 4),
        "a moved source"
    );
    assert!(
        refused(&|m| m.sources[3].source_artifact_hash = hash("gguf-artifact", 5)),
        "a foreign artifact"
    );
    // a GGUF-admitted source is not a Whisper file
    let gguf = AdmittedSourceDescriptor {
        identity: hash("gguf-artifact", 5),
        length: fixture.admitted.length,
    };
    let context = ResidentMetadataContext {
        admitted_source: &gguf,
        ..fixture.context(None)
    };
    assert!(fixture.metadata.encode(&context).is_err());
}

/// **No other profile carries the speech block or version 3**, and Whisper carries no other version.
#[test]
fn version_three_and_the_speech_block_belong_to_whisper_alone() {
    let fixture = fixture(small());
    let other = resident_profiles()
        .expect("registry")
        .iter()
        .find(|profile| profile.name == "amd-llama-bidirectional")
        .expect("another profile");
    let gguf = AdmittedSourceDescriptor {
        identity: hash("gguf-artifact", 5),
        length: fixture.admitted.length,
    };
    let context = ResidentMetadataContext {
        profile: other,
        admitted_source: &gguf,
        ..fixture.context(None)
    };
    assert!(fixture.metadata.encode(&context).is_err());
    let mut version_one = fixture.metadata.clone();
    version_one.metadata_version = 1;
    version_one.speech = None;
    assert!(version_one.encode(&context).is_err());
    // the wire: a version-3 domain with a truncated vocabulary is refused before allocation
    let bytes = fixture.encode(&fixture.metadata).expect("bytes");
    for cut in [30, 120, bytes.len() - 1] {
        assert!(ResidentMetadata::decode_wire(&bytes[..cut]).is_err());
    }
}

/// **The weight form is fp16 alone for now**: the MLX affine form is refused by name, any other
/// value as unknown, and a width past the bound is refused before any size is computed.
#[test]
fn the_weight_form_and_the_widths_are_bounded() {
    let reason = |speech: SpeechMetadata| speech.admit().expect_err("refused").to_string();
    assert!(
        reason(SpeechMetadata {
            weight_form: WEIGHT_FORM_MLX_AFFINE_4_64,
            ..small()
        })
        .contains("mlx-affine-4/64 is reserved")
    );
    assert!(
        reason(SpeechMetadata {
            weight_form: 2,
            ..small()
        })
        .contains("unknown")
    );
    // a width whose MLP product would overflow a byte length is refused by the bound
    let wide = SpeechMetadata {
        text_state: 1_600_000_000,
        text_heads: 1,
        ..small()
    };
    assert!(reason(wide.clone()).contains("wider"));
    assert!(whisper_source_names(&wide).is_err());
    // and the size arithmetic itself never wraps
    assert!(whisper_destination(&[u64::MAX / 2, 2], 2).is_err());
    assert!(whisper_destination(&[1 << 62, 1], 0).is_err());
    // the form rides in the wire: a fixture's bytes carry a zero right after the vocabulary width
    let fixture = fixture(small());
    let decoded = fixture.round_trip(&fixture.metadata).expect("round trip");
    assert_eq!(
        decoded.speech.expect("speech").weight_form,
        WEIGHT_FORM_FP16
    );
}

/// **The speech block's bytes are the independent packer's** (`goldens/pack_profile_bodies.py`,
/// `whisper-speech-v3.bin`): base's geometry, weight form 0 and a three-entry vocabulary.
#[test]
fn the_speech_block_is_the_independent_golden() {
    let speech = SpeechMetadata {
        mel_bins: 80,
        audio_context: 1500,
        audio_state: 512,
        audio_heads: 8,
        audio_layers: 6,
        text_context: 448,
        text_state: 512,
        text_heads: 8,
        text_layers: 6,
        vocabulary: 51_865,
        weight_form: WEIGHT_FORM_FP16,
        vocabulary_entries: vec![b"!".to_vec(), b" the".to_vec(), Vec::new()],
    };
    let mut writer = Writer::with_capacity(64).expect("writer");
    speech.encode(&mut writer).expect("encoded");
    assert_eq!(
        writer.bytes,
        include_bytes!("../goldens/whisper-speech-v3.bin")
    );
    let mut length = 0;
    speech.encoded_len(&mut length).expect("length");
    assert_eq!(length, writer.bytes.len());
    let mut reader = Reader {
        bytes: &writer.bytes,
        pos: 0,
    };
    assert_eq!(
        SpeechMetadata::decode(&mut reader).expect("decoded"),
        speech
    );
}

/// **A seat's bytes are its cross region plus its self cache.** Base: 6 decoder layers, keys and values, half
/// precision, 1500 cross positions and 448 decoder positions of width 512.
#[test]
fn a_seats_bytes_are_the_cross_region_and_the_self_cache() {
    let base = SpeechMetadata {
        mel_bins: 80,
        audio_context: 1500,
        audio_state: 512,
        audio_heads: 8,
        audio_layers: 6,
        text_context: 448,
        text_state: 512,
        text_heads: 8,
        text_layers: 6,
        vocabulary: 51_865,
        weight_form: WEIGHT_FORM_FP16,
        vocabulary_entries: Vec::new(),
    };
    assert_eq!(
        base.seat_bytes(),
        (6 * 2 * 1500 * 512 * 2, 6 * 2 * 448 * 512 * 2)
    );
}
