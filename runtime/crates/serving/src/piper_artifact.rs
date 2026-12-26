// =============================================================================
// File: piper_artifact.rs
// Description: A Piper voice's resident artifact (ADR-0016 amendment of 2026-11-01): the ONNX file's f32 initializers as constants, the voice block, the manifest and the chunks of the model-load words that carry them.
// Example: let artifact = voice_artifact(&onnx, &config_json, "CC0-1.0", &binding)?;
// =============================================================================

use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, COMPONENT_CONSTANTS, COMPONENT_METADATA,
    ChunkDigest, ExecutionManifest, ResidentMetadata, ResidentMetadataContext, ResidentProfile,
    VOICE_SOURCE_DOMAIN, VoiceConv, VoiceMetadata, VoiceSourceSpan, chunk_hash, chunk_leaves,
    resident_profiles, voice_manifest, voice_resident_metadata, voice_stream_length,
};
use tenta_tts::config::PiperConfig;
use tenta_tts::weights::PiperWeights;

use crate::error::{ServingRefusal, ServingResult};

/// The profile every Piper voice is loaded under.
pub const PIPER_PROFILE: &str = "piper-vits";

/// The licence recorded for a voice that names none: it is shipped nowhere.
pub const UNSPECIFIED_LICENSE: &str = "LicenseRef-unspecified";

/// The window every component is written in.
pub const VOICE_UPLOAD_WINDOW_BYTES: usize = 16 * 1024 * 1024;

fn refusal(reason: impl Into<String>) -> ServingRefusal {
    ServingRefusal::ModelAdmissionRefused {
        subject: "Piper voice artifact",
        reason: reason.into(),
    }
}

fn content_hash(domain: &str, digest: [u8; 32]) -> ServingResult<ContentHash> {
    Ok(ContentHash::new(
        SchemaId::of_source(domain).map_err(|error| refusal(error.to_string()))?,
        digest,
    ))
}

/// **A voice's resident artifact**: the admitted source, the metadata and its encoded section, the
/// finalized manifest and the canonical stream of the tensors (the constants span's bytes).
#[derive(Clone, Debug, PartialEq)]
pub struct VoiceArtifact {
    pub admitted: AdmittedSourceDescriptor,
    pub metadata: ResidentMetadata,
    pub metadata_bytes: Vec<u8>,
    pub manifest: ExecutionManifest,
    pub stream: Vec<u8>,
}

/// The registered `piper-vits` profile.
///
/// # Errors
///
/// When the registry does not hold it.
pub fn piper_profile() -> ServingResult<&'static ResidentProfile> {
    resident_profiles()
        .map_err(|error| refusal(error.to_string()))?
        .iter()
        .find(|profile| profile.name == PIPER_PROFILE)
        .ok_or_else(|| refusal("the registry has no piper-vits profile"))
}

/// The binding schema every voice is loaded under (a voice binds nothing).
///
/// # Errors
///
/// When the schema cannot be sealed.
pub fn voice_binding() -> ServingResult<BindingSchemaExpectation> {
    let schema = tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new("decode-v1").map_err(|e| refusal(e.to_string()))?,
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .map_err(|e| refusal(e.to_string()))?;
    Ok(BindingSchemaExpectation {
        id: "decode-v1".to_owned(),
        version: 1,
        hash: schema.canonical_hash().clone(),
    })
}

/// The vocoder's total upsample factor: the product of the strides of the decoder's transposed
/// convolutions (`/dec/ups.N`).
fn hop_of(weights: &PiperWeights) -> ServingResult<u32> {
    let mut hop = 1_u32;
    let mut count = 0;
    for (scope, conv) in &weights.convs {
        if conv.transposed && scope.starts_with("/dec/ups.") {
            hop = u32::try_from(conv.stride)
                .ok()
                .and_then(|stride| hop.checked_mul(stride))
                .ok_or_else(|| refusal("the vocoder's upsample factor overflows"))?;
            count += 1;
        }
    }
    if count == 0 {
        return Err(refusal("the voice has no upsampling convolution"));
    }
    Ok(hop)
}

fn voice_block(
    weights: &PiperWeights,
    config: &PiperConfig,
    license: &str,
) -> ServingResult<VoiceMetadata> {
    let mut phonemes = Vec::with_capacity(config.phoneme_ids.len());
    for (symbol, ids) in &config.phoneme_ids {
        let mut chars = symbol.chars();
        let (Some(scalar), None) = (chars.next(), chars.next()) else {
            return Err(refusal(format!(
                "the phoneme {symbol:?} is not one Unicode scalar"
            )));
        };
        phonemes.push((u32::from(scalar), ids.clone()));
    }
    phonemes.sort();
    let convs = weights
        .conv_specs()
        .into_iter()
        .map(|spec| {
            let narrow = |value: usize| {
                u32::try_from(value).map_err(|_| refusal("a convolution parameter is too large"))
            };
            Ok(VoiceConv {
                scope: spec.scope,
                weight: spec.weight,
                bias: spec.bias.unwrap_or_default(),
                dilation: narrow(spec.dilation)?,
                pad: narrow(spec.pad)?,
                stride: narrow(spec.stride)?,
                groups: narrow(spec.groups)?,
                transposed: spec.transposed,
            })
        })
        .collect::<ServingResult<Vec<_>>>()?;
    let language = config
        .espeak_voice
        .split('-')
        .next()
        .unwrap_or_default()
        .to_owned();
    Ok(VoiceMetadata {
        sample_rate: config.sample_rate,
        hop: hop_of(weights)?,
        max_frames_per_id: tenta_tts::plan::MAX_FRAMES_PER_ID,
        symbol_count: u32::try_from(config.num_symbols)
            .map_err(|_| refusal("the alphabet is too large"))?,
        speaker_count: u32::try_from(config.num_speakers)
            .map_err(|_| refusal("the speaker count is too large"))?,
        noise_scale_bits: config.noise_scale.to_bits(),
        length_scale_bits: config.length_scale.to_bits(),
        noise_w_bits: config.noise_w.to_bits(),
        language,
        license: license.to_owned(),
        phonemes,
        convs,
    })
}

/// **The model snapshot of a voice**: the files' identity, the canonical stream's length, the
/// profile and the voice block (rates, scales, alphabet, language, licence and convolution
/// table), under `model-snapshot`/1.
fn snapshot_hash(
    admitted: &AdmittedSourceDescriptor,
    profile: &ResidentProfile,
    voice: &VoiceMetadata,
) -> ServingResult<ContentHash> {
    let mut hasher = Sha256::new();
    hasher.update(b"tentaforge/piper-model-snapshot/1\0");
    hasher.update(admitted.identity.digest());
    hasher.update(admitted.length.to_le_bytes());
    hasher.update(profile.name.as_bytes());
    hasher.update(profile.version.to_le_bytes());
    hasher.update(profile.body_hash.digest());
    for value in [
        voice.sample_rate,
        voice.hop,
        voice.max_frames_per_id,
        voice.symbol_count,
        voice.speaker_count,
        voice.noise_scale_bits,
        voice.length_scale_bits,
        voice.noise_w_bits,
    ] {
        hasher.update(value.to_le_bytes());
    }
    for text in [&voice.language, &voice.license] {
        hasher.update((text.len() as u64).to_le_bytes());
        hasher.update(text.as_bytes());
    }
    hasher.update((voice.phonemes.len() as u64).to_le_bytes());
    for (scalar, ids) in &voice.phonemes {
        hasher.update(scalar.to_le_bytes());
        hasher.update((ids.len() as u64).to_le_bytes());
        for id in ids {
            hasher.update(id.to_le_bytes());
        }
    }
    hasher.update((voice.convs.len() as u64).to_le_bytes());
    for conv in &voice.convs {
        for text in [&conv.scope, &conv.weight, &conv.bias] {
            hasher.update((text.len() as u64).to_le_bytes());
            hasher.update(text.as_bytes());
        }
        for value in [conv.dilation, conv.pad, conv.stride, conv.groups] {
            hasher.update(value.to_le_bytes());
        }
        hasher.update([u8::from(conv.transposed)]);
    }
    content_hash("model-snapshot", hasher.finalize().into())
}

/// **The resident artifact of a Piper voice**: `onnx` and its `config_json`, read once; every `F32`
/// initializer a source in name order, the voice block from the config and the graph, the manifest
/// whose leaves are the tensors' bytes. `license` is the SPDX identifier the voice ships under.
///
/// # Errors
///
/// A file or config that is not a voice this profile admits, or any refusal of the codec.
pub fn voice_artifact(
    onnx: &[u8],
    config_json: &str,
    license: &str,
    binding: &BindingSchemaExpectation,
) -> ServingResult<VoiceArtifact> {
    let profile = piper_profile()?;
    let weights = PiperWeights::from_onnx(onnx).map_err(|error| refusal(error.to_string()))?;
    let config = PiperConfig::parse(config_json).map_err(|error| refusal(error.to_string()))?;
    let voice = voice_block(&weights, &config, license)?;
    let mut stream: Vec<u8> = Vec::new();
    let mut spans = Vec::with_capacity(weights.tensors.len());
    for (name, values) in &weights.tensors {
        let dims = weights
            .dims
            .get(name)
            .ok_or_else(|| refusal(format!("{name} has no dimensions")))?;
        let start = stream.len();
        stream.extend(values.iter().flat_map(|value| value.to_le_bytes()));
        let payload = stream.get(start..).unwrap_or_default();
        spans.push(VoiceSourceSpan {
            name: name.clone(),
            // A scalar initializer is a one-element vector: the codec states a rank of one to eight.
            dimensions: if dims.is_empty() {
                vec![1]
            } else {
                dims.iter().map(|dim| *dim as u64).collect()
            },
            content_hash: content_hash(
                "tentaforge-model-source",
                crate::producer::source_digest(payload)?,
            )?,
        });
    }
    let length = voice_stream_length(&spans).map_err(|error| refusal(error.to_string()))?;
    if length != stream.len() as u64 {
        return Err(refusal("the canonical stream is not its tensors' size"));
    }
    let mut identity = Sha256::new();
    identity.update(onnx);
    identity.update(config_json.as_bytes());
    let admitted = AdmittedSourceDescriptor {
        identity: content_hash(VOICE_SOURCE_DOMAIN, identity.finalize().into())?,
        length,
    };
    let snapshot = snapshot_hash(&admitted, profile, &voice)?;
    let metadata = voice_resident_metadata(voice, snapshot.clone(), &admitted.identity, &spans)
        .map_err(|error| refusal(error.to_string()))?;
    let context = ResidentMetadataContext {
        profile,
        manifest: None,
        admitted_source: &admitted,
        expected_model_snapshot: &snapshot,
        expected_binding_schema: binding,
    };
    let metadata_bytes = metadata
        .encode(&context)
        .map_err(|error| refusal(error.to_string()))?;
    let leaves: Vec<Vec<ChunkDigest>> = metadata
        .sources
        .iter()
        .map(|source| {
            let at = usize::try_from(source.source_byte_offset)
                .map_err(|_| refusal("a source offset does not fit"))?;
            let to = usize::try_from(source.source_byte_length)
                .ok()
                .and_then(|length| at.checked_add(length))
                .ok_or_else(|| refusal("a source length does not fit"))?;
            stream
                .get(at..to)
                .map(chunk_leaves)
                .ok_or_else(|| refusal(format!("source {} lies outside the stream", source.name)))
        })
        .collect::<ServingResult<_>>()?;
    let manifest = voice_manifest(&metadata, &metadata_bytes, profile, binding, leaves)
        .map_err(|error| refusal(error.to_string()))?;
    // the manifest's own decode admits it as a backend's will
    let encoded = manifest
        .encode()
        .map_err(|error| refusal(error.to_string()))?;
    let decoded =
        ExecutionManifest::decode(&encoded).map_err(|error| refusal(error.to_string()))?;
    ResidentMetadata::decode(
        &metadata_bytes,
        &ResidentMetadataContext {
            manifest: Some(&decoded),
            ..context
        },
    )
    .map_err(|error| refusal(error.to_string()))?;
    Ok(VoiceArtifact {
        admitted,
        metadata,
        metadata_bytes,
        manifest,
        stream,
    })
}

impl VoiceArtifact {
    /// **The voice block** the metadata carries.
    ///
    /// # Errors
    ///
    /// A refusal when the metadata has none (it always has, built here).
    pub fn voice(&self) -> ServingResult<&VoiceMetadata> {
        self.metadata
            .voice
            .as_ref()
            .ok_or_else(|| refusal("the metadata has no voice block"))
    }

    /// **Every chunk of the model-load words, in the order they are written**: the metadata, then
    /// the constants span (the canonical stream of the tensors), each with the hash the receiver
    /// checks it against. A voice has no weights span. Backend-neutral: the caller owns the load
    /// handle and writes what it is handed.
    ///
    /// # Errors
    ///
    /// A refusal when a hash cannot be formed or `write` refuses.
    pub fn for_each_chunk(
        &self,
        mut write: impl FnMut(u32, u64, &[u8], ContentHash) -> ServingResult<()>,
    ) -> ServingResult<()> {
        let window = VOICE_UPLOAD_WINDOW_BYTES;
        let hash_of = |bytes: &[u8]| chunk_hash(bytes).map_err(|error| refusal(error.to_string()));
        for (component, bytes) in [
            (COMPONENT_METADATA, &self.metadata_bytes),
            (COMPONENT_CONSTANTS, &self.stream),
        ] {
            for (index, piece) in bytes.chunks(window).enumerate() {
                write(component, (index * window) as u64, piece, hash_of(piece)?)?;
            }
        }
        Ok(())
    }

    /// **The snapshot a load begins with**: the admitted source, the registered profile, the zero
    /// shape the metadata carries, and the artifact's own snapshot hash.
    ///
    /// # Errors
    ///
    /// A refusal when a hash or the profile reference cannot be represented.
    pub fn load_snapshot(&self) -> ServingResult<tenta_device::plugin::repr::ModelSnapshotRepr> {
        use tenta_device::plugin::repr::{
            ContentHashRepr, ModelShapeRepr, ModelSnapshotRepr, ProfileRefRepr,
        };
        let repr = |hash: &ContentHash| {
            ContentHashRepr::of(hash).map_err(|error| refusal(error.to_string()))
        };
        let pin = |domain: &str| {
            content_hash(domain, *self.admitted.identity.digest()).and_then(|hash| repr(&hash))
        };
        let profile = piper_profile()?;
        let shape = &self.metadata.shape;
        let shape_repr = ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: shape.layers as u64,
            hidden: shape.hidden as u64,
            feed_forward: shape.feed_forward as u64,
            query_heads: shape.query_heads as u64,
            kv_heads: shape.kv_heads as u64,
            head_dim: shape.head_dim as u64,
            kv_elements: shape.kv_elements as u64,
            rotary_dim: shape.rotary_dim as u64,
            rope_base_bits: shape.rope_base.to_bits(),
            epsilon_bits: shape.epsilon.to_bits(),
            context: shape.context as u64,
            vocabulary: shape.vocabulary as u64,
            recurrence_present: 0,
            recurrence_reserved: 0,
            gdp: [0; 4],
            recurrence_state: 0,
            recurrence_key_heads: 0,
            recurrence_value_heads: 0,
            recurrence_conv_kernel: 0,
            recurrence_full_attention_interval: 0,
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
            kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
            suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        };
        Ok(ModelSnapshotRepr {
            struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
            source_artifact_hash: repr(&self.admitted.identity)?,
            source_artifact_length: self.admitted.length,
            profile: ProfileRefRepr::new(
                profile.name,
                profile.version,
                repr(&profile.body_hash)?,
                repr(&profile.schema_ref)?,
            )
            .map_err(|error| refusal(error.to_string()))?,
            shape_hash: pin("model-shape")?,
            shape: shape_repr,
            pinned_model_hash: pin("model-pin")?,
            pinned_processors_hash: pin("processors-pin")?,
            pinned_configuration_hash: pin("configuration-pin")?,
            snapshot_hash: repr(&self.metadata.model_snapshot_hash)?,
        })
    }
}

/// **The resident artifact of the voice at `path`** (`<voice>.onnx` with `<voice>.onnx.json` beside
/// it, and `<voice>.onnx.license` naming its SPDX licence when there is one), under the `decode-v1`
/// binding.
///
/// # Errors
///
/// A missing file, or any refusal of [`voice_artifact`].
pub fn voice_artifact_from_path(path: &std::path::Path) -> ServingResult<VoiceArtifact> {
    let beside = |suffix: &str| {
        let mut name = path.as_os_str().to_owned();
        name.push(suffix);
        std::path::PathBuf::from(name)
    };
    let onnx = std::fs::read(path).map_err(|e| refusal(format!("{}: {e}", path.display())))?;
    let config_path = beside(".json");
    let config = std::fs::read_to_string(&config_path)
        .map_err(|e| refusal(format!("{}: {e}", config_path.display())))?;
    let license = std::fs::read_to_string(beside(".license")).map_or_else(
        |_| UNSPECIFIED_LICENSE.to_owned(),
        |text| text.trim().to_owned(),
    );
    voice_artifact(&onnx, &config, &license, &voice_binding()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn voice_files() -> Option<std::path::PathBuf> {
        let path = std::path::PathBuf::from(std::env::var_os("HOME")?)
            .join("models/tts/en_US-ljspeech-medium.onnx");
        path.exists().then_some(path)
    }

    /// **A real voice becomes an artifact a backend can seal**: sources in name order, one
    /// licence, the alphabet of its config, a hop of 256 and chunks that cover the stream.
    ///
    /// **Mutation caught.** A source out of order, a hop read from the wrong convolution or a
    /// stream that is not the constants span.
    #[test]
    fn a_real_voice_is_an_artifact_whose_chunks_are_its_stream() {
        let Some(path) = voice_files() else {
            return;
        };
        let artifact = voice_artifact_from_path(&path).expect("the artifact");
        let voice = artifact.voice().expect("voice block");
        assert_eq!((voice.sample_rate, voice.hop), (22_050, 256));
        assert_eq!(voice.license, UNSPECIFIED_LICENSE);
        assert!(voice.convs.iter().any(|conv| conv.scope == "/dec/conv_pre"));
        let names: Vec<&str> = artifact
            .metadata
            .sources
            .iter()
            .map(|s| s.name.as_str())
            .collect();
        assert!(names.windows(2).all(|pair| pair[0] < pair[1]));
        let mut seen = (0_usize, 0_usize);
        artifact
            .for_each_chunk(|component, _, piece, _| {
                if component == COMPONENT_METADATA {
                    seen.0 += piece.len();
                } else {
                    seen.1 += piece.len();
                }
                Ok(())
            })
            .expect("chunks");
        assert_eq!(seen, (artifact.metadata_bytes.len(), artifact.stream.len()));
        assert_eq!(artifact.stream.len() as u64, artifact.admitted.length);
        artifact.load_snapshot().expect("snapshot");
    }
}
