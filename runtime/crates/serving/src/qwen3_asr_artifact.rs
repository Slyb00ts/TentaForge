// =============================================================================
// File: qwen3_asr_artifact.rs
// Description: The Qwen3-ASR resident artifact (ADR-0016 amendment of 2026-11-05, TF-P02-104): the audio block, the sources and the manifest of `qwen3-asr`, built from the workspace's one GGUF reader over the converted release file and the file's own payload bytes, after the file is recognised by its own keys and tensors (ADR-0070).
// Example: let (artifact, bytes) = qwen3_asr_artifact_from_path(path)?;
// =============================================================================

//! **What this is.** The host half of loading Qwen3-ASR through the one path, beside
//! `whisper_artifact.rs` and `vision_artifact.rs`, not through the frozen-profile list (ADR-0016
//! amendment of 2026-11-05, section 6). The GGUF reader admits the converted file; this module
//! recognises it by its own keys (a `qwen3` decoder of a shape the kernels compute), reads the audio block from the `qwen3asr.audio.*` keys the
//! converter wrote, names every tensor as the profile names it, lets `tenta-execution-artifact`
//! lay the decoder out as the dense `qwen3` table lays out a converted file and place the tower
//! after it, and finalizes the manifest over the leaves of the resident bytes (the decoder's
//! matrices interleaved by the shared resident writer, the tower's the file's own). Nothing about
//! the shape is described a second time here: the codec owns it.

use std::io::{Read, Seek};

use sha2::{Digest, Sha256};
use tenta_core_types::ContentHash;
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, AsrMetadata, AsrSourceSpan, BindingSchemaExpectation,
    ExecutionManifest, ResidentMetadata, ResidentMetadataContext, ResidentProfile, asr_manifest,
    asr_resident_metadata, resident_profiles,
};
use tenta_model_formats::{GgufByteOrder, GgufDocument, MetadataValue, QuantizationType};

use crate::error::{ServingRefusal, ServingResult};
use crate::vision_artifact::{content_hash, count};
use crate::whisper_artifact::{resident_chunks, resident_leaves, resident_load_snapshot};

/// The profile every converted Qwen3-ASR file is loaded under.
pub const QWEN3_ASR_PROFILE: &str = "qwen3-asr";

/// The subject a Qwen3-ASR artifact's refusals name.
const SUBJECT: &str = "qwen3-asr artifact";

/// **The file is a Qwen3-ASR file by its own keys** (ADR-0070, 6c): `general.architecture` names the dense `qwen3`
/// decoder, its `qwen3.*` keys give a shape, and that shape is the decoder this profile computes (layers, widths,
/// heads, vocabulary, rotary base and epsilon). The audio block and every tensor's name, dimensions and encoding are
/// held to the `qwen3asr.audio.*` keys and that shape after it. No length or digest is compared: a fine-tune of the
/// same base is admitted, its content hash its own.
fn recognise_decoder(document: &GgufDocument) -> ServingResult<tenta_core_types::ModelShape> {
    let architecture = document
        .metadata("general.architecture")
        .and_then(|value| match value {
            MetadataValue::String(name) => Some(name.as_str()),
            _ => None,
        })
        .ok_or_else(|| refusal("the file names no general.architecture"))?;
    if architecture != "qwen3" {
        return Err(refusal(format!(
            "general.architecture is `{architecture}`, a Qwen3-ASR decoder is `qwen3`"
        )));
    }
    let shape =
        tenta_model_formats::read_shape(document, tenta_core_types::ModelFamily::Qwen3Dense)
            .map_err(|error| refusal(format!("the decoder's qwen3 keys: {error}")))?;
    tenta_execution_artifact::admit_asr_decoder(&shape)
        .map_err(|error| refusal(error.to_string()))?;
    Ok(shape)
}

/// The element of the GGUF keys the audio block is read from.
const KEY: &str = "qwen3asr.audio";

fn refusal(reason: impl Into<String>) -> ServingRefusal {
    ServingRefusal::ModelAdmissionRefused {
        subject: SUBJECT,
        reason: reason.into(),
    }
}

/// **A Qwen3-ASR file's resident artifact**: the admitted source, the metadata and its encoded
/// section, and the finalized manifest.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen3AsrArtifact {
    pub admitted: AdmittedSourceDescriptor,
    pub metadata: ResidentMetadata,
    pub metadata_bytes: Vec<u8>,
    pub manifest: ExecutionManifest,
    /// The tokens the file's picks never answer (ABI 85), its own `tokenizer.ggml.suppress_tokens`.
    pub suppressed: Vec<u32>,
}

/// The registered `qwen3-asr` profile.
///
/// # Errors
///
/// When the registry does not hold it.
pub fn qwen3_asr_profile() -> ServingResult<&'static ResidentProfile> {
    resident_profiles()
        .map_err(|error| refusal(error.to_string()))?
        .iter()
        .find(|profile| profile.name == QWEN3_ASR_PROFILE)
        .ok_or_else(|| refusal("the qwen3-asr profile is not registered"))
}

/// **The audio block a converted file declares**, from its `qwen3asr.audio.*` keys. The block is
/// held to a geometry by the codec's own admission.
///
/// # Errors
///
/// A key that is missing or of another type, or a geometry the profile does not admit.
pub fn audio_metadata(document: &GgufDocument) -> ServingResult<AsrMetadata> {
    let key = |suffix: &str| format!("{KEY}.{suffix}");
    let epsilon = document
        .metadata(&key("layer_norm_epsilon"))
        .and_then(MetadataValue::as_f64)
        .ok_or_else(|| refusal(format!("{} is not a float", key("layer_norm_epsilon"))))?
        as f32;
    let audio = AsrMetadata {
        mel_bins: count(document, &key("num_mel_bins"))?,
        tower_layers: count(document, &key("block_count"))?,
        tower_state: count(document, &key("embedding_length"))?,
        tower_heads: count(document, &key("attention.head_count"))?,
        tower_feed_forward: count(document, &key("feed_forward_length"))?,
        conv_channels: count(document, &key("conv_channels"))?,
        chunk_frames: count(document, &key("chunk_frames"))?,
        window_chunks: count(document, &key("window_chunks"))?,
        projection: count(document, &key("projection_dim"))?,
        audio_start_token: count(document, &key("start_token_id"))?,
        audio_end_token: count(document, &key("end_token_id"))?,
        audio_pad_token: count(document, &key("pad_token_id"))?,
        max_window_frames: count(document, &key("max_window_frames"))?,
        epsilon_bits: epsilon.to_bits(),
    };
    audio.admit().map_err(|error| refusal(error.to_string()))?;
    Ok(audio)
}

/// **Every tensor the file holds**, as the profile names them: its own name, its span, its
/// dimensions (GGUF order), its encoding and the reader's SHA-256 of its payload. A tensor in a
/// type the profile does not read (anything but `F32`, `BF16` and `Q8_0`) is refused by name.
///
/// # Errors
///
/// A tensor of another type, or a span past the file.
pub fn source_spans(document: &GgufDocument) -> ServingResult<Vec<AsrSourceSpan>> {
    let mut spans = Vec::with_capacity(document.tensors().len());
    for (index, tensor) in document.tensors().iter().enumerate() {
        let encoding = match tensor.quantization {
            QuantizationType::F32 => 0,
            QuantizationType::Bf16 => 1,
            QuantizationType::Q8_0 => 9,
            other => {
                return Err(refusal(format!(
                    "{} is stored as {other:?}; qwen3-asr keeps F32 tensors, BF16 tower matrices and Q8_0 decoder matrices",
                    tensor.name
                )));
            }
        };
        let digest = document
            .tensor_sha256(index)
            .ok_or_else(|| refusal(format!("the reader has no digest of {}", tensor.name)))?;
        spans.push(AsrSourceSpan {
            name: tensor.name.clone(),
            offset: document
                .data_offset()
                .checked_add(tensor.relative_offset)
                .ok_or_else(|| refusal(format!("{} lies past the file", tensor.name)))?,
            length: tensor.byte_len,
            dimensions: tensor.dimensions.clone(),
            encoding,
            content_hash: content_hash("tentaforge-model-source", digest)?,
        });
    }
    Ok(spans)
}

/// **The model snapshot of a Qwen3-ASR file**: the whole file's identity and length, the profile
/// and every word of the audio block, under `model-snapshot`/1.
fn snapshot_hash(
    admitted: &AdmittedSourceDescriptor,
    profile: &ResidentProfile,
    audio: &AsrMetadata,
) -> ServingResult<ContentHash> {
    let mut hasher = Sha256::new();
    hasher.update(b"tentaforge/qwen3-asr-model-snapshot/1\0");
    hasher.update(admitted.identity.digest());
    hasher.update(admitted.length.to_le_bytes());
    hasher.update(profile.name.as_bytes());
    hasher.update(profile.version.to_le_bytes());
    hasher.update(profile.body_hash.digest());
    for word in [
        audio.mel_bins,
        audio.tower_layers,
        audio.tower_state,
        audio.tower_heads,
        audio.tower_feed_forward,
        audio.conv_channels,
        audio.chunk_frames,
        audio.window_chunks,
        audio.projection,
        audio.audio_start_token,
        audio.audio_end_token,
        audio.audio_pad_token,
        audio.max_window_frames,
        audio.epsilon_bits,
    ] {
        hasher.update(word.to_le_bytes());
    }
    content_hash("model-snapshot", hasher.finalize().into())
}

/// **The resident artifact of a read document**, its leaves read from `file` (the file the reader
/// admitted, read again at every source's span and checked against the reader's SHA-256 of it, so
/// a file changed underneath is refused). The file is recognised by its own keys and tensors, never by a pin.
///
/// # Errors
///
/// A document whose keys are not a Qwen3-ASR decoder and tower the kernels compute, a read that fails, or bytes that are not the
/// ones the reader admitted.
pub fn qwen3_asr_artifact<F: Read + Seek>(
    document: &GgufDocument,
    file: &mut F,
    binding: &BindingSchemaExpectation,
) -> ServingResult<Qwen3AsrArtifact> {
    if document.byte_order() != GgufByteOrder::Little {
        return Err(refusal("the file is not little-endian"));
    }
    let decoder = recognise_decoder(document)?;
    let profile = qwen3_asr_profile()?;
    let admitted = AdmittedSourceDescriptor {
        identity: content_hash("gguf-artifact", document.sha256())?,
        length: document.file_len(),
    };
    let audio = audio_metadata(document)?;
    let snapshot = snapshot_hash(&admitted, profile, &audio)?;
    let metadata = asr_resident_metadata(
        audio,
        decoder,
        snapshot.clone(),
        &admitted.identity,
        &source_spans(document)?,
    )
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
    let leaves = resident_leaves(SUBJECT, &metadata, file)?;
    let manifest = asr_manifest(&metadata, &metadata_bytes, profile, binding, leaves)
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
    let suppressed =
        crate::whisper_artifact::document_suppressed(document, metadata.shape.vocabulary)?;
    Ok(Qwen3AsrArtifact {
        admitted,
        metadata,
        metadata_bytes,
        manifest,
        suppressed,
    })
}

impl Qwen3AsrArtifact {
    /// **Every chunk of the model-load words, in the order they are written**: the metadata, the
    /// constants span, then each plane in windows that start at a leaf, each with the hash the
    /// receiver checks it against. `file` is the file the artifact was made from.
    ///
    /// # Errors
    ///
    /// A refusal when a source does not lie inside `file`, a weights source has no manifest
    /// tensor, or `write` refuses.
    pub fn for_each_chunk(
        &self,
        file: &[u8],
        write: impl FnMut(u32, u64, &[u8], ContentHash) -> ServingResult<()>,
    ) -> ServingResult<()> {
        resident_chunks(
            SUBJECT,
            &self.metadata,
            &self.metadata_bytes,
            &self.manifest,
            file,
            write,
        )
    }

    /// **The snapshot a load begins with**: the admitted source, the registered profile, the shape
    /// the metadata carries, and the artifact's own snapshot hash.
    ///
    /// # Errors
    ///
    /// A refusal when a hash or the profile reference cannot be represented.
    pub fn load_snapshot(&self) -> ServingResult<tenta_device::plugin::repr::ModelSnapshotRepr> {
        resident_load_snapshot(
            SUBJECT,
            &self.admitted,
            &self.metadata,
            qwen3_asr_profile()?,
            &self.suppressed,
        )
    }

    /// **What an executor over this artifact is pinned to**: its snapshot digest under three
    /// domains and the window its shape declares.
    ///
    /// # Errors
    ///
    /// A refusal when a domain is not representable.
    pub fn pinned_versions(&self) -> ServingResult<tenta_request_runtime::intake::PinnedVersions> {
        let digest = *self.metadata.model_snapshot_hash.digest();
        Ok(tenta_request_runtime::intake::PinnedVersions::pin(
            content_hash("model-pin", digest)?,
            content_hash("processors-pin", digest)?,
            content_hash("configuration-pin", digest)?,
            self.metadata.shape.context,
        ))
    }

    /// The audio block the artifact carries.
    ///
    /// # Errors
    ///
    /// Never for an artifact [`qwen3_asr_artifact`] built.
    pub fn audio(&self) -> ServingResult<&AsrMetadata> {
        self.metadata
            .audio
            .as_ref()
            .ok_or_else(|| refusal("the artifact carries no audio block"))
    }
}

/// **The resident artifact of the converted GGUF at `path`, and the bytes its sources lie in**:
/// the GGUF reader's admission, then [`qwen3_asr_artifact`] under the `decode-v1` binding.
///
/// # Errors
///
/// A file the reader does not admit, or any refusal of [`qwen3_asr_artifact`].
pub fn qwen3_asr_artifact_from_path(
    path: &std::path::Path,
) -> ServingResult<(Qwen3AsrArtifact, Vec<u8>)> {
    let mut read = tenta_model_formats::GgufReadConstruction::<std::io::Empty>::holding(
        tenta_model_formats::GgufReadInput::Path {
            path: path.to_path_buf(),
        },
        tenta_model_formats::GgufLimits::default(),
    );
    GgufDocument::read(&mut read, None).map_err(|_| {
        refusal(format!(
            "{} is not a GGUF the reader admits",
            path.display()
        ))
    })?;
    let tenta_model_formats::GgufReadOutcome::Ready(ready) = read.into_ready() else {
        return Err(refusal("the GGUF reader did not complete"));
    };
    let schema = tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new("decode-v1").map_err(|e| refusal(e.to_string()))?,
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .map_err(|e| refusal(e.to_string()))?;
    let binding = BindingSchemaExpectation {
        id: "decode-v1".to_owned(),
        version: 1,
        hash: schema.canonical_hash().clone(),
    };
    let mut file = std::fs::File::open(path).map_err(|e| refusal(e.to_string()))?;
    let artifact = qwen3_asr_artifact(ready.document(), &mut file, &binding)?;
    let bytes = std::fs::read(path).map_err(|e| refusal(e.to_string()))?;
    Ok((artifact, bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The converted file loads as the profile's artifact, recognised by its own keys** (ADR-0070, 6c): the file
    /// `convert-qwen3-asr` wrote, under the test-models directory, skipped by name where the machine lacks it. The
    /// decoder's sources lead, the tower's follow, every source has its leaves, the manifest decodes against the
    /// metadata, and the bytes are the converter's golden.
    #[test]
    #[ignore = "reads the converted Qwen3-ASR file under the test-models directory (2.4 GB)"]
    fn the_converted_release_loads_as_the_profiles_artifact() {
        let path = tenta_test_models::path("qwen3-asr-tenta/Qwen3-ASR-1.7B-Q8_0-BF16.gguf");
        if !std::path::Path::new(path).exists() {
            eprintln!("skipped: {path} is absent");
            return;
        }
        let (artifact, bytes) =
            qwen3_asr_artifact_from_path(std::path::Path::new(path)).expect("the artifact");
        assert_eq!(bytes.len() as u64, crate::convert_asr::QWEN3_ASR_LENGTH);
        let digest: [u8; 32] = Sha256::digest(&bytes).into();
        assert_eq!(
            digest,
            crate::convert_asr::QWEN3_ASR_SHA256,
            "the converter's golden"
        );
        assert_eq!(artifact.metadata.sources.len(), 708);
        assert_eq!(artifact.manifest.tensors.len(), 708);
        let audio = artifact.audio().expect("the audio block");
        assert_eq!((audio.max_rows(), audio.tower_layers), (390, 24));
        let mut chunks = 0_u64;
        artifact
            .for_each_chunk(&bytes, |_, _, piece, _| {
                chunks += piece.len() as u64;
                Ok(())
            })
            .expect("every chunk");
        assert!(chunks > crate::convert_asr::QWEN3_ASR_LENGTH / 2);
        artifact.load_snapshot().expect("the load snapshot");
    }

    /// The document of a GGUF holding `metadata` and no tensor, read from memory.
    fn document_of(metadata: &[(String, tenta_model_formats::WrittenValue)]) -> GgufDocument {
        let mut bytes = Vec::new();
        tenta_model_formats::write_gguf(&mut bytes, metadata, &[], |_, _| Ok(())).expect("written");
        let file_len = bytes.len() as u64;
        let mut read = tenta_model_formats::GgufReadConstruction::holding(
            tenta_model_formats::GgufReadInput::Reader {
                reader: std::io::Cursor::new(bytes),
                file_len,
            },
            tenta_model_formats::GgufLimits::default(),
        );
        GgufDocument::read(&mut read, None).expect("read");
        let tenta_model_formats::GgufReadOutcome::Ready(ready) = read.into_ready() else {
            panic!("the reader did not complete");
        };
        ready.document().clone()
    }

    /// **A file is a Qwen3-ASR decoder by its own keys or is refused by name** (ADR-0070, 6c): another architecture
    /// is named, and a `qwen3` file whose keys do not give a shape names the key it lacks. No length or digest is read.
    #[test]
    fn a_decoder_is_recognised_by_its_own_keys_or_refused_by_name() {
        use tenta_model_formats::WrittenValue;
        let architecture = |name: &str| {
            (
                "general.architecture".to_owned(),
                WrittenValue::String(name.to_owned()),
            )
        };
        let reason = recognise_decoder(&document_of(&[architecture("llama")]))
            .expect_err("another architecture")
            .to_string();
        assert!(reason.contains("`llama`"), "{reason}");
        let reason = recognise_decoder(&document_of(&[]))
            .expect_err("no architecture")
            .to_string();
        assert!(reason.contains("general.architecture"), "{reason}");
        let reason = recognise_decoder(&document_of(&[architecture("qwen3")]))
            .expect_err("no shape keys")
            .to_string();
        assert!(reason.contains("qwen3."), "{reason}");
    }
}
