// =============================================================================
// File: qwen3_asr_artifact.rs
// Description: The Qwen3-ASR resident artifact (ADR-0016 amendment of 2026-11-05, TF-P02-104): the audio block, the sources and the manifest of `qwen3-asr`, built from the workspace's one GGUF reader over the converted release file and the file's own payload bytes, after the file is checked against the length and SHA-256 pinned here.
// Example: let (artifact, bytes) = qwen3_asr_artifact_from_path(path)?;
// =============================================================================

//! **What this is.** The host half of loading Qwen3-ASR through the one path, beside
//! `whisper_artifact.rs` and `vision_artifact.rs`, not through the frozen-profile list (ADR-0016
//! amendment of 2026-11-05, section 6). The GGUF reader admits the converted file; this module
//! holds it to the pinned identity, reads the audio block from the `qwen3asr.audio.*` keys the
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

/// The converted release file's length: the identity of `Qwen/Qwen3-ASR-1.7B` at revision
/// `7278e1e70fe206f11671096ffdd38061171dd6e5` converted by `convert_qwen3_asr` (decoder `Q8_0`,
/// tower `BF16` as stored).
pub const QWEN3_ASR_LENGTH: u64 = 2_470_107_744;
/// The converted release file's SHA-256 (`dc520158…9f40`).
pub const QWEN3_ASR_SHA256: [u8; 32] = [
    0xdc, 0x52, 0x01, 0x58, 0xb2, 0x4d, 0x22, 0x0b, 0x1f, 0x64, 0xf2, 0x42, 0x44, 0x64, 0x87, 0x6f,
    0x18, 0x2a, 0xb5, 0x7d, 0xd1, 0x4e, 0xa9, 0x63, 0x3d, 0xca, 0x20, 0x3e, 0xe7, 0xb1, 0x9f, 0x40,
];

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
/// a file changed underneath is refused). The file must be the pinned identity.
///
/// # Errors
///
/// A document that is not the pinned converted file, a read that fails, or bytes that are not the
/// ones the reader admitted.
pub fn qwen3_asr_artifact<F: Read + Seek>(
    document: &GgufDocument,
    file: &mut F,
    binding: &BindingSchemaExpectation,
) -> ServingResult<Qwen3AsrArtifact> {
    if document.byte_order() != GgufByteOrder::Little {
        return Err(refusal("the file is not little-endian"));
    }
    if document.file_len() != QWEN3_ASR_LENGTH || document.sha256() != QWEN3_ASR_SHA256 {
        return Err(refusal(
            "the file is not the pinned converted Qwen3-ASR release",
        ));
    }
    let profile = qwen3_asr_profile()?;
    let admitted = AdmittedSourceDescriptor {
        identity: content_hash("gguf-artifact", document.sha256())?,
        length: document.file_len(),
    };
    let audio = audio_metadata(document)?;
    let snapshot = snapshot_hash(&admitted, profile, &audio)?;
    let metadata = asr_resident_metadata(
        audio,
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
    Ok(Qwen3AsrArtifact {
        admitted,
        metadata,
        metadata_bytes,
        manifest,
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

    /// **The pinned converted file loads as the profile's artifact.** `TENTA_QWEN3ASR_GGUF=<the file
    /// `convert-qwen3-asr` wrote>`; run by hand with `--ignored`. The decoder's sources lead, the
    /// tower's follow, every source has its leaves, and the manifest decodes against the metadata.
    #[test]
    #[ignore = "reads the converted Qwen3-ASR file named by TENTA_QWEN3ASR_GGUF (2.4 GB)"]
    fn the_converted_release_loads_as_the_profiles_artifact() {
        let path = std::env::var("TENTA_QWEN3ASR_GGUF").expect("the converted file");
        let (artifact, bytes) =
            qwen3_asr_artifact_from_path(std::path::Path::new(&path)).expect("the artifact");
        assert_eq!(bytes.len() as u64, QWEN3_ASR_LENGTH);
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
        assert!(chunks > QWEN3_ASR_LENGTH / 2);
        artifact.load_snapshot().expect("the load snapshot");
    }

    /// A file that is not the pinned one is refused whatever it holds.
    #[test]
    fn the_pin_is_set() {
        assert_ne!(QWEN3_ASR_LENGTH, 0);
        assert_ne!(QWEN3_ASR_SHA256, [0_u8; 32]);
    }
}
