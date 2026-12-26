// =============================================================================
// File: whisper_artifact.rs
// Description: The Whisper GGML file's resident artifact (ADR-0016 amendment of 2026-10-27): the speech block, the sources and the manifest of `whisper-encoder-decoder`, built from TF-P02-090's completed original reader and the file's own payload bytes.
// Example: let artifact = whisper_artifact(ready.source(), &mut file, &binding)?;
// =============================================================================

//! **What this is.** The host half of loading a Whisper model through the one path: TF-P02-090's
//! reader has admitted the whole file (framing, the hyperparameters, every tensor's span and SHA-256,
//! the mel table, the byte vocabulary); this module names every source as the profile names it, lets
//! `tenta-execution-artifact` place them, and finalizes the manifest over the leaves of the file's
//! own payload bytes. The resident image is the file's payloads copied unchanged (the profile
//! converts nothing), so a backend's upload is a copy of each source's bytes to its destination.

use std::io::{Read, Seek, SeekFrom};

use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, COMPONENT_CONSTANTS, COMPONENT_METADATA,
    COMPONENT_WEIGHTS, ChunkDigest, ExecutionManifest, MEL_FILTERS_SOURCE, ResidentMetadata,
    ResidentMetadataContext, ResidentMetadataSource, ResidentProfile, SpeechMetadata,
    WHISPER_SOURCE_DOMAIN, WhisperSourceSpan, chunk_hash, chunk_leaves, resident_profiles,
    whisper_manifest, whisper_resident_metadata, write_tree_hash,
};
use tenta_model_formats::{WhisperGgmlSource, WhisperStorageType};

use crate::error::{ServingRefusal, ServingResult};

/// The profile every Whisper GGML file is loaded under.
pub const WHISPER_PROFILE: &str = "whisper-encoder-decoder";

fn refusal(reason: impl Into<String>) -> ServingRefusal {
    refusal_of(SUBJECT, reason)
}

/// The subject a Whisper artifact's refusals name.
const SUBJECT: &str = "Whisper model artifact";

fn refusal_of(subject: &'static str, reason: impl Into<String>) -> ServingRefusal {
    ServingRefusal::ModelAdmissionRefused {
        subject,
        reason: reason.into(),
    }
}

fn content_hash(domain: &str, digest: [u8; 32]) -> ServingResult<ContentHash> {
    Ok(ContentHash::new(
        SchemaId::of_source(domain).map_err(|error| refusal(error.to_string()))?,
        digest,
    ))
}

/// **A Whisper file's resident artifact**: the admitted source, the metadata and its encoded
/// section, and the finalized manifest.
#[derive(Clone, Debug, PartialEq)]
pub struct WhisperArtifact {
    pub admitted: AdmittedSourceDescriptor,
    pub metadata: ResidentMetadata,
    pub metadata_bytes: Vec<u8>,
    pub manifest: ExecutionManifest,
}

/// The registered `whisper-encoder-decoder` profile.
///
/// # Errors
///
/// When the registry does not hold it.
pub fn whisper_profile() -> ServingResult<&'static ResidentProfile> {
    resident_profiles()
        .map_err(|error| refusal(error.to_string()))?
        .iter()
        .find(|profile| profile.name == WHISPER_PROFILE)
        .ok_or_else(|| refusal("the Whisper profile is not registered"))
}

/// **The speech block a completed source declares**: its hyperparameters and its byte vocabulary.
///
/// # Errors
///
/// A source the reader did not complete, or a hyperparameter that is not positive.
pub fn speech_metadata(source: &WhisperGgmlSource) -> ServingResult<SpeechMetadata> {
    let h = source
        .hyperparameters()
        .ok_or_else(|| refusal("the reader has no hyperparameters"))?;
    let positive =
        |value: i32| u32::try_from(value).map_err(|_| refusal("a negative hyperparameter"));
    let vocabulary = source
        .vocabulary()
        .ok_or_else(|| refusal("the reader has no vocabulary"))?;
    let speech = SpeechMetadata {
        mel_bins: positive(h.mel_bands)?,
        audio_context: positive(h.audio_context)?,
        audio_state: positive(h.audio_state)?,
        audio_heads: positive(h.audio_heads)?,
        audio_layers: positive(h.audio_layers)?,
        text_context: positive(h.text_context)?,
        text_state: positive(h.text_state)?,
        text_heads: positive(h.text_heads)?,
        text_layers: positive(h.text_layers)?,
        vocabulary: positive(h.vocabulary)?,
        // A GGML file's planes are half precision as stored (ADR-0016 amendment of 2026-10-27).
        weight_form: tenta_execution_artifact::WEIGHT_FORM_FP16,
        vocabulary_entries: vocabulary.entries.clone(),
    };
    speech.admit().map_err(|error| refusal(error.to_string()))?;
    Ok(speech)
}

/// **Every source the file holds**, as the profile names them: each tensor under its own name and
/// the mel table as [`MEL_FILTERS_SOURCE`].
///
/// # Errors
///
/// A source the reader did not complete.
pub fn source_spans(source: &WhisperGgmlSource) -> ServingResult<Vec<WhisperSourceSpan>> {
    let model_source = |digest| content_hash("tentaforge-model-source", digest);
    let mut spans = Vec::with_capacity(source.tensors().len() + 1);
    for tensor in source.tensors() {
        let dimensions = tensor
            .dimensions()
            .iter()
            .map(|dimension| u64::try_from(*dimension).map_err(|_| refusal("a negative dimension")))
            .collect::<ServingResult<Vec<u64>>>()?;
        spans.push(WhisperSourceSpan {
            name: tensor.name.clone(),
            offset: tensor.payload.offset,
            length: tensor.payload.bytes,
            dimensions,
            encoding: match tensor.storage {
                WhisperStorageType::F32 => 0,
                WhisperStorageType::F16 => 2,
            },
            content_hash: model_source(tensor.payload_digest)?,
        });
    }
    let mel = source
        .mel()
        .ok_or_else(|| refusal("the reader has no mel table"))?;
    let (rows, columns) = (
        u64::try_from(mel.rows).map_err(|_| refusal("the mel rows"))?,
        u64::try_from(mel.columns).map_err(|_| refusal("the mel columns"))?,
    );
    spans.push(WhisperSourceSpan {
        name: MEL_FILTERS_SOURCE.to_owned(),
        offset: mel.payload.offset,
        length: mel.payload.bytes,
        dimensions: vec![columns, rows],
        encoding: 0,
        content_hash: model_source(mel.payload_digest)?,
    });
    Ok(spans)
}

/// **The model snapshot of a Whisper file**: the whole file's identity and length, the profile and
/// the speech geometry, under `model-snapshot`/1.
fn snapshot_hash(
    admitted: &AdmittedSourceDescriptor,
    profile: &ResidentProfile,
    speech: &SpeechMetadata,
) -> ServingResult<ContentHash> {
    let mut hasher = Sha256::new();
    hasher.update(b"tentaforge/whisper-model-snapshot/1\0");
    hasher.update(admitted.identity.digest());
    hasher.update(admitted.length.to_le_bytes());
    hasher.update(profile.name.as_bytes());
    hasher.update(profile.version.to_le_bytes());
    hasher.update(profile.body_hash.digest());
    for value in [
        speech.mel_bins,
        speech.audio_context,
        speech.audio_state,
        speech.audio_heads,
        speech.audio_layers,
        speech.text_context,
        speech.text_state,
        speech.text_heads,
        speech.text_layers,
        speech.vocabulary,
    ] {
        hasher.update(value.to_le_bytes());
    }
    // the stored vocabulary rides in the metadata, so the snapshot binds it to the file too
    hasher.update([speech.weight_form]);
    hasher.update((speech.vocabulary_entries.len() as u64).to_le_bytes());
    for entry in &speech.vocabulary_entries {
        hasher.update((entry.len() as u64).to_le_bytes());
        hasher.update(entry);
    }
    content_hash("model-snapshot", hasher.finalize().into())
}

/// **The resident artifact of a completed Whisper GGML source**, its leaves read from `file` (the
/// same file the reader admitted, read again at every source's span and checked against the
/// reader's SHA-256 of it, so a file changed underneath is refused).
///
/// # Errors
///
/// A source that is not a `whisper-encoder-decoder` model, a read that fails, or bytes that are
/// not the ones the reader admitted.
pub fn whisper_artifact<F: Read + Seek>(
    source: &WhisperGgmlSource,
    file: &mut F,
    binding: &BindingSchemaExpectation,
) -> ServingResult<WhisperArtifact> {
    let profile = whisper_profile()?;
    let whole = source
        .whole_sha256()
        .ok_or_else(|| refusal("the reader did not complete"))?;
    let admitted = AdmittedSourceDescriptor {
        identity: content_hash(WHISPER_SOURCE_DOMAIN, whole)?,
        length: source.consumed(),
    };
    let speech = speech_metadata(source)?;
    let snapshot = snapshot_hash(&admitted, profile, &speech)?;
    let spans = source_spans(source)?;
    let metadata = whisper_resident_metadata(speech, snapshot.clone(), &admitted.identity, &spans)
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
    let manifest = whisper_manifest(&metadata, &metadata_bytes, profile, binding, leaves)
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
    Ok(WhisperArtifact {
        admitted,
        metadata,
        metadata_bytes,
        manifest,
    })
}

/// **The leaves of every source of `metadata`**, read from `file` (the same file the reader
/// admitted, read again at every source's span and checked against the reader's SHA-256 of it, so a
/// file changed underneath is refused), in source order. Shared by the Whisper, the vision tower and
/// the VoxCPM2 artifacts; `subject` names the artifact in a refusal. A resident affine matrix's
/// sidecar (`is_affine_sidecar`) has no leaves of its own: it is read and checked with its codes,
/// whose resident bytes it is written into.
pub(crate) fn resident_leaves<F: Read + Seek>(
    subject: &'static str,
    metadata: &ResidentMetadata,
    file: &mut F,
) -> ServingResult<Vec<Vec<ChunkDigest>>> {
    let mut leaves: Vec<Vec<ChunkDigest>> = Vec::with_capacity(metadata.sources.len());
    let mut read = |resident: &ResidentMetadataSource| -> ServingResult<Vec<u8>> {
        let length = usize::try_from(resident.source_byte_length)
            .map_err(|_| refusal_of(subject, "a payload length"))?;
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(length)
            .map_err(|_| refusal_of(subject, "a payload buffer"))?;
        payload.resize(length, 0);
        file.seek(SeekFrom::Start(resident.source_byte_offset))
            .and_then(|_| file.read_exact(&mut payload))
            .map_err(|error| refusal_of(subject, format!("reading {}: {error}", resident.name)))?;
        Ok(payload)
    };
    // Tensors are read in batches (the file is read in order, once) and each batch is verified and
    // hashed on one thread a tensor: a payload's digest is one sequential hash, so the parallelism
    // is across tensors. A batch holds at most BATCH_BYTES of payloads, or one larger tensor.
    const BATCH_BYTES: usize = 256 << 20;
    let mut next = 0;
    while next < metadata.sources.len() {
        let mut batch: Vec<(&ResidentMetadataSource, Vec<u8>, Option<ReadSidecars<'_>>)> =
            Vec::new();
        let mut held = 0_usize;
        while let Some(resident) = metadata.sources.get(next) {
            if tenta_execution_artifact::is_affine_sidecar(resident) {
                next += 1;
                continue;
            }
            let length = usize::try_from(resident.source_byte_length)
                .map_err(|_| refusal_of(subject, "a payload length"))?;
            if !batch.is_empty() && held + length > BATCH_BYTES {
                break;
            }
            let payload = read(resident)?;
            let sidecars = match affine_sidecars(&metadata.sources, resident) {
                Some((scales, biases)) => {
                    let (scale_bytes, bias_bytes) = (read(scales)?, read(biases)?);
                    for (sidecar, bytes) in [(scales, &scale_bytes), (biases, &bias_bytes)] {
                        if crate::producer::source_digest(bytes)?
                            != *sidecar.source_content_hash.digest()
                        {
                            return Err(refusal_of(
                                subject,
                                format!("{} is not the bytes the reader admitted", sidecar.name),
                            ));
                        }
                    }
                    Some((scales, scale_bytes, bias_bytes))
                }
                None => None,
            };
            if resident.source_encoding == tenta_execution_artifact::VISION_Q8_ENCODING
                && !tenta_execution_artifact::vision_q8_scales_are_finite(&payload)
            {
                return Err(refusal_of(
                    subject,
                    format!(
                        "{} has a Q8_0 block with an infinite or NaN scale",
                        resident.name
                    ),
                ));
            }
            held += length;
            batch.push((resident, payload, sidecars));
            next += 1;
        }
        let hashed: Vec<(bool, Option<Vec<ChunkDigest>>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = batch
                .iter()
                .map(|(resident, payload, sidecars)| {
                    scope.spawn(move || {
                        let sidecars = sidecars
                            .as_ref()
                            .map(|(scales, s, b)| (*scales, s.as_slice(), b.as_slice()));
                        (
                            crate::producer::source_digest(payload)
                                .is_ok_and(|own| own == *resident.source_content_hash.digest()),
                            resident_payload(resident, payload, sidecars)
                                .ok()
                                .map(|resident| chunk_leaves(&resident)),
                        )
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap_or((false, None)))
                .collect()
        });
        for ((resident, _, _), (matches, tensor_leaves)) in batch.iter().zip(hashed) {
            if !matches {
                return Err(refusal_of(
                    subject,
                    format!("{} is not the bytes the reader admitted", resident.name),
                ));
            }
            leaves.push(tensor_leaves.ok_or_else(|| {
                refusal_of(subject, format!("{} has no resident layout", resident.name))
            })?);
        }
    }
    Ok(leaves)
}

/// A resident affine matrix's sidecars as read: the scales' record, the scales' and the biases' bytes.
type ReadSidecars<'a> = (&'a ResidentMetadataSource, Vec<u8>, Vec<u8>);

/// A resident affine matrix's sidecars as a source's bytes lie: the scales' record, the scales' and the biases' bytes.
type Sidecars<'a> = (&'a ResidentMetadataSource, &'a [u8], &'a [u8]);

/// **The two sidecars of the resident affine matrix `codes`** among `sources` (listed by name), `None` for a source that
/// is not one.
fn affine_sidecars<'a>(
    sources: &'a [ResidentMetadataSource],
    codes: &ResidentMetadataSource,
) -> Option<(&'a ResidentMetadataSource, &'a ResidentMetadataSource)> {
    if codes.destination_encoding != tenta_execution_artifact::VOX_AFFINE
        || codes.source_encoding != tenta_execution_artifact::VOX_AFFINE_CODES
    {
        return None;
    }
    let (scales, biases) = tenta_execution_artifact::affine_sidecar_names(&codes.name)?;
    let find = |name: &str| {
        sources
            .binary_search_by(|source| source.name.as_str().cmp(name))
            .ok()
            .and_then(|at| sources.get(at))
    };
    Some((find(&scales)?, find(&biases)?))
}

/// **The bytes a source holds in the arena**: the file's payload copied unchanged, except a raw
/// `Q8_0` matrix of the vision tower (source code 9, destination `F16`), which is widened here
/// (`tenta_execution_artifact::vision_widen_q8_to_f16`), an interleaved matrix (Qwen3-ASR's
/// decoder: `Q8_0` rows in groups of 32), which is laid out here as the shared resident writer
/// lays it out, and VoxCPM2's resident affine matrix, written with its `sidecars` by
/// `tenta_execution_artifact::write_vox_affine`, before the bytes are hashed and written.
fn resident_payload<'a>(
    source: &ResidentMetadataSource,
    payload: &'a [u8],
    sidecars: Option<Sidecars<'_>>,
) -> ServingResult<std::borrow::Cow<'a, [u8]>> {
    if source.destination_encoding == tenta_execution_artifact::VOX_AFFINE {
        let fail =
            |reason: &str| refusal_of("resident payload", format!("{}: {reason}", source.name));
        let (sidecar, scales, biases) = sidecars.ok_or_else(|| fail("no sidecars"))?;
        let length = usize::try_from(source.destination_length)
            .map_err(|_| fail("the resident length exceeds the host's width"))?;
        let mut out = Vec::new();
        out.try_reserve_exact(length)
            .map_err(|_| fail("a resident buffer"))?;
        out.resize(length, 0);
        tenta_execution_artifact::write_vox_affine(
            source,
            sidecar,
            (payload, scales, biases),
            &mut out,
        )
        .map_err(|error| fail(&error.to_string()))?;
        return Ok(std::borrow::Cow::Owned(out));
    }
    if source.destination_group_shift != 0 {
        return interleaved_payload(source, payload).map(std::borrow::Cow::Owned);
    }
    Ok(
        if source.source_encoding == tenta_execution_artifact::VISION_Q8_ENCODING
            && source.destination_encoding == tenta_execution_artifact::VISION_HALF_ENCODING
        {
            std::borrow::Cow::Owned(tenta_execution_artifact::vision_widen_q8_to_f16(payload))
        } else {
            std::borrow::Cow::Borrowed(payload)
        },
    )
}

/// An interleaved matrix (rows in groups of 32: Qwen3-ASR's `Q8_0` decoder, VoxCPM2's `Q8_0` and `Q4_K` steps) laid out
/// by the shared resident writer (`tenta_execution_artifact::write_resident_tensor`), whatever its source encoding.
fn interleaved_payload(
    source: &tenta_execution_artifact::ResidentMetadataSource,
    payload: &[u8],
) -> ServingResult<Vec<u8>> {
    let fail = |reason: &str| refusal_of("resident payload", format!("{}: {reason}", source.name));
    let length = usize::try_from(source.destination_length)
        .map_err(|_| fail("the resident length exceeds the host's width"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(length)
        .map_err(|_| fail("a resident buffer"))?;
    out.resize(length, 0);
    let written = tenta_execution_artifact::write_resident_tensor(source, payload, &mut out)
        .map_err(|error| fail(&error.to_string()))?;
    if written != length {
        return Err(fail("the resident length is not the destination's"));
    }
    Ok(out)
}

/// The window every component is written in; weights windows start at a leaf.
pub const WHISPER_UPLOAD_WINDOW_BYTES: usize = 16 * 1024 * 1024;

/// One leaf of the weights tree, in bytes.
const LEAF_BYTES: usize = 1 << 20;

impl WhisperArtifact {
    /// **Every chunk of the model-load words, in the order they are written**: the metadata, the
    /// constants span (the F32 sources laid at their destinations), then each weights source in
    /// windows that start at a leaf, each with the hash the receiver checks it against. `file` is
    /// the GGML file the artifact was made from. Backend-neutral: the caller owns the load handle
    /// and writes what it is handed.
    ///
    /// # Errors
    ///
    /// A refusal when a source does not lie inside `file`, a destination overruns the constants,
    /// a weights source has no manifest tensor, or `write` refuses.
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
    /// the metadata carries, and the artifact's own snapshot hash. The three pins are the
    /// artifact's identity under their own domains (a Whisper file has no processor or
    /// configuration of its own to pin).
    ///
    /// # Errors
    ///
    /// A refusal when a hash or the profile reference cannot be represented.
    pub fn load_snapshot(&self) -> ServingResult<tenta_device::plugin::repr::ModelSnapshotRepr> {
        // a Whisper file names no suppressed words: its picks are the speech decoder's own
        resident_load_snapshot(
            SUBJECT,
            &self.admitted,
            &self.metadata,
            whisper_profile()?,
            &[],
        )
    }
}

/// **Every chunk of the model-load words of a resident artifact whose sources are its file's
/// payloads copied unchanged**, in the order they are written: the metadata, the constants span
/// (the `F32` sources laid at their destinations), then each weights source in windows that start
/// at a leaf, each with the hash the receiver checks it against. Shared by the Whisper, the vision
/// tower and the VoxCPM2 artifacts; `subject` names the artifact in a refusal. A resident affine
/// matrix's sidecar writes nothing of its own: its pairs are written in its codes' bytes.
pub(crate) fn resident_chunks(
    subject: &'static str,
    metadata: &ResidentMetadata,
    metadata_bytes: &[u8],
    manifest: &ExecutionManifest,
    file: &[u8],
    mut write: impl FnMut(u32, u64, &[u8], ContentHash) -> ServingResult<()>,
) -> ServingResult<()> {
    let refusal = |reason: &dyn std::fmt::Display| refusal_of(subject, reason.to_string());
    let window = WHISPER_UPLOAD_WINDOW_BYTES;
    let hash_of = |bytes: &[u8]| chunk_hash(bytes).map_err(|error| refusal(&error));
    for (index, piece) in metadata_bytes.chunks(window).enumerate() {
        write(
            COMPONENT_METADATA,
            (index * window) as u64,
            piece,
            hash_of(piece)?,
        )?;
    }
    let bytes_of = |source: &ResidentMetadataSource| -> ServingResult<&[u8]> {
        let at = usize::try_from(source.source_byte_offset)
            .map_err(|_| refusal(&"a source offset does not fit"))?;
        let length = usize::try_from(source.source_byte_length)
            .map_err(|_| refusal(&"a source length does not fit"))?;
        at.checked_add(length)
            .and_then(|end| file.get(at..end))
            .ok_or_else(|| refusal(&format!("source {} lies outside the file", source.name)))
    };
    let mut constants_end = 0_usize;
    for source in metadata.sources.iter().filter(|s| s.destination_span == 1) {
        let end = source
            .destination_offset
            .checked_add(source.destination_length)
            .and_then(|end| usize::try_from(end).ok())
            .ok_or_else(|| refusal(&"a constant destination does not fit"))?;
        constants_end = constants_end.max(end);
    }
    let mut constants = vec![0_u8; constants_end];
    for source in metadata.sources.iter().filter(|s| s.destination_span == 1) {
        let at = source.destination_offset as usize;
        let length = source.destination_length as usize;
        let bytes = bytes_of(source)?;
        constants
            .get_mut(at..at + length)
            .filter(|to| to.len() == bytes.len())
            .ok_or_else(|| {
                refusal(&format!(
                    "constant {} disagrees with its length",
                    source.name
                ))
            })?
            .copy_from_slice(bytes);
    }
    for (index, piece) in constants.chunks(window).enumerate() {
        write(
            COMPONENT_CONSTANTS,
            (index * window) as u64,
            piece,
            hash_of(piece)?,
        )?;
    }
    for source in metadata
        .sources
        .iter()
        .filter(|s| s.destination_span == 0 && !tenta_execution_artifact::is_affine_sidecar(s))
    {
        let tensor = manifest
            .tensors
            .iter()
            // the codec's rule: an `F32` source's tensor is of role 1, in whichever span it lies (VoxCPM2's vectors lie in
            // the weights span)
            .find(|tensor| {
                tensor.name == source.name && tensor.role == u32::from(source.source_encoding == 0)
            })
            .ok_or_else(|| refusal(&format!("no manifest tensor for {}", source.name)))?;
        let file_bytes = bytes_of(source)?;
        if source.source_encoding == tenta_execution_artifact::VISION_Q8_ENCODING
            && !tenta_execution_artifact::vision_q8_scales_are_finite(file_bytes)
        {
            return Err(refusal(&format!(
                "{} has a Q8_0 block with an infinite or NaN scale",
                source.name
            )));
        }
        let sidecars = match affine_sidecars(&metadata.sources, source) {
            Some((scales, biases)) => Some((scales, bytes_of(scales)?, bytes_of(biases)?)),
            None => None,
        };
        let resident = resident_payload(source, file_bytes, sidecars)?;
        for (index, piece) in resident.chunks(window).enumerate() {
            let first = index * window / LEAF_BYTES;
            let leaves = tensor
                .chunks
                .get(first..first + piece.len().div_ceil(LEAF_BYTES))
                .ok_or_else(|| refusal(&format!("{} has too few leaves", source.name)))?;
            let tree =
                write_tree_hash(piece.len() as u64, leaves).map_err(|error| refusal(&error))?;
            write(
                COMPONENT_WEIGHTS,
                source.destination_offset + (index * window) as u64,
                piece,
                tree,
            )?;
        }
    }
    Ok(())
}

/// **The block a load's shape carries of the tokens its picks never answer** (ABI 85, ADR-0013 amendment of 2026-12-17):
/// `ids` as recognition read them, refused by name past the block's sixteen. Every snapshot a load begins with is built
/// through it, so no consumer of a snapshot loads without the file's list.
///
/// # Errors
///
/// A list longer than the block holds.
pub fn suppressed_block(
    ids: &[u32],
) -> ServingResult<tenta_device::plugin::repr::SuppressedTokensRepr> {
    tenta_device::plugin::repr::SuppressedTokensRepr::of(ids).ok_or_else(|| {
        ServingRefusal::ModelAdmissionRefused {
            subject: "suppressed tokens",
            reason: format!(
                "the file's tokenizer.ggml.suppress_tokens names {} tokens; a load carries at most {}",
                ids.len(),
                tenta_device::plugin::repr::SuppressedTokensRepr::MOST
            ),
        }
    })
}

/// **The tokens a GGUF document's picks never answer**: its own `tokenizer.ggml.suppress_tokens` as recognition reads
/// it (`tenta_model_formats::suppressed_tokens`, below `vocabulary`), refused by name where the key is not a list of
/// 32-bit integers or names more than a load carries.
///
/// # Errors
///
/// A key of another type, or a list past [`suppressed_block`]'s.
pub(crate) fn document_suppressed(
    document: &tenta_model_formats::GgufDocument,
    vocabulary: usize,
) -> ServingResult<Vec<u32>> {
    let ids = tenta_model_formats::suppressed_tokens(document, vocabulary).map_err(|error| {
        ServingRefusal::ModelAdmissionRefused {
            subject: "suppressed tokens",
            reason: error.to_string(),
        }
    })?;
    suppressed_block(&ids)?;
    Ok(ids)
}

/// **The snapshot a load of a resident artifact begins with**: the admitted source, the
/// registered `profile`, the shape the metadata carries, and the artifact's own snapshot hash. The
/// three pins are the artifact's identity under their own domains. Shared by the Whisper and the
/// vision tower artifacts; `subject` names the artifact in a refusal.
pub(crate) fn resident_load_snapshot(
    subject: &'static str,
    admitted: &AdmittedSourceDescriptor,
    metadata: &ResidentMetadata,
    profile: &ResidentProfile,
    suppressed: &[u32],
) -> ServingResult<tenta_device::plugin::repr::ModelSnapshotRepr> {
    use tenta_device::plugin::repr::{
        ContentHashRepr, ModelShapeRepr, ModelSnapshotRepr, ProfileRefRepr,
    };
    let repr = |hash: &ContentHash| {
        ContentHashRepr::of(hash).map_err(|error| refusal_of(subject, error.to_string()))
    };
    let pin = |domain: &str| {
        content_hash(domain, *admitted.identity.digest()).and_then(|hash| repr(&hash))
    };
    let shape = &metadata.shape;
    let recurrence = shape.recurrence;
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
        recurrence_present: u32::from(recurrence.is_some()),
        recurrence_reserved: 0,
        gdp: recurrence.and_then(|r| r.gdp).map_or([0; 4], |g| g.words()),
        recurrence_state: recurrence.map_or(0, |it| it.state as u64),
        recurrence_key_heads: recurrence.map_or(0, |it| it.key_heads as u64),
        recurrence_value_heads: recurrence.map_or(0, |it| it.value_heads as u64),
        recurrence_conv_kernel: recurrence.map_or(0, |it| it.conv_kernel as u64),
        recurrence_full_attention_interval: recurrence
            .map_or(0, |it| it.full_attention_interval as u64),
        moe: ::tenta_device::plugin::repr::MoeShapeRepr::of(shape.moe.as_ref()),
        stream: ::tenta_device::plugin::repr::StreamShapeRepr::of(shape.stream.as_ref()),
        kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::of(shape.kv_layout.as_ref()),
        suppressed: suppressed_block(suppressed)?,
    };
    Ok(ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: repr(&admitted.identity)?,
        source_artifact_length: admitted.length,
        profile: ProfileRefRepr::new(
            profile.name,
            profile.version,
            repr(&profile.body_hash)?,
            repr(&profile.schema_ref)?,
        )
        .map_err(|error| refusal_of(subject, error.to_string()))?,
        shape_hash: pin("model-shape")?,
        shape: shape_repr,
        pinned_model_hash: pin("model-pin")?,
        pinned_processors_hash: pin("processors-pin")?,
        pinned_configuration_hash: pin("configuration-pin")?,
        snapshot_hash: repr(&metadata.model_snapshot_hash)?,
    })
}

/// **The resident artifact of the Whisper GGML file at `path`, and the bytes its sources lie in**:
/// the original reader's admission, then [`whisper_artifact`] under the `decode-v1` binding.
///
/// # Errors
///
/// A file the reader does not admit, or any refusal of [`whisper_artifact`].
pub fn artifact_from_path(path: &std::path::Path) -> ServingResult<(WhisperArtifact, Vec<u8>)> {
    use tenta_model_formats::{
        WhisperGgmlConstruction, WhisperGgmlInput, WhisperGgmlLimits, WhisperGgmlOutcome,
    };
    // A megabyte of streaming buffer: the payloads are hashed through it, and 8 KiB reads cost a
    // system call every 8 KiB of a gigabyte-sized file.
    let defaults = WhisperGgmlLimits::default();
    let limits = WhisperGgmlLimits {
        buffer_bytes: 1 << 20,
        retained_bytes: defaults.retained_bytes + (1 << 20),
        ..defaults
    };
    let mut construction = WhisperGgmlConstruction::<std::fs::File>::holding(
        WhisperGgmlInput::Path {
            path: path.to_path_buf(),
        },
        limits,
    );
    construction
        .read()
        .map_err(|_| refusal("the Whisper reader was interrupted"))?;
    let WhisperGgmlOutcome::Ready(ready) = construction.into_ready() else {
        return Err(refusal(format!(
            "{} is not a Whisper GGML file the reader admits",
            path.display()
        )));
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
    let artifact = whisper_artifact(ready.source(), &mut file, &binding)?;
    let bytes = std::fs::read(path).map_err(|e| refusal(e.to_string()))?;
    Ok((artifact, bytes))
}

impl WhisperArtifact {
    /// What an executor over this artifact is pinned to: its snapshot digest under three domains,
    /// and the window its metadata declares.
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use tenta_model_formats::{
        WhisperGgmlConstruction, WhisperGgmlInput, WhisperGgmlLimits, WhisperGgmlOutcome,
    };

    /// **The pinned base GGML file's artifact** (run by hand): 246 sources, the conv and cross
    /// planes where the amendment puts them, a manifest the codec admits.
    #[test]
    #[ignore = "reads the 148 MB Whisper base GGML file"]
    fn the_base_ggml_file_becomes_a_whisper_artifact() {
        let path = std::env::var_os("TF_WHISPER_GGML").map_or_else(
            || {
                PathBuf::from(tenta_test_models::path(
                    "whisper-readiness-20261008/ggerganov__whisper.cpp/ggml-base.bin",
                ))
            },
            PathBuf::from,
        );
        let mut construction = WhisperGgmlConstruction::<std::fs::File>::holding(
            WhisperGgmlInput::Path { path: path.clone() },
            WhisperGgmlLimits::default(),
        );
        construction.read().expect("the reader completes");
        let WhisperGgmlOutcome::Ready(ready) = construction.into_ready() else {
            panic!("the reader did not complete");
        };
        let binding = BindingSchemaExpectation {
            id: "decode-v1".to_owned(),
            version: 1,
            hash: content_hash("binding-schema", [3; 32]).expect("hash"),
        };
        let mut file = std::fs::File::open(&path).expect("the file");
        let artifact = whisper_artifact(ready.source(), &mut file, &binding).expect("the artifact");
        assert_eq!(artifact.metadata.sources.len(), 246);
        assert_eq!(artifact.manifest.tensors.len(), 246);
        assert_eq!(artifact.manifest.schedule_class, 2);
        let speech = artifact.metadata.speech.as_ref().expect("speech");
        assert_eq!(speech.vocabulary_entries.len(), 50_257);
        assert_eq!((speech.vocabulary, speech.mel_bins), (51_865, 80));
        let weights = artifact.manifest.spans[0].length;
        println!(
            "weights span {weights} bytes, constants span {} bytes, metadata {} bytes",
            artifact.manifest.spans[1].length,
            artifact.metadata_bytes.len()
        );
        // every half-precision payload of the file, and nothing else, is in the weights span
        let f16: u64 = artifact
            .metadata
            .sources
            .iter()
            .filter(|s| s.source_encoding == 2)
            .map(|s| s.destination_length)
            .sum();
        assert!(weights >= f16 && weights < f16 + 256 * 246);
    }

    /// **The host's non-speech list over base's byte vocabulary is Hugging Face's** (the
    /// `suppress_tokens` of `openai/whisper-base`'s pinned `generation_config.json`, its 82 ids below
    /// 50,257; the specials it adds are `always_suppressed`'s).
    #[test]
    #[ignore = "reads the 148 MB Whisper base GGML file"]
    fn the_non_speech_list_of_base_is_the_published_one() {
        let path = std::env::var_os("TF_WHISPER_GGML").map_or_else(
            || {
                PathBuf::from(tenta_test_models::path(
                    "whisper-readiness-20261008/ggerganov__whisper.cpp/ggml-base.bin",
                ))
            },
            PathBuf::from,
        );
        let mut construction = WhisperGgmlConstruction::<std::fs::File>::holding(
            WhisperGgmlInput::Path { path },
            WhisperGgmlLimits::default(),
        );
        construction.read().expect("the reader completes");
        let WhisperGgmlOutcome::Ready(ready) = construction.into_ready() else {
            panic!("the reader did not complete");
        };
        let entries = &ready.source().vocabulary().expect("vocabulary").entries;
        let published: [u32; 82] = [
            1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31, 58, 59, 60, 61, 62, 63, 90, 91, 92, 93,
            359, 503, 522, 542, 873, 893, 902, 918, 922, 931, 1350, 1853, 1982, 2460, 2627, 3246,
            3253, 3268, 3536, 3846, 3961, 4183, 4667, 6585, 6647, 7273, 9061, 9383, 10428, 10929,
            11938, 12033, 12331, 12562, 13793, 14157, 14635, 15265, 15618, 16553, 16604, 18362,
            18956, 20075, 21675, 22520, 26130, 26161, 26435, 28279, 29464, 31650, 32302, 32470,
            36865, 42863, 47425, 49870, 50254,
        ];
        assert_eq!(
            tenta_whisper::filters::non_speech_tokens(entries),
            published
        );
    }

    /// **The prompt encoder over base's vocabulary answers openai/whisper's tokenizer**: every
    /// string of `evidence/TF-P02-118/prompt-reference-20261027.lines` (Polish, emoji, contractions,
    /// whitespace runs, CJK, combining marks; `scripts/prompt_reference.py`) gives the reference's
    /// pieces, its `encode` ids and `transcribe`'s `" " + strip()` ids, and its special-token
    /// spellings are refused.
    #[test]
    #[ignore = "reads the 148 MB Whisper base GGML file"]
    fn the_prompt_encoder_answers_the_reference_tokenizer() {
        let path = std::env::var_os("TF_WHISPER_GGML").map_or_else(
            || {
                PathBuf::from(tenta_test_models::path(
                    "whisper-readiness-20261008/ggerganov__whisper.cpp/ggml-base.bin",
                ))
            },
            PathBuf::from,
        );
        let mut construction = WhisperGgmlConstruction::<std::fs::File>::holding(
            WhisperGgmlInput::Path { path },
            WhisperGgmlLimits::default(),
        );
        construction.read().expect("the reader completes");
        let WhisperGgmlOutcome::Ready(ready) = construction.into_ready() else {
            panic!("the reader did not complete");
        };
        let entries = &ready.source().vocabulary().expect("vocabulary").entries;
        let layout = tenta_whisper::TokenLayout::from_vocab_size(51_865).expect("layout");
        let encoder = tenta_whisper::prompt::WhisperPromptEncoder::new(entries, &layout);
        let lines = std::fs::read_to_string(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../../evidence/TF-P02-118/prompt-reference-20261027.lines"),
        )
        .expect("the reference");
        let text_of = |hex: &str| {
            let bytes: Vec<u8> = (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex"))
                .collect();
            String::from_utf8(bytes).expect("utf-8")
        };
        let ids = |field: &str| -> Vec<u32> {
            field
                .split(',')
                .filter(|v| !v.is_empty())
                .map(|v| v.parse().expect("an id"))
                .collect()
        };
        let mut text = String::new();
        let (mut cases, mut refused) = (0, 0);
        for line in lines.lines() {
            let (key, value) = line.split_once(' ').unwrap_or((line, ""));
            match key {
                "text" => text = text_of(value),
                "pieces" => {
                    let pieces: Vec<String> = value
                        .split(',')
                        .filter(|v| !v.is_empty())
                        .map(text_of)
                        .collect();
                    assert_eq!(tenta_whisper::prompt::pre_split(&text), pieces, "{text:?}");
                }
                "tokens" => {
                    assert_eq!(encoder.encode(&text), Ok(ids(value)), "{text:?}");
                    cases += 1;
                }
                "initial" => {
                    assert_eq!(encoder.initial_prompt(&text), Ok(ids(value)), "{text:?}");
                }
                "refused" => {
                    let spelled = text_of(value);
                    assert!(
                        matches!(
                            encoder.encode(&spelled),
                            Err(tenta_whisper::prompt::PromptError::SpecialToken(_))
                        ),
                        "{spelled:?}"
                    );
                    refused += 1;
                }
                other => panic!("an unknown line {other}"),
            }
        }
        assert_eq!((cases, refused), (16, 4));
    }
}
