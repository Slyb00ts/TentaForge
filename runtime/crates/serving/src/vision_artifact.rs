// =============================================================================
// File: vision_artifact.rs
// Description: A vision tower's resident artifact (ADR-0016 amendments of 2026-11-01 and 2026-12-23, ADR-0065): the vision block, the sources and the manifest of `qwen3vl-vision-tower` over a `qwen3vl_merger` mmproj, or of `nemochonk-vision-tower` over NemoChonk Nano's `pixtral` one, built from the workspace's one GGUF reader and the file's own payload bytes.
// Example: let (artifact, bytes) = vision_artifact_from_path(path)?;
// =============================================================================

//! **What this is.** The host half of loading the vision tower through the one path: the GGUF
//! reader admits the mmproj file (its metadata, every tensor's span and SHA-256); this module reads
//! the vision block from the metadata, names every source as the profile names it, lets
//! `tenta-execution-artifact` place them, and finalizes the manifest over the leaves of the file's
//! own payload bytes. The resident image is the file's payloads copied unchanged (`BF16` and `F16`
//! matrices and `F32` tensors): the backend converts and pads at its seal, so the upload is a copy
//! of each source's bytes to its destination, written by the same chunk order the Whisper artifact
//! uses. The one exception is a raw `Q8_0` matrix (profile version 2), which the host widens to
//! `F16` as it hashes and writes it.
//!
//! **Which tower a file holds is its own word**, `clip.projector_type`: the block, the profile and
//! the reader of a client's image ([`crate::image_input::ImageReader`]) follow from it. A Nano tower
//! keeps every tensor in its file's encoding, `Q8_0` too.

use std::io::{Read, Seek};

use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, ExecutionManifest, ResidentMetadata,
    ResidentMetadataContext, ResidentProfile, VISION_HALF_ENCODING, VISION_PLANE_ENCODING,
    VISION_Q8_ENCODING, VisionMetadata, VisionSourceSpan, admit_nemochonk_vision,
    nemochonk_vision_encoding, nemochonk_vision_resident_metadata, resident_profiles,
    vision_manifest, vision_resident_metadata,
};
use tenta_model_formats::{
    GgufByteOrder, GgufDocument, MetadataArray, MetadataValue, QuantizationType,
};

use crate::error::{ServingRefusal, ServingResult};
use crate::whisper_artifact::{resident_chunks, resident_leaves, resident_load_snapshot};

/// The profile every `qwen3vl_merger` mmproj is loaded under.
pub const VISION_PROFILE: &str = "qwen3vl-vision-tower";

/// The profile NemoChonk Nano's `pixtral` mmproj is loaded under.
pub use tenta_execution_artifact::NEMOCHONK_VISION_PROFILE_NAME;

/// The subject a vision tower artifact's refusals name.
const SUBJECT: &str = "vision tower artifact";

/// The projectors this module admits (`clip.projector_type`): Qwen3-VL's and NemoChonk Nano's.
const PROJECTOR: &str = "qwen3vl_merger";
const NEMOCHONK_PROJECTOR: &str = "pixtral";

/// The fewest and the most image rows (merged tokens) one image is resized to: llama.cpp's
/// `set_limit_image_tokens(8, 4096)` for Qwen3-VL (`evidence/TF-P02-104/mmproj-qwen38-metadata.txt`),
/// which the file does not carry.
const MIN_IMAGE_ROWS: u32 = 8;
const MAX_IMAGE_ROWS: u32 = 4096;

/// The vision rotary's frequency base, a constant of llama.cpp's graph the file does not carry.
const ROPE_THETA: f32 = 10_000.0;

fn refusal(reason: impl Into<String>) -> ServingRefusal {
    ServingRefusal::ModelAdmissionRefused {
        subject: SUBJECT,
        reason: reason.into(),
    }
}

pub(crate) fn content_hash(domain: &str, digest: [u8; 32]) -> ServingResult<ContentHash> {
    Ok(ContentHash::new(
        SchemaId::of_source(domain).map_err(|error| refusal(error.to_string()))?,
        digest,
    ))
}

/// **A vision tower file's resident artifact**: the admitted source, the metadata and its encoded
/// section, and the finalized manifest.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionArtifact {
    pub admitted: AdmittedSourceDescriptor,
    pub metadata: ResidentMetadata,
    pub metadata_bytes: Vec<u8>,
    pub manifest: ExecutionManifest,
}

/// The registered `qwen3vl-vision-tower` profile, version 1 (`BF16` matrices only).
///
/// # Errors
///
/// When the registry does not hold it.
pub fn vision_profile() -> ServingResult<&'static ResidentProfile> {
    vision_profile_version(1)
}

/// The registered `qwen3vl-vision-tower` profile of `version`: 1 keeps `BF16` matrices, 2 also reads
/// `F16` and raw `Q8_0` ones (the mmproj files in circulation) and keeps both as `F16`.
///
/// # Errors
///
/// When the registry does not hold that version.
pub fn vision_profile_version(version: u32) -> ServingResult<&'static ResidentProfile> {
    registered(VISION_PROFILE, version)
}

/// The registered profile `name` of `version`.
fn registered(name: &str, version: u32) -> ServingResult<&'static ResidentProfile> {
    resident_profiles()
        .map_err(|error| refusal(error.to_string()))?
        .iter()
        .find(|profile| profile.name == name && profile.version == version)
        .ok_or_else(|| refusal("the vision tower profile is not registered"))
}

/// Whether `profile` is a vision tower's.
#[must_use]
pub fn is_tower(profile: &str) -> bool {
    matches!(profile, VISION_PROFILE | NEMOCHONK_VISION_PROFILE_NAME)
}

pub(crate) fn count(document: &GgufDocument, key: &str) -> ServingResult<u32> {
    match document.metadata(key) {
        Some(MetadataValue::Unsigned(value)) => {
            u32::try_from(*value).map_err(|_| refusal(format!("{key} does not fit 32 bits")))
        }
        Some(_) => Err(refusal(format!("{key} is not an unsigned integer"))),
        None => Err(refusal(format!("{key} is missing"))),
    }
}

/// The three `f32` values of a float array key, as bits.
fn triple(document: &GgufDocument, key: &str) -> ServingResult<[u32; 3]> {
    match document.array(key) {
        Some(MetadataArray::Float32(values)) => match values.as_slice() {
            [a, b, c] => Ok([a.to_bits(), b.to_bits(), c.to_bits()]),
            _ => Err(refusal(format!("{key} does not hold three values"))),
        },
        _ => Err(refusal(format!(
            "{key} is not an array of three f32 values"
        ))),
    }
}

/// Whether the file holds a NemoChonk Nano tower, by its projector; one of neither tower is refused.
fn is_nemochonk(document: &GgufDocument) -> ServingResult<bool> {
    match document.metadata("clip.projector_type") {
        Some(MetadataValue::String(value)) if value == PROJECTOR => Ok(false),
        Some(MetadataValue::String(value)) if value == NEMOCHONK_PROJECTOR => Ok(true),
        _ => Err(refusal(
            "clip.projector_type is neither qwen3vl_merger nor pixtral",
        )),
    }
}

/// A key that is a float, narrowed to the `f32` it was written as.
fn float(document: &GgufDocument, key: &str) -> ServingResult<f32> {
    document
        .metadata(key)
        .and_then(MetadataValue::as_f64)
        .map(|value| value as f32)
        .ok_or_else(|| refusal(format!("{key} is not a float")))
}

/// **The vision block a Nano mmproj declares**: every word its own key's, the rows an image may leave
/// what its side gives. A file whose graph or image processing is another's (its feed-forward not
/// gated by SiLU, another resize, an image held to another edge than the rotary's) is refused by the
/// key that says so.
fn nemochonk_vision_metadata(document: &GgufDocument) -> ServingResult<VisionMetadata> {
    if document.metadata("clip.use_silu") != Some(&MetadataValue::Bool(true)) {
        return Err(refusal("clip.use_silu is not true"));
    }
    if document.metadata("clip.vision.image_resize_algo")
        != Some(&MetadataValue::String("bicubic_opencv".to_owned()))
    {
        return Err(refusal(
            "clip.vision.image_resize_algo is not bicubic_opencv",
        ));
    }
    let edge = count(document, "clip.vision.image_size")?;
    if count(document, "clip.vision.preproc_image_size")? != edge {
        return Err(refusal(
            "clip.vision.preproc_image_size is not clip.vision.image_size",
        ));
    }
    let patch_size = count(document, "clip.vision.patch_size")?;
    let position_side = edge
        .checked_div(patch_size)
        .filter(|side| side.checked_mul(patch_size) == Some(edge))
        .ok_or_else(|| refusal("clip.vision.image_size is not whole patches"))?;
    let spatial_merge = count(document, "clip.vision.spatial_merge_size")?;
    let side = position_side.checked_div(spatial_merge).unwrap_or(0);
    let vision = VisionMetadata {
        hidden: count(document, "clip.vision.embedding_length")?,
        heads: count(document, "clip.vision.attention.head_count")?,
        feed_forward: count(document, "clip.vision.feed_forward_length")?,
        blocks: count(document, "clip.vision.block_count")?,
        channels: 3,
        patch_size,
        position_side,
        spatial_merge,
        projection: count(document, "clip.vision.projection_dim")?,
        min_rows: 1,
        max_rows: side
            .checked_mul(side)
            .and_then(|rows| rows.checked_add(side.saturating_sub(1)))
            .ok_or_else(|| refusal("clip.vision.image_size leaves too many rows"))?,
        epsilon_bits: float(document, "clip.vision.attention.layer_norm_epsilon")?.to_bits(),
        rope_theta_bits: float(document, "clip.rope.freq_base")?.to_bits(),
        image_mean_bits: triple(document, "clip.vision.image_mean")?,
        image_std_bits: triple(document, "clip.vision.image_std")?,
    };
    admit_nemochonk_vision(&vision).map_err(|error| refusal(error.to_string()))?;
    Ok(vision)
}

/// **The vision block an mmproj declares**: its geometry from the `clip.vision.*` keys (and, for a
/// `qwen3vl_merger`, the position table's rows), its preprocessing constants, and the profile's row
/// bounds and rotary base. A file of another projector, with a DeepStack layer, or of another merge
/// than two is refused by name.
///
/// # Errors
///
/// A key that is missing or of another type, or a geometry the profile does not admit.
pub fn vision_metadata(document: &GgufDocument) -> ServingResult<VisionMetadata> {
    if is_nemochonk(document)? {
        return nemochonk_vision_metadata(document);
    }
    if let Some(MetadataArray::Bool(layers)) = document.array("clip.vision.is_deepstack_layers")
        && layers.iter().any(|deepstack| *deepstack)
    {
        return Err(refusal(
            "a DeepStack layer is not admitted under qwen3vl-vision-tower version 1",
        ));
    }
    let epsilon = float(document, "clip.vision.attention.layer_norm_epsilon")?;
    let hidden = count(document, "clip.vision.embedding_length")?;
    let positions = document
        .tensors()
        .iter()
        .find(|tensor| tensor.name == "v.position_embd.weight")
        .ok_or_else(|| refusal("the file has no v.position_embd.weight"))?;
    let rows = positions.dimensions.get(1).copied().unwrap_or(0);
    let side = rows.isqrt();
    if rows == 0 || side * side != rows {
        return Err(refusal("v.position_embd.weight is not a square table"));
    }
    let vision = VisionMetadata {
        hidden,
        heads: count(document, "clip.vision.attention.head_count")?,
        feed_forward: count(document, "clip.vision.feed_forward_length")?,
        blocks: count(document, "clip.vision.block_count")?,
        channels: 3,
        patch_size: count(document, "clip.vision.patch_size")?,
        position_side: u32::try_from(side).map_err(|_| refusal("the position table side"))?,
        spatial_merge: count(document, "clip.vision.spatial_merge_size")?,
        projection: count(document, "clip.vision.projection_dim")?,
        min_rows: MIN_IMAGE_ROWS,
        max_rows: MAX_IMAGE_ROWS,
        epsilon_bits: epsilon.to_bits(),
        rope_theta_bits: ROPE_THETA.to_bits(),
        image_mean_bits: triple(document, "clip.vision.image_mean")?,
        image_std_bits: triple(document, "clip.vision.image_std")?,
    };
    if vision.spatial_merge != 2 {
        return Err(refusal(
            "a spatial merge other than two is not qwen3vl_merger's",
        ));
    }
    vision.admit().map_err(|error| refusal(error.to_string()))?;
    Ok(vision)
}

/// **Every tensor the file holds**, as the profile names them: its own name, its span, its
/// dimensions (GGUF order), its encoding and the reader's SHA-256 of its payload. A tensor in a
/// type the profile does not read (for Qwen's anything but `F32`, `BF16`, `F16` and `Q8_0`, for a
/// Nano tower what [`nemochonk_vision_encoding`] does not name) is refused by name.
///
/// # Errors
///
/// A tensor of another type, or a span past the file.
pub fn source_spans(document: &GgufDocument) -> ServingResult<Vec<VisionSourceSpan>> {
    let nemochonk = is_nemochonk(document)?;
    let mut spans = Vec::with_capacity(document.tensors().len());
    for (index, tensor) in document.tensors().iter().enumerate() {
        let encoding = match tensor.quantization {
            stored if nemochonk => nemochonk_vision_encoding(stored as u32).ok_or_else(|| {
                refusal(format!(
                    "{} is stored as {stored:?}, which nemochonk-vision-tower does not keep",
                    tensor.name
                ))
            })?,
            QuantizationType::F32 => 0,
            QuantizationType::Bf16 => VISION_PLANE_ENCODING,
            QuantizationType::F16 => VISION_HALF_ENCODING,
            QuantizationType::Q8_0 => VISION_Q8_ENCODING,
            other => {
                return Err(refusal(format!(
                    "{} is stored as {other:?}; qwen3vl-vision-tower keeps F32 tensors and BF16, F16 or Q8_0 \
                     matrices",
                    tensor.name
                )));
            }
        };
        let digest = document
            .tensor_digest(index)
            .ok_or_else(|| refusal(format!("the reader has no digest of {}", tensor.name)))?;
        spans.push(VisionSourceSpan {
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

/// **The model snapshot of a vision tower file**: the whole file's identity and length, the
/// profile and every word of the vision block, under `model-snapshot`/1.
fn snapshot_hash(
    admitted: &AdmittedSourceDescriptor,
    profile: &ResidentProfile,
    vision: &VisionMetadata,
) -> ServingResult<ContentHash> {
    let mut hasher = Sha256::new();
    hasher.update(b"tentaforge/vision-model-snapshot/1\0");
    hasher.update(admitted.identity.digest());
    hasher.update(admitted.length.to_le_bytes());
    hasher.update(profile.name.as_bytes());
    hasher.update(profile.version.to_le_bytes());
    hasher.update(profile.body_hash.digest());
    for word in [
        vision.hidden,
        vision.heads,
        vision.feed_forward,
        vision.blocks,
        vision.channels,
        vision.patch_size,
        vision.position_side,
        vision.spatial_merge,
        vision.projection,
        vision.min_rows,
        vision.max_rows,
        vision.epsilon_bits,
        vision.rope_theta_bits,
    ]
    .into_iter()
    .chain(vision.image_mean_bits)
    .chain(vision.image_std_bits)
    {
        hasher.update(word.to_le_bytes());
    }
    content_hash("model-snapshot", hasher.finalize().into())
}

/// **The resident artifact of a read mmproj document**, its leaves read from `file` (the file the
/// reader admitted, read again at every source's span and checked against the reader's SHA-256 of
/// it, so a file changed underneath is refused).
///
/// # Errors
///
/// A document that is no tower this module names, a read that fails, or bytes that are not the ones
/// the reader admitted.
pub fn vision_artifact<F: Read + Seek>(
    document: &GgufDocument,
    file: &mut F,
    binding: &BindingSchemaExpectation,
) -> ServingResult<VisionArtifact> {
    if document.byte_order() != GgufByteOrder::Little {
        return Err(refusal("the mmproj file is not little-endian"));
    }
    let spans = source_spans(document)?;
    let nemochonk = is_nemochonk(document)?;
    let profile = if nemochonk {
        registered(NEMOCHONK_VISION_PROFILE_NAME, 1)?
    } else {
        // version 1 for a tower of BF16 matrices (its manifests and identities unchanged), version 2 as soon as one is F16 or Q8_0
        vision_profile_version(
            if spans
                .iter()
                .any(|span| matches!(span.encoding, VISION_HALF_ENCODING | VISION_Q8_ENCODING))
            {
                2
            } else {
                1
            },
        )?
    };
    let admitted = AdmittedSourceDescriptor {
        identity: content_hash("gguf-artifact", document.digest())?,
        length: document.file_len(),
    };
    let vision = vision_metadata(document)?;
    let snapshot = snapshot_hash(&admitted, profile, &vision)?;
    let metadata = if nemochonk {
        nemochonk_vision_resident_metadata(vision, snapshot.clone(), &admitted.identity, &spans)
    } else {
        vision_resident_metadata(vision, snapshot.clone(), &admitted.identity, &spans)
    }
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
    let manifest = vision_manifest(&metadata, &metadata_bytes, profile, binding, leaves)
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
    Ok(VisionArtifact {
        admitted,
        metadata,
        metadata_bytes,
        manifest,
    })
}

impl VisionArtifact {
    /// **Every chunk of the model-load words, in the order they are written**: the metadata, the
    /// constants span, then each `BF16` plane in windows that start at a leaf, each with the hash
    /// the receiver checks it against. `file` is the mmproj file the artifact was made from.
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
    /// the metadata carries, and the artifact's own snapshot hash; the three pins are the
    /// artifact's identity under their own domains.
    ///
    /// # Errors
    ///
    /// A refusal when a hash or the profile reference cannot be represented.
    pub fn load_snapshot(&self) -> ServingResult<tenta_device::plugin::repr::ModelSnapshotRepr> {
        resident_load_snapshot(
            SUBJECT,
            &self.admitted,
            &self.metadata,
            registered(self.profile(), self.manifest.profile.version)?,
            // a tower answers no pick
            &[],
        )
    }

    /// **What an executor over this artifact is pinned to** (TF-P02-136): its snapshot digest
    /// under three domains and the window its shape declares (the most patches of one image), as
    /// a Whisper artifact's executor is pinned.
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

    /// The name of the profile it is loaded under.
    #[must_use]
    pub fn profile(&self) -> &str {
        &self.manifest.profile.name
    }

    /// The vision block the artifact carries.
    ///
    /// # Errors
    ///
    /// Never for an artifact [`vision_artifact`] built.
    pub fn vision(&self) -> ServingResult<&VisionMetadata> {
        self.metadata
            .vision
            .as_ref()
            .ok_or_else(|| refusal("the artifact carries no vision block"))
    }
}

/// **The resident artifact of the mmproj GGUF at `path`, and the bytes its sources lie in**: the
/// GGUF reader's admission, then [`vision_artifact`] under the `decode-v1` binding.
///
/// # Errors
///
/// A file the reader does not admit, or any refusal of [`vision_artifact`].
pub fn vision_artifact_from_path(
    path: &std::path::Path,
) -> ServingResult<(VisionArtifact, Vec<u8>)> {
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
    let artifact = vision_artifact(ready.document(), &mut file, &binding)?;
    let bytes = std::fs::read(path).map_err(|e| refusal(e.to_string()))?;
    Ok((artifact, bytes))
}

#[cfg(test)]
mod tests;
