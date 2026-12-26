// =============================================================================
// File: muse_glimmer_artifact.rs
// Description: Muse Glimmer's text decoder's resident metadata (ADR-0016 amendment of 2026-12-19) of a GGUF release: the Muse Glimmer text block read from the file's keys, every tensor a source in the encoding the file stores it in, placed by `tenta-execution-artifact`.
// Example: let resident = muse_glimmer_resident(document, &binding)?;
// =============================================================================

//! **What this is.** The host half of producing a Muse Glimmer text file's resident layout through the one path. The
//! workspace's GGUF reader admits the file (its frozen identity, its metadata, every tensor's span and SHA-256). This
//! module reads the Muse Glimmer text block from the `muse-glimmer.*` keys (the per-layer table derived from the
//! sliding-window pattern), names every tensor as a source in its own encoding, and lets `tenta-execution-artifact` place
//! them and encode the metadata. `ManifestProducer::produce_muse_glimmer` cuts the leaves of the payloads, which the
//! profile keeps unchanged, and finalizes the manifest. No backend runs the profile yet: each refuses it by name.

use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, MUSE_GLIMMER_ARCHITECTURE,
    MUSE_GLIMMER_F32, MUSE_GLIMMER_PAIRS_INTERLEAVED, MUSE_GLIMMER_POST_NORM_EPSILON,
    MUSE_GLIMMER_Q4_K, MUSE_GLIMMER_TEXT_PROFILE_NAME, MuseGlimmerMetadata, MuseGlimmerSourceSpan,
    ResidentMetadata, ResidentMetadataContext, ResidentProfile, muse_glimmer_layer_table,
    muse_glimmer_resident_metadata, resident_profiles,
};
use tenta_model_formats::{
    GgufByteOrder, GgufDocument, MetadataArray, MetadataValue, QuantizationType,
};

use crate::error::{ServingRefusal, ServingResult};

/// The subject a Muse Glimmer text artifact's refusals name.
const SUBJECT: &str = "Muse Glimmer text artifact";

fn refusal(reason: impl Into<String>) -> ServingRefusal {
    ServingRefusal::ModelAdmissionRefused {
        subject: SUBJECT,
        reason: reason.into(),
    }
}

fn content_hash(domain: &str, digest: [u8; 32]) -> ServingResult<ContentHash> {
    Ok(ContentHash::new(
        SchemaId::of_source(domain).map_err(|error| refusal(error.to_string()))?,
        digest,
    ))
}

/// The registered `muse-glimmer-text` profile, version 1.
///
/// # Errors
///
/// When the registry does not hold it.
pub fn muse_glimmer_profile() -> ServingResult<&'static ResidentProfile> {
    resident_profiles()
        .map_err(|error| refusal(error.to_string()))?
        .iter()
        .find(|profile| profile.name == MUSE_GLIMMER_TEXT_PROFILE_NAME && profile.version == 1)
        .ok_or_else(|| refusal("the muse-glimmer-text profile is not registered"))
}

fn key(suffix: &str) -> String {
    format!("{MUSE_GLIMMER_ARCHITECTURE}.{suffix}")
}

fn count(document: &GgufDocument, suffix: &str) -> ServingResult<u32> {
    let key = key(suffix);
    match document.metadata(&key) {
        Some(MetadataValue::Unsigned(value)) => {
            u32::try_from(*value).map_err(|_| refusal(format!("{key} does not fit 32 bits")))
        }
        Some(_) => Err(refusal(format!(
            "{key} is not one unsigned integer; muse-glimmer-text reads one figure every layer"
        ))),
        None => Err(refusal(format!("{key} is missing"))),
    }
}

/// A float key's `f32` bits, as the file stores a 32-bit float.
fn float_bits(document: &GgufDocument, suffix: &str) -> ServingResult<u32> {
    let key = key(suffix);
    match document.metadata(&key) {
        Some(MetadataValue::Float32Bits(bits)) => Ok(*bits),
        Some(MetadataValue::Float(value)) => Ok((*value as f32).to_bits()),
        Some(_) => Err(refusal(format!("{key} is not a float"))),
        None => Err(refusal(format!("{key} is missing"))),
    }
}

/// The rows of a two-dimensional tensor (its outer dimension, GGUF order).
fn rows_of(document: &GgufDocument, name: &str) -> ServingResult<u32> {
    let tensor = document
        .tensors()
        .iter()
        .find(|tensor| tensor.name == name)
        .ok_or_else(|| refusal(format!("the file has no {name}")))?;
    match tensor.dimensions.as_slice() {
        [_, rows] => u32::try_from(*rows).map_err(|_| refusal(format!("{name}'s rows"))),
        _ => Err(refusal(format!("{name} is not a matrix"))),
    }
}

/// **The Muse Glimmer text block a file declares**: its constants from the `muse-glimmer.*` keys (one rotary base, the
/// RMS epsilon, the soft cap, the head's multiplier), the word table's rows as the vocabulary (the untied head's must
/// agree), the per-layer table derived from `attention.sliding_window_pattern` (a sliding layer rotates, a full one does
/// not), the post-norms' epsilon the family's 1e-8 (the GGUF carries no key for it) and the rotary pairs interleaved (the
/// converter un-permutes a GGUF's q and k rows into ggml's order). Another architecture, a value width unequal to the key
/// width, a second rotary base or keys that disagree with each other are refused by name.
///
/// # Errors
///
/// A key that is missing or of another type, or a block the profile does not admit.
pub fn muse_glimmer_block(document: &GgufDocument) -> ServingResult<MuseGlimmerMetadata> {
    match document.metadata("general.architecture") {
        Some(MetadataValue::String(value)) if value == MUSE_GLIMMER_ARCHITECTURE => {}
        _ => return Err(refusal("general.architecture is not muse-glimmer")),
    }
    let layers = count(document, "block_count")?;
    let Some(MetadataArray::Bool(sliding)) =
        document.array(&key("attention.sliding_window_pattern"))
    else {
        return Err(refusal(
            "muse-glimmer.attention.sliding_window_pattern is not an array of booleans",
        ));
    };
    if sliding.len() != layers as usize {
        return Err(refusal(
            "muse-glimmer.attention.sliding_window_pattern is not one entry a block",
        ));
    }
    let head_width = count(document, "attention.key_length")?;
    if count(document, "attention.value_length")? != head_width {
        return Err(refusal(
            "a Muse Glimmer value width is not its key width; the profile reads one head width",
        ));
    }
    let rope_base_bits = float_bits(document, "rope.freq_base")?;
    if document.metadata(&key("rope.freq_base_swa")).is_some()
        && float_bits(document, "rope.freq_base_swa")? != rope_base_bits
    {
        return Err(refusal(
            "muse-glimmer.rope.freq_base_swa is a second rotary base; the sliding layers rotate by the one base",
        ));
    }
    let vocabulary = rows_of(document, "token_embd.weight")?;
    if rows_of(document, "output.weight")? != vocabulary {
        return Err(refusal("the untied head's rows are not the word table's"));
    }
    let block = MuseGlimmerMetadata {
        hidden: count(document, "embedding_length")?,
        query_heads: count(document, "attention.head_count")?,
        kv_heads: count(document, "attention.head_count_kv")?,
        head_width,
        feed_forward: count(document, "feed_forward_length")?,
        vocabulary,
        context: count(document, "context_length")?,
        sliding_window: count(document, "attention.sliding_window")?,
        rotary_pairs: MUSE_GLIMMER_PAIRS_INTERLEAVED,
        rope_base_bits,
        epsilon_bits: float_bits(document, "attention.layer_norm_rms_epsilon")?,
        post_epsilon_bits: MUSE_GLIMMER_POST_NORM_EPSILON.to_bits(),
        logit_scale_bits: float_bits(document, "logit_scale")?,
        soft_cap_bits: float_bits(document, "final_logit_softcapping")?,
        layers: muse_glimmer_layer_table(sliding),
    };
    block.admit().map_err(|error| refusal(error.to_string()))?;
    Ok(block)
}

/// The profile's code of a tensor type the file stores, where the profile keeps it.
const fn encoding_of(quantization: QuantizationType) -> Option<u32> {
    match quantization {
        QuantizationType::F32 => Some(MUSE_GLIMMER_F32),
        QuantizationType::Q4K => Some(MUSE_GLIMMER_Q4_K),
        _ => None,
    }
}

/// **Every tensor the file holds**, as the profile names them: its own name, its span, its dimensions (GGUF order), its
/// encoding and the reader's SHA-256 of its payload. A tensor in a type the profile does not keep is refused by name and
/// type.
///
/// # Errors
///
/// A tensor of another type, or a span past the file.
pub fn muse_glimmer_source_spans(
    document: &GgufDocument,
) -> ServingResult<Vec<MuseGlimmerSourceSpan>> {
    let mut spans = Vec::with_capacity(document.tensors().len());
    for (index, tensor) in document.tensors().iter().enumerate() {
        let encoding = encoding_of(tensor.quantization).ok_or_else(|| {
            refusal(format!(
                "{} is stored as {:?}; muse-glimmer-text keeps F32 and Q4_K as stored",
                tensor.name, tensor.quantization
            ))
        })?;
        let digest = document
            .tensor_digest(index)
            .ok_or_else(|| refusal(format!("the reader has no digest of {}", tensor.name)))?;
        spans.push(MuseGlimmerSourceSpan {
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

/// **The model snapshot of a Muse Glimmer text file**: the whole file's identity and length, the profile and every word
/// of the block, under `model-snapshot`/1.
fn snapshot_hash(
    admitted: &AdmittedSourceDescriptor,
    profile: &ResidentProfile,
    block: &MuseGlimmerMetadata,
) -> ServingResult<ContentHash> {
    let mut hasher = Sha256::new();
    hasher.update(b"tentaforge/muse-glimmer-text-model-snapshot/1\0");
    hasher.update(admitted.identity.digest());
    hasher.update(admitted.length.to_le_bytes());
    hasher.update(profile.name.as_bytes());
    hasher.update(profile.version.to_le_bytes());
    hasher.update(profile.body_hash.digest());
    hasher.update(block.to_bytes());
    content_hash("model-snapshot", hasher.finalize().into())
}

/// **A Muse Glimmer text file's resident metadata**: the admitted source, the metadata (every source placed) and its
/// encoded section, which has passed the codec's own checks under the binding it was encoded for.
#[derive(Clone, Debug, PartialEq)]
pub struct MuseGlimmerResident {
    pub admitted: AdmittedSourceDescriptor,
    pub metadata: ResidentMetadata,
    pub metadata_bytes: Vec<u8>,
    /// The tokens the file's picks never answer (ABI 85), its own `tokenizer.ggml.suppress_tokens`.
    pub suppressed: Vec<u32>,
}

/// **The resident metadata of a read Muse Glimmer text document** under `binding` (the `decode-v1` schema;
/// `ManifestProducer::decoder_binding_schema`).
///
/// # Errors
///
/// A document that is not a Muse Glimmer text file the profile admits.
pub fn muse_glimmer_resident(
    document: &GgufDocument,
    binding: &BindingSchemaExpectation,
) -> ServingResult<MuseGlimmerResident> {
    if document.byte_order() != GgufByteOrder::Little {
        return Err(refusal("the file is not little-endian"));
    }
    let profile = muse_glimmer_profile()?;
    let block = muse_glimmer_block(document)?;
    let spans = muse_glimmer_source_spans(document)?;
    let admitted = AdmittedSourceDescriptor {
        identity: content_hash("gguf-artifact", document.digest())?,
        length: document.file_len(),
    };
    let snapshot = snapshot_hash(&admitted, profile, &block)?;
    let metadata =
        muse_glimmer_resident_metadata(block, snapshot.clone(), &admitted.identity, &spans)
            .map_err(|error| refusal(error.to_string()))?;
    let metadata_bytes = metadata
        .encode(&ResidentMetadataContext {
            profile,
            manifest: None,
            admitted_source: &admitted,
            expected_model_snapshot: &snapshot,
            expected_binding_schema: binding,
        })
        .map_err(|error| refusal(error.to_string()))?;
    let suppressed =
        crate::whisper_artifact::document_suppressed(document, metadata.shape.vocabulary)?;
    Ok(MuseGlimmerResident {
        admitted,
        metadata,
        metadata_bytes,
        suppressed,
    })
}

impl MuseGlimmerResident {
    /// **The snapshot a load of this artifact begins with**: the admitted source, the `muse-glimmer-text` profile, the
    /// shape the metadata carries and the metadata's own snapshot hash.
    ///
    /// # Errors
    ///
    /// A refusal when a hash or the profile reference cannot be represented.
    pub fn load_snapshot(&self) -> ServingResult<tenta_device::plugin::repr::ModelSnapshotRepr> {
        crate::whisper_artifact::resident_load_snapshot(
            SUBJECT,
            &self.admitted,
            &self.metadata,
            muse_glimmer_profile()?,
            &self.suppressed,
        )
    }
}

/// **The Muse Glimmer text metadata of an admitted file** under `binding` ([`muse_glimmer_resident`] over the document
/// admission read).
///
/// # Errors
///
/// What [`muse_glimmer_resident`] refuses.
pub fn muse_glimmer_resident_of(
    model: &crate::model::AdmittedModel,
    binding: &BindingSchemaExpectation,
) -> ServingResult<MuseGlimmerResident> {
    muse_glimmer_resident(model.source().document(), binding)
}

/// **The snapshot a Muse Glimmer text load begins with**, for an admitted file: [`MuseGlimmerResident`]'s under the
/// `decode-v1` binding, the snapshot the manifest `ManifestProducer::produce_muse_glimmer` writes names.
///
/// # Errors
///
/// What [`muse_glimmer_resident`] refuses, or the binding schema.
pub fn muse_glimmer_load_snapshot(
    model: &crate::model::AdmittedModel,
) -> ServingResult<tenta_device::plugin::repr::ModelSnapshotRepr> {
    let schema = crate::producer::ManifestProducer::decoder_binding_schema()?;
    let expected = BindingSchemaExpectation {
        id: schema.id().as_str().to_owned(),
        version: schema.version().get(),
        hash: schema.canonical_hash().clone(),
    };
    muse_glimmer_resident_of(model, &expected)?.load_snapshot()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_muse_glimmer_family_loads_as_muse_glimmer_text() {
        for family in tenta_core_types::ModelFamily::ALL {
            assert_eq!(
                family == tenta_core_types::ModelFamily::MuseGlimmerText,
                crate::model::resident_profile_kind(family, &[])
                    == tenta_execution_artifact::ResidentProfileKind::MuseGlimmerText,
                "{family:?}"
            );
        }
        assert_eq!(encoding_of(QuantizationType::Q4K), Some(3));
        assert_eq!(encoding_of(QuantizationType::F32), Some(0));
        assert_eq!(encoding_of(QuantizationType::Q6K), None);
        assert_eq!(encoding_of(QuantizationType::Q4_0), None);
        assert_eq!(encoding_of(QuantizationType::Bf16), None);
    }

    /// The real file's header read (and every tensor hashed) by the workspace's GGUF reader, skipped by name where the
    /// machine lacks it.
    fn real_document() -> Option<GgufDocument> {
        let release =
            tenta_test_models::path("muse-glimmer/gguf/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf");
        let path = std::path::Path::new(&release);
        if !path.is_file() {
            eprintln!("skipped: {} is absent", path.display());
            return None;
        }
        let mut read = tenta_model_formats::GgufReadConstruction::<std::io::Empty>::holding(
            tenta_model_formats::GgufReadInput::Path {
                path: path.to_path_buf(),
            },
            tenta_model_formats::GgufLimits::default(),
        );
        GgufDocument::read(&mut read, None).expect("the reader admits the file");
        let tenta_model_formats::GgufReadOutcome::Ready(ready) = read.into_ready() else {
            panic!("the reader did not complete");
        };
        Some(ready.document().clone())
    }

    /// **Muse Glimmer 1.5 30B's `UD-Q4_K_XL` GGUF is the profile's artifact** (ADR-0016 amendment of 2026-12-19): the
    /// block read from its own keys is the closed 30B block (52 layers of 6,656, 32 query heads over 2 of 128,
    /// feed-forward 19,968, vocabulary 202,048, context 1,048,576, window 2,048, every fourth layer full, the rotary
    /// base 5e5, ε 1e-5 and the family's 1e-8, the head's 0.19611613 under a cap of 20, the pairs interleaved), its
    /// 731 tensors are the block's sources in their own encodings, and the metadata encodes under `decode-v1` with
    /// its 39 rings and 13 unrotated full layers.
    #[test]
    #[ignore = "reads Muse Glimmer 1.5 30B's UD-Q4_K_XL GGUF from the test models' directory (15.7 GB)"]
    fn the_30b_gguf_is_the_profiles_artifact() {
        let Some(document) = real_document() else {
            return;
        };
        let block = muse_glimmer_block(&document).expect("the block");
        assert_eq!(block, tenta_execution_artifact::muse_glimmer_30b_block());
        let schema =
            crate::producer::ManifestProducer::decoder_binding_schema().expect("decode-v1");
        let binding = BindingSchemaExpectation {
            id: schema.id().as_str().to_owned(),
            version: schema.version().get(),
            hash: schema.canonical_hash().clone(),
        };
        let resident = muse_glimmer_resident(&document, &binding).expect("the resident metadata");
        let metadata = &resident.metadata;
        assert_eq!(metadata.sources.len(), 731);
        let matrices = metadata
            .sources
            .iter()
            .filter(|source| source.source_encoding == MUSE_GLIMMER_Q4_K)
            .count();
        assert_eq!(matrices, 418);
        assert!(
            metadata
                .sources
                .iter()
                .all(|source| source.source_encoding == MUSE_GLIMMER_F32
                    || source.source_encoding == MUSE_GLIMMER_Q4_K)
        );
        let layout = metadata.shape.kv_layout.expect("the rings' layout");
        assert_eq!((layout.layers(), layout.owning_layers()), (52, 52));
        assert_eq!(
            (0..52).filter(|layer| layout.is_windowed(*layer)).count(),
            39
        );
        assert_eq!(
            (
                layout.windowed_kind().rotated_pairs,
                layout.windowed_kind().window,
                layout.full_kind().rotated_pairs,
                layout.full_kind().window,
            ),
            (64, Some(2048), 0, None)
        );
        assert_eq!(metadata.shape.rotary_dim, 128);
        let weights: u64 = metadata
            .sources
            .iter()
            .filter(|source| source.source_encoding == MUSE_GLIMMER_Q4_K)
            .map(|source| source.destination_length)
            .sum();
        let (arena, _) = tenta_execution_artifact::muse_glimmer_layout(metadata).expect("layout");
        assert_eq!(arena, weights);
        eprintln!(
            "muse-glimmer-text: {} sources, weights arena {arena} bytes, metadata {} bytes, {} suppressed",
            metadata.sources.len(),
            resident.metadata_bytes.len(),
            resident.suppressed.len()
        );
        resident.load_snapshot().expect("the load snapshot");
        // the producer's road: the admitted file's manifest, every source a tensor, decoded against its metadata
        let release =
            tenta_test_models::path("muse-glimmer/gguf/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf");
        let mut admission = crate::model::ModelAdmissionBody::prepare();
        assert!(
            crate::model::AdmittedModel::admit(&mut admission, std::path::Path::new(&release)),
            "admitted: {:?}",
            admission.refusal().map(|cause| cause.to_string())
        );
        let model = admission.model().expect("admitted Muse Glimmer");
        assert!(
            model
                .snapshot()
                .expect_err("one snapshot a model")
                .to_string()
                .contains("muse_glimmer_load_snapshot")
        );
        let produced =
            crate::producer::ManifestProducer::produce(model, &schema).expect("produced");
        let manifest = produced.manifest();
        assert_eq!(
            tenta_execution_artifact::ExecutionManifest::decode(
                &manifest.encode().expect("encoded")
            )
            .expect("decoded"),
            *manifest
        );
        assert_eq!(manifest.tensors.len(), 731);
        assert_eq!(manifest.schedule_class, 1);
        assert_eq!(produced.resident_metadata(), &resident.metadata);
        let load = muse_glimmer_load_snapshot(model).expect("load snapshot");
        assert_eq!(
            load.snapshot_hash,
            tenta_device::plugin::repr::ContentHashRepr::of(&manifest.model_snapshot_hash)
                .expect("a hash")
        );
    }
}
