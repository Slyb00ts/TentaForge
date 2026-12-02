// =============================================================================
// File: post_norm_artifact.rs
// Description: The post-norm cross-encoder's resident metadata (ADR-0043 amendment of 2026-12-01) of the converted Polish reranker GGUF: the post-norm block read from the file's keys, every tensor as an `F32` source, placed by `tenta-execution-artifact`.
// Example: let resident = post_norm_resident(document, &binding)?;
// =============================================================================

//! **What this is.** The host half of loading the post-norm encoder through the one path. The workspace's GGUF reader
//! admits the converted file (its frozen identity, its metadata, every tensor's span and SHA-256). This module reads the
//! post-norm block from the `roberta.*` keys and the tables' rows, names every tensor as a source, and lets
//! `tenta-execution-artifact` place them and encode the metadata. `ManifestProducer::produce_post_norm` cuts the leaves
//! of the payloads, which the profile copies unchanged, and finalizes the manifest. Only the frozen Polish reranker is
//! admitted here: a backend loads it where it lays out the first position (ABI 68), and the host's classifier reads
//! `cls.*` from the same file.

use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, FrozenModelProfile, SchemaId};
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, POST_NORM_ARCHITECTURE,
    POST_NORM_PROFILE_NAME, PostNormMetadata, PostNormSourceSpan, ResidentMetadata,
    ResidentMetadataContext, ResidentProfile, post_norm_resident_metadata, resident_profiles,
};
use tenta_model_formats::{GgufByteOrder, GgufDocument, MetadataValue, QuantizationType};

use crate::error::{ServingRefusal, ServingResult};

/// The subject a post-norm artifact's refusals name.
const SUBJECT: &str = "post-norm encoder artifact";

fn refusal(reason: impl Into<String>) -> ServingRefusal {
    ServingRefusal::ModelAdmissionRefused {
        subject: SUBJECT,
        reason: reason.into(),
    }
}

fn content_hash(domain: &str, digest: [u8; 32]) -> ServingResult<ContentHash> {
    Ok(ContentHash::new(
        SchemaId::new(domain, 1).map_err(|error| refusal(error.to_string()))?,
        digest,
    ))
}

/// **Whether `profile` is a post-norm encoder** (its resident profile is `post-norm-encoder`, kind 15).
#[must_use]
pub const fn is_post_norm(profile: FrozenModelProfile) -> bool {
    matches!(profile, FrozenModelProfile::PolishRerankerRobertaV3F32)
}

/// The registered `post-norm-encoder` profile, version 1.
///
/// # Errors
///
/// When the registry does not hold it.
pub fn post_norm_profile() -> ServingResult<&'static ResidentProfile> {
    resident_profiles()
        .map_err(|error| refusal(error.to_string()))?
        .iter()
        .find(|profile| profile.name == POST_NORM_PROFILE_NAME && profile.version == 1)
        .ok_or_else(|| refusal("the post-norm encoder profile is not registered"))
}

fn count(document: &GgufDocument, key: &str) -> ServingResult<u32> {
    match document.metadata(key) {
        Some(MetadataValue::Unsigned(value)) => {
            u32::try_from(*value).map_err(|_| refusal(format!("{key} does not fit 32 bits")))
        }
        Some(_) => Err(refusal(format!("{key} is not an unsigned integer"))),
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

/// **The post-norm block a converted file declares**: its geometry from the `roberta.*` keys, the word table's rows as
/// the vocabulary and the classifier's rows as its classes. Another architecture, or keys that disagree with the
/// tables, are refused by name.
///
/// # Errors
///
/// A key that is missing or of another type, or a geometry the profile does not admit.
pub fn post_norm_block(document: &GgufDocument) -> ServingResult<PostNormMetadata> {
    match document.metadata("general.architecture") {
        Some(MetadataValue::String(value)) if value == POST_NORM_ARCHITECTURE => {}
        _ => return Err(refusal("general.architecture is not roberta")),
    }
    let key = |suffix: &str| format!("{POST_NORM_ARCHITECTURE}.{suffix}");
    let epsilon = document
        .metadata(&key("attention.layer_norm_epsilon"))
        .and_then(MetadataValue::as_f64)
        .ok_or_else(|| refusal("roberta.attention.layer_norm_epsilon is not a float"))?
        as f32;
    let block = PostNormMetadata {
        hidden: count(document, &key("embedding_length"))?,
        heads: count(document, &key("attention.head_count"))?,
        feed_forward: count(document, &key("feed_forward_length"))?,
        layers: count(document, &key("block_count"))?,
        positions: count(document, &key("context_length"))?,
        vocabulary: rows_of(document, "token_embd.weight")?,
        epsilon_bits: epsilon.to_bits(),
        classes: rows_of(document, "cls.output.weight")?,
    };
    if rows_of(document, "position_embd.weight")? != block.positions {
        return Err(refusal(
            "the position table's rows are not roberta.context_length",
        ));
    }
    block.admit().map_err(|error| refusal(error.to_string()))?;
    Ok(block)
}

/// **Every tensor the file holds**, as the profile names them: its own name, its span, its dimensions (GGUF order) and
/// the reader's SHA-256 of its payload. A tensor in any type but `F32` is refused by name.
///
/// # Errors
///
/// A tensor of another type, or a span past the file.
pub fn post_norm_source_spans(document: &GgufDocument) -> ServingResult<Vec<PostNormSourceSpan>> {
    let mut spans = Vec::with_capacity(document.tensors().len());
    for (index, tensor) in document.tensors().iter().enumerate() {
        if tensor.quantization != QuantizationType::F32 {
            return Err(refusal(format!(
                "{} is stored as {:?}; post-norm-encoder keeps every tensor F32 as released",
                tensor.name, tensor.quantization
            )));
        }
        let digest = document
            .tensor_sha256(index)
            .ok_or_else(|| refusal(format!("the reader has no digest of {}", tensor.name)))?;
        spans.push(PostNormSourceSpan {
            name: tensor.name.clone(),
            offset: document
                .data_offset()
                .checked_add(tensor.relative_offset)
                .ok_or_else(|| refusal(format!("{} lies past the file", tensor.name)))?,
            length: tensor.byte_len,
            dimensions: tensor.dimensions.clone(),
            content_hash: content_hash("tentaforge-model-source", digest)?,
        });
    }
    Ok(spans)
}

/// **The model snapshot of a post-norm file**: the whole file's identity and length, the profile and every word of the
/// post-norm block, under `model-snapshot`/1.
fn snapshot_hash(
    admitted: &AdmittedSourceDescriptor,
    profile: &ResidentProfile,
    block: &PostNormMetadata,
) -> ServingResult<ContentHash> {
    let mut hasher = Sha256::new();
    hasher.update(b"tentaforge/post-norm-model-snapshot/1\0");
    hasher.update(admitted.identity.digest());
    hasher.update(admitted.length.to_le_bytes());
    hasher.update(profile.name.as_bytes());
    hasher.update(profile.version.to_le_bytes());
    hasher.update(profile.body_hash.digest());
    hasher.update(block.to_bytes());
    content_hash("model-snapshot", hasher.finalize().into())
}

/// **A post-norm file's resident metadata**: the admitted source, the metadata (every source placed) and its encoded
/// section, which has passed the codec's own checks under the binding it was encoded for.
#[derive(Clone, Debug, PartialEq)]
pub struct PostNormResident {
    pub admitted: AdmittedSourceDescriptor,
    pub metadata: ResidentMetadata,
    pub metadata_bytes: Vec<u8>,
}

/// **The resident metadata of a read post-norm document** under `binding` (the `decode-v1` schema every encoder load
/// names; `ManifestProducer::decoder_binding_schema`).
///
/// # Errors
///
/// A document that is not a post-norm encoder the profile admits.
pub fn post_norm_resident(
    document: &GgufDocument,
    binding: &BindingSchemaExpectation,
) -> ServingResult<PostNormResident> {
    if document.byte_order() != GgufByteOrder::Little {
        return Err(refusal("the file is not little-endian"));
    }
    let profile = post_norm_profile()?;
    let block = post_norm_block(document)?;
    let spans = post_norm_source_spans(document)?;
    let admitted = AdmittedSourceDescriptor {
        identity: content_hash("gguf-artifact", document.sha256())?,
        length: document.file_len(),
    };
    let snapshot = snapshot_hash(&admitted, profile, &block)?;
    let metadata = post_norm_resident_metadata(block, snapshot.clone(), &admitted.identity, &spans)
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
    Ok(PostNormResident {
        admitted,
        metadata,
        metadata_bytes,
    })
}

impl PostNormResident {
    /// **The snapshot a load of this artifact begins with**: the admitted source, the `post-norm-encoder` profile, the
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
            post_norm_profile()?,
        )
    }
}

/// **The post-norm metadata of an admitted file** under `binding` ([`post_norm_resident`] over the document admission
/// read).
///
/// # Errors
///
/// What [`post_norm_resident`] refuses.
pub fn post_norm_resident_of(
    model: &crate::model::AdmittedModel,
    binding: &BindingSchemaExpectation,
) -> ServingResult<PostNormResident> {
    post_norm_resident(model.source().document(), binding)
}

/// **The snapshot a post-norm load begins with**, for an admitted file: [`PostNormResident`]'s under the `decode-v1`
/// binding, the snapshot the manifest `ManifestProducer::produce_post_norm` writes names.
///
/// # Errors
///
/// What [`post_norm_resident`] refuses, or the binding schema.
pub fn post_norm_load_snapshot(
    model: &crate::model::AdmittedModel,
) -> ServingResult<tenta_device::plugin::repr::ModelSnapshotRepr> {
    let schema = crate::producer::ManifestProducer::decoder_binding_schema()?;
    let expected = BindingSchemaExpectation {
        id: schema.id().as_str().to_owned(),
        version: schema.version().get(),
        hash: schema.canonical_hash().clone(),
    };
    post_norm_resident_of(model, &expected)?.load_snapshot()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::producer::ManifestProducer;

    #[test]
    fn only_the_polish_reranker_is_a_post_norm_encoder() {
        for profile in FrozenModelProfile::ALL {
            assert_eq!(
                is_post_norm(profile),
                profile == FrozenModelProfile::PolishRerankerRobertaV3F32,
                "{profile:?}"
            );
            assert_eq!(
                is_post_norm(profile),
                crate::model::resident_profile_kind(profile)
                    == Some(tenta_execution_artifact::ResidentProfileKind::PostNormEncoder)
            );
        }
    }

    /// **The converted reranker on disk reads into post-norm metadata** (ignored: it needs the 1.77 GB file and hashes
    /// all of it). Every tensor is a source, the sources' bytes are the hand count of the block's shapes
    /// (442,888,193 values), the weights arena holds every matrix on its 256-byte boundary, and the block is the
    /// release's geometry.
    #[test]
    #[ignore = "reads the converted Polish reranker from <test models>"]
    fn the_converted_reranker_reads_into_post_norm_metadata() {
        let path = tenta_test_models::path("bench/polish-reranker-roberta-v3-f32.gguf");
        let mut read = tenta_model_formats::GgufReadConstruction::<std::io::Empty>::holding(
            tenta_model_formats::GgufReadInput::Path {
                path: path.to_owned().into(),
            },
            tenta_model_formats::GgufLimits::default(),
        );
        GgufDocument::read(&mut read, None).expect("the reader admits the file");
        let tenta_model_formats::GgufReadOutcome::Ready(ready) = read.into_ready() else {
            panic!("the reader did not complete");
        };
        let document = ready.document();
        let schema = ManifestProducer::decoder_binding_schema().expect("schema");
        let binding = BindingSchemaExpectation {
            id: schema.id().as_str().to_owned(),
            version: schema.version().get(),
            hash: schema.canonical_hash().clone(),
        };
        let resident = post_norm_resident(document, &binding).expect("post-norm metadata");
        let block = resident.metadata.post_norm.clone().expect("the block");
        assert_eq!(
            (block.hidden, block.heads, block.feed_forward, block.layers),
            (1024, 16, 4096, 24)
        );
        assert_eq!(
            (block.positions, block.vocabulary, block.classes),
            (8192, 128_064, 1)
        );
        assert_eq!(f32::from_bits(block.epsilon_bits), 1e-5);
        let sources = &resident.metadata.sources;
        assert_eq!(sources.len(), 392);
        let total: u64 = sources.iter().map(|source| source.source_byte_length).sum();
        assert_eq!(total, 442_888_193 * 4);
        assert!(
            resident
                .load_snapshot()
                .is_ok_and(|snapshot| snapshot.shape.hidden == 1024)
        );
    }
}
