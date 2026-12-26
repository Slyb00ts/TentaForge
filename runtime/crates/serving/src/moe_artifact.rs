// =============================================================================
// File: moe_artifact.rs
// Description: The routed-experts resident metadata (ADR-0016 amendment of 2026-11-05, ADR-0066) of a GGUF mixture-of-experts file: the routed block, every tensor as a source (the three-dimensional expert tensors under the rank-3 rule), placed by `tenta-execution-artifact`.
// Example: let resident = moe_resident(document, &binding)?;
// =============================================================================

//! **What this is, and what it is not yet.** The GGUF source side of slice S2 of the AMD MoE design
//! note: the workspace's one GGUF reader admits the file (its metadata, every tensor's span and
//! SHA-256); this module reads the shape and the routed block, names every tensor as a source
//! (an `_exps` tensor `[in, out, experts]` stays one source of `experts` planes) and lets
//! `tenta-execution-artifact` place and encode the metadata. Since slice S7
//! `ManifestProducer::produce_routed` transcodes the payloads (each expert tensor plane by plane
//! into the interleaved resident image) and finalizes the manifest over their leaves, which the AMD
//! routed engine loads through the words. Since slice S9 the host serves it where the backend
//! declares the routed engine ([`RoutedEngine`]; AMD) and refuses it by name on every other backend
//! ([`routed_admission`], owner decision of 2026-11-05, Q3).

use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, MOE_ARCHITECTURE, MoeMetadata,
    MoeSourceSpan, ResidentMetadata, ResidentMetadataContext, ResidentProfile,
    moe_resident_metadata, resident_profiles,
};
use tenta_model_formats::{GgufByteOrder, GgufDocument, MetadataValue, QuantizationType};

use crate::error::{ServingRefusal, ServingResult};

/// The profile every routed-experts file is placed under.
pub const MOE_PROFILE: &str = "routed-experts";

/// The subject a routed-experts artifact's refusals name.
const SUBJECT: &str = "routed-experts artifact";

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

/// **Whether a backend computes the routed-experts engine** (schedule class 4), as the host
/// declares it for the backend it opened (ADR-0066 amendment of 2026-11-05, Q3: the host refusal of
/// a routed profile stays per backend and is lifted only where the engine exists).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutedEngine {
    /// The backend runs class 4: a routed file is produced under `decode-routed` and loaded.
    Declared,
    /// The backend has no routed engine: a routed file is refused at the host, naming `backend`.
    Absent { backend: &'static str },
}

/// **The host's admission of a model of `family` on a backend whose routed engine is `engine`**: `Ok(true)` for a
/// family that routes experts on a backend that declares the engine, `Ok(false)` for every other family (whatever the
/// backend), and a refusal naming the backend for a routed family on a backend that declares none, before anything is
/// produced or loaded. The family is the file's own (ADR-0070), so every fine-tune of a routed base is routed.
///
/// # Errors
///
/// A routed family on a backend without the routed engine.
pub fn routed_admission(
    family: tenta_core_types::ModelFamily,
    engine: RoutedEngine,
) -> ServingResult<bool> {
    if !family.routes_experts() {
        return Ok(false);
    }
    match engine {
        RoutedEngine::Declared => Ok(true),
        RoutedEngine::Absent { backend } => Err(refusal(format!(
            "a {family:?} model is a mixture-of-experts model (resident profile routed-experts, schedule \
             class 4) and the {backend} backend has no routed-experts engine; it is served on the \
             amd backend (ADR-0066)"
        ))),
    }
}

/// **The snapshot a routed-experts load begins with**, for an admitted file: [`MoeResident`]'s
/// under the `decode-routed` binding, the snapshot the manifest
/// `ManifestProducer::produce_routed` writes names.
///
/// # Errors
///
/// What [`moe_resident`] refuses, or the binding schema.
pub fn routed_load_snapshot(
    model: &crate::model::AdmittedModel,
) -> ServingResult<tenta_device::plugin::repr::ModelSnapshotRepr> {
    let schema = crate::producer::ManifestProducer::routed_decoder_binding_schema()?;
    let expected = BindingSchemaExpectation {
        id: schema.id().as_str().to_owned(),
        version: schema.version().get(),
        hash: schema.canonical_hash().clone(),
    };
    moe_resident_of(model, &expected)?.load_snapshot()
}

/// The registered `routed-experts` profile, version 1.
///
/// # Errors
///
/// When the registry does not hold it.
pub fn moe_profile() -> ServingResult<&'static ResidentProfile> {
    resident_profiles()
        .map_err(|error| refusal(error.to_string()))?
        .iter()
        .find(|profile| profile.name == MOE_PROFILE && profile.version == 1)
        .ok_or_else(|| refusal("the routed-experts profile is not registered"))
}

/// **The routed block a file declares**: its counts from the shape the GGUF reader derives from the
/// `<arch>.expert_*` keys, and the router record of its architecture (the file carries no scoring
/// rule; ADR-0066 §2's table fixes OLMoE's). Only `olmoe` has a record in this version.
///
/// # Errors
///
/// Another architecture, a file whose shape declares no routed block, or counts that are not the
/// record's.
pub fn moe_block(
    document: &GgufDocument,
) -> ServingResult<(MoeMetadata, tenta_core_types::ModelShape)> {
    match document.metadata("general.architecture") {
        Some(MetadataValue::String(value)) if value == MOE_ARCHITECTURE => {}
        _ => return Err(refusal("general.architecture is not olmoe")),
    }
    let shape =
        tenta_model_formats::read_shape(document, tenta_core_types::ModelFamily::OlmoeRouted)
            .map_err(|error| refusal(format!("the file's shape: {error:?}")))?;
    let block = MoeMetadata::olmoe();
    if shape.moe != Some(block.moe_shape()) {
        return Err(refusal(
            "the file's expert counts are not OLMoE's router record",
        ));
    }
    block.admit().map_err(|error| refusal(error.to_string()))?;
    Ok((block, shape))
}

/// The source encoding of a GGUF tensor type this profile reads: `F32` (0), `Q4_K` (3), `Q6_K` (4).
fn source_encoding(quantization: QuantizationType) -> Option<u32> {
    match quantization {
        QuantizationType::F32 => Some(0),
        QuantizationType::Q4K => Some(3),
        QuantizationType::Q6K => Some(4),
        _ => None,
    }
}

/// **Every tensor the file holds**, as the profile names them: its own name, its span, its
/// dimensions (GGUF order: an expert tensor is `[in, out, experts]`), its encoding and the reader's
/// SHA-256 of its payload. A tensor in a type the profile does not read is refused by name.
///
/// # Errors
///
/// A tensor of another type, or a span past the file.
pub fn moe_source_spans(document: &GgufDocument) -> ServingResult<Vec<MoeSourceSpan>> {
    let mut spans = Vec::with_capacity(document.tensors().len());
    for (index, tensor) in document.tensors().iter().enumerate() {
        let encoding = source_encoding(tensor.quantization).ok_or_else(|| {
            refusal(format!(
                "{} is stored as {:?}; routed-experts keeps F32 tensors and Q4_K or Q6_K matrices",
                tensor.name, tensor.quantization
            ))
        })?;
        let digest = document
            .tensor_digest(index)
            .ok_or_else(|| refusal(format!("the reader has no digest of {}", tensor.name)))?;
        spans.push(MoeSourceSpan {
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

/// **The model snapshot of a routed-experts file**: the whole file's identity and length, the
/// profile and every word of the routed block, under `model-snapshot`/1.
fn snapshot_hash(
    admitted: &AdmittedSourceDescriptor,
    profile: &ResidentProfile,
    block: &MoeMetadata,
) -> ServingResult<ContentHash> {
    let mut hasher = Sha256::new();
    hasher.update(b"tentaforge/routed-model-snapshot/1\0");
    hasher.update(admitted.identity.digest());
    hasher.update(admitted.length.to_le_bytes());
    hasher.update(profile.name.as_bytes());
    hasher.update(profile.version.to_le_bytes());
    hasher.update(profile.body_hash.digest());
    hasher.update(block.to_bytes());
    content_hash("model-snapshot", hasher.finalize().into())
}

/// **A routed-experts file's resident metadata**: the admitted source, the metadata (every source
/// placed, the expert tensors by the rank-3 rule) and its encoded section, which has passed the
/// codec's own checks under the `decode-routed` binding.
#[derive(Clone, Debug, PartialEq)]
pub struct MoeResident {
    pub admitted: AdmittedSourceDescriptor,
    pub metadata: ResidentMetadata,
    pub metadata_bytes: Vec<u8>,
    /// The tokens the file's picks never answer (ABI 85), its own `tokenizer.ggml.suppress_tokens`.
    pub suppressed: Vec<u32>,
}

/// **The resident metadata of a read routed-experts document** under `binding` (the
/// `decode-routed` schema; `ManifestProducer::routed_decoder_binding_schema`).
///
/// # Errors
///
/// A document that is not a routed-experts model the profile admits.
pub fn moe_resident(
    document: &GgufDocument,
    binding: &BindingSchemaExpectation,
) -> ServingResult<MoeResident> {
    if document.byte_order() != GgufByteOrder::Little {
        return Err(refusal("the file is not little-endian"));
    }
    let profile = moe_profile()?;
    let (block, shape) = moe_block(document)?;
    let spans = moe_source_spans(document)?;
    let admitted = AdmittedSourceDescriptor {
        identity: content_hash("gguf-artifact", document.digest())?,
        length: document.file_len(),
    };
    let snapshot = snapshot_hash(&admitted, profile, &block)?;
    let metadata =
        moe_resident_metadata(block, shape, snapshot.clone(), &admitted.identity, &spans)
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
    Ok(MoeResident {
        admitted,
        metadata,
        metadata_bytes,
        suppressed,
    })
}

impl MoeResident {
    /// **The snapshot a load of this artifact begins with**: the admitted source, the
    /// `routed-experts` profile, the shape the metadata carries (its routed block included) and the
    /// metadata's own snapshot hash.
    ///
    /// # Errors
    ///
    /// A refusal when a hash or the profile reference cannot be represented.
    pub fn load_snapshot(&self) -> ServingResult<tenta_device::plugin::repr::ModelSnapshotRepr> {
        crate::whisper_artifact::resident_load_snapshot(
            SUBJECT,
            &self.admitted,
            &self.metadata,
            moe_profile()?,
            &self.suppressed,
        )
    }
}

/// **The routed-experts metadata of an admitted file** under `binding` ([`moe_resident`] over the
/// document admission read).
///
/// # Errors
///
/// What [`moe_resident`] refuses.
pub fn moe_resident_of(
    model: &crate::model::AdmittedModel,
    binding: &BindingSchemaExpectation,
) -> ServingResult<MoeResident> {
    moe_resident(model.source().document(), binding)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::producer::ManifestProducer;

    /// **The host refuses a routed family by name on each backend without the routed engine**
    /// (NVIDIA, CPU, Apple GPU; ADR-0066 amendment Q3) and admits it where the engine is declared;
    /// no other identity is touched by the rule. The Apple GPU's arm exists in a macOS build
    /// alone, so its name is checked here as well as by the composition root's test.
    #[test]
    fn a_routed_family_is_refused_by_name_on_a_backend_without_the_engine() {
        let olmoe = tenta_core_types::ModelFamily::OlmoeRouted;
        assert_eq!(routed_admission(olmoe, RoutedEngine::Declared), Ok(true));
        for backend in ["nvidia", "cpu", "apple-gpu"] {
            let refusal =
                routed_admission(olmoe, RoutedEngine::Absent { backend }).expect_err("refused");
            let text = refusal.to_string();
            assert!(
                text.contains(&format!(
                    "the {backend} backend has no routed-experts engine"
                )),
                "{text}"
            );
        }
        for family in tenta_core_types::ModelFamily::ALL {
            if family != olmoe {
                assert_eq!(
                    routed_admission(family, RoutedEngine::Absent { backend: "cpu" }),
                    Ok(false)
                );
            }
        }
    }

    /// **The OLMoE file on disk reads into routed-experts metadata** (ignored: it needs the 4.2 GB
    /// file and hashes all of it). Every tensor is a source, the 48 expert tensors are rank 3 with
    /// 64 planes each, the sources' bytes add up to the file's tensor total 4,211,730,432, the
    /// weights arena is that total less the constants (every plane a whole number of 256 bytes),
    /// and the `Q6_K` promotions are the header's: `attn_v` in layers 0, 1, 4, 8, 11, 13, 14, 15
    /// and `ffn_down_exps` in 0, 1, 4, 7, 10, 13, 14, 15.
    #[test]
    #[ignore = "reads the OLMoE GGUF from <test models> (TENTA_OLMOE_GGUF overrides)"]
    fn the_olmoe_file_reads_into_routed_experts_metadata() {
        let path = std::env::var("TENTA_OLMOE_GGUF").unwrap_or_else(|_| {
            tenta_test_models::path("olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf").to_owned()
        });
        let mut read = tenta_model_formats::GgufReadConstruction::<std::io::Empty>::holding(
            tenta_model_formats::GgufReadInput::Path { path: path.into() },
            tenta_model_formats::GgufLimits::default(),
        );
        GgufDocument::read(&mut read, None).expect("the reader admits the file");
        let tenta_model_formats::GgufReadOutcome::Ready(ready) = read.into_ready() else {
            panic!("the reader did not complete");
        };
        let document = ready.document();
        let schema = ManifestProducer::routed_decoder_binding_schema().expect("schema");
        let binding = BindingSchemaExpectation {
            id: schema.id().as_str().to_owned(),
            version: schema.version().get(),
            hash: schema.canonical_hash().clone(),
        };
        let resident = moe_resident(document, &binding).expect("routed-experts metadata");
        let sources = &resident.metadata.sources;
        assert_eq!(sources.len(), 195);
        let total: u64 = sources.iter().map(|source| source.source_byte_length).sum();
        assert_eq!(total, 4_211_730_432);
        let experts: Vec<_> = sources
            .iter()
            .filter(|source| source.name.contains("_exps."))
            .collect();
        assert_eq!(experts.len(), 48);
        assert!(
            experts
                .iter()
                .all(|source| source.source_dimensions.len() == 3
                    && source.source_dimensions[2] == 64)
        );
        let constants: u64 = sources
            .iter()
            .filter(|source| source.source_encoding == 0)
            .map(|source| source.destination_length)
            .sum();
        let (weights, _) =
            tenta_execution_artifact::moe_layout(&resident.metadata).expect("layout");
        assert_eq!(weights, total - constants);
        let promoted = |suffix: &str| -> Vec<u32> {
            (0..16)
                .filter(|layer| {
                    sources
                        .iter()
                        .find(|source| source.name == format!("blk.{layer}.{suffix}"))
                        .is_some_and(|source| source.source_encoding == 4)
                })
                .collect()
        };
        assert_eq!(promoted("attn_v.weight"), [0, 1, 4, 8, 11, 13, 14, 15]);
        assert_eq!(
            promoted("ffn_down_exps.weight"),
            [0, 1, 4, 7, 10, 13, 14, 15]
        );
    }
}
