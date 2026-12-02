// =============================================================================
// File: gemma4_artifact.rs
// Description: Gemma 4's text decoder's resident metadata (ADR-0016 amendment of 2026-12-02) of Google's QAT GGUF: the Gemma 4 text block read from the file's keys, every tensor a source in the encoding the file stores it in, placed by `tenta-execution-artifact`.
// Example: let resident = gemma4_resident(document, &binding)?;
// =============================================================================

//! **What this is.** The host half of producing a Gemma 4 text file's resident layout through the one path. The
//! workspace's GGUF reader admits the file (its frozen identity, its metadata, every tensor's span and SHA-256). This
//! module reads the Gemma 4 text block from the `gemma4.*` keys (the per-layer table derived from the layer pattern and
//! the shared key/value count), names every tensor as a source in its own encoding, and lets `tenta-execution-artifact`
//! place them and encode the metadata. `ManifestProducer::produce_gemma4` cuts the leaves of the payloads, which the
//! profile keeps unchanged, and finalizes the manifest. No backend has the engine yet: each refuses the profile at its
//! load with [`tenta_execution_artifact::GEMMA4_TEXT_ENGINE_NOT_LANDED`].

use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, FrozenModelProfile, SchemaId};
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, GEMMA4_ARCHITECTURE, GEMMA4_F16,
    GEMMA4_F32, GEMMA4_Q4_0, GEMMA4_Q6_K, GEMMA4_TEXT_PROFILE_NAME, Gemma4Metadata,
    Gemma4SourceSpan, ResidentMetadata, ResidentMetadataContext, ResidentProfile,
    gemma4_embedding_scale_bits, gemma4_layer_table, gemma4_resident_metadata, resident_profiles,
};
use tenta_model_formats::{
    GgufByteOrder, GgufDocument, MetadataArray, MetadataValue, QuantizationType,
};

use crate::error::{ServingRefusal, ServingResult};

/// The subject a Gemma 4 text artifact's refusals name.
const SUBJECT: &str = "Gemma 4 text artifact";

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

/// **Whether `profile` is a Gemma 4 text file** (its resident profile is `gemma4-text`, kind 16).
#[must_use]
pub const fn is_gemma4_text(profile: FrozenModelProfile) -> bool {
    profile.is_gemma4_text()
}

/// **Whether `shape` is a Gemma 4 text model's** (one of `tenta_execution_artifact::gemma4_text_shapes`, exactly): the
/// host's tables that answer Gemma 4 by name on a road a backend's engine does not take for it yet read this.
#[must_use]
pub fn is_gemma4_text_shape(shape: &tenta_device::plugin::repr::ModelShapeRepr) -> bool {
    tenta_execution_artifact::gemma4_text_shapes()
        .is_ok_and(|shapes| shapes.iter().any(|(known, _)| shape.is_exactly(known)))
}

/// **Why a sampled Gemma 4 request is refused today** (decision 8 of the ADR-0016 amendment of 2026-12-02): the
/// soft-cap `30·tanh(z/30)` belongs in the one sampled pick definition, and no definition carries it yet, so a draw
/// from the raw head would answer another distribution. The greedy pick is the same under the cap and is served. The
/// file's own `general.sampling.*` defaults are sampled ones and are kept: a request that names nothing is refused too.
pub const GEMMA4_SAMPLED_NOT_LANDED: &str = "a Gemma 4 text model's sampled draw needs its final soft-cap in the \
     sampled pick definition (ADR-0016 amendment of 2026-12-02, decision 8, slice 8), which has not landed; the file \
     declares sampled defaults (temperature 1.0, top_k 64, top_p 0.95), so a request that names no sampling draws \
     and is refused: a request with temperature 0 is served greedily";

/// **Admits a request's draw for a Gemma 4 text model**: the greedy program only ([`crate::OrderedSampling::is_greedy`]);
/// a sampled one is refused by name ([`GEMMA4_SAMPLED_NOT_LANDED`]) before its flow opens.
///
/// # Errors
///
/// A request that installs a sampled program.
pub fn gemma4_admits_draw(
    parameters: &tenta_request_runtime::intake::GenerationParameters,
) -> ServingResult<()> {
    if crate::OrderedSampling::is_greedy(parameters) {
        Ok(())
    } else {
        Err(ServingRefusal::ExecutorRefused {
            subject: "a sampled request",
            reason: GEMMA4_SAMPLED_NOT_LANDED.to_owned(),
        })
    }
}

/// The registered `gemma4-text` profile, version 1.
///
/// # Errors
///
/// When the registry does not hold it.
pub fn gemma4_profile() -> ServingResult<&'static ResidentProfile> {
    resident_profiles()
        .map_err(|error| refusal(error.to_string()))?
        .iter()
        .find(|profile| profile.name == GEMMA4_TEXT_PROFILE_NAME && profile.version == 1)
        .ok_or_else(|| refusal("the gemma4-text profile is not registered"))
}

fn key(suffix: &str) -> String {
    format!("{GEMMA4_ARCHITECTURE}.{suffix}")
}

fn count(document: &GgufDocument, suffix: &str) -> ServingResult<u32> {
    let key = key(suffix);
    match document.metadata(&key) {
        Some(MetadataValue::Unsigned(value)) => {
            u32::try_from(*value).map_err(|_| refusal(format!("{key} does not fit 32 bits")))
        }
        Some(_) => Err(refusal(format!("{key} is not an unsigned integer"))),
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

/// **The Gemma 4 text block a file declares**: its constants from the `gemma4.*` keys, the word table's rows as the
/// vocabulary, and the per-layer table derived from `attention.sliding_window_pattern`, `attention.shared_kv_layers`,
/// `feed_forward_length` and the two key widths (`tenta_execution_artifact::gemma4_layer_table`). Another architecture,
/// value widths unequal to the key widths, or keys that disagree with each other are refused by name.
///
/// # Errors
///
/// A key that is missing or of another type, or a block the profile does not admit.
pub fn gemma4_block(document: &GgufDocument) -> ServingResult<Gemma4Metadata> {
    match document.metadata("general.architecture") {
        Some(MetadataValue::String(value)) if value == GEMMA4_ARCHITECTURE => {}
        _ => return Err(refusal("general.architecture is not gemma4")),
    }
    let layers = count(document, "block_count")?;
    let Some(MetadataArray::Bool(sliding)) =
        document.array(&key("attention.sliding_window_pattern"))
    else {
        return Err(refusal(
            "gemma4.attention.sliding_window_pattern is not an array of booleans",
        ));
    };
    let feed_forward: Vec<u32> = match document.array(&key("feed_forward_length")) {
        Some(MetadataArray::Uint32(widths)) => widths.clone(),
        Some(MetadataArray::Int32(widths)) => widths
            .iter()
            .map(|width| u32::try_from(*width))
            .collect::<Result<_, _>>()
            .map_err(|_| refusal("a gemma4.feed_forward_length entry is negative"))?,
        _ => {
            return Err(refusal(
                "gemma4.feed_forward_length is not an array of widths",
            ));
        }
    };
    if sliding.len() != layers as usize {
        return Err(refusal(
            "gemma4.attention.sliding_window_pattern is not one entry a block",
        ));
    }
    let sliding_width = count(document, "attention.key_length_swa")?;
    let full_width = count(document, "attention.key_length")?;
    if count(document, "attention.value_length_swa")? != sliding_width
        || count(document, "attention.value_length")? != full_width
    {
        return Err(refusal(
            "a Gemma 4 value width is not its key width; the profile reads one head width a kind",
        ));
    }
    let table = gemma4_layer_table(
        sliding,
        count(document, "attention.shared_kv_layers")?,
        &feed_forward,
        (sliding_width, full_width),
    )
    .map_err(|error| refusal(error.to_string()))?;
    let hidden = count(document, "embedding_length")?;
    let block = Gemma4Metadata {
        hidden,
        query_heads: count(document, "attention.head_count")?,
        kv_heads: count(document, "attention.head_count_kv")?,
        vocabulary: rows_of(document, "token_embd.weight")?,
        context: count(document, "context_length")?,
        sliding_window: count(document, "attention.sliding_window")?,
        per_layer_input: count(document, "embedding_length_per_layer_input")?,
        sliding_rope_base_bits: float_bits(document, "rope.freq_base_swa")?,
        full_rope_base_bits: float_bits(document, "rope.freq_base")?,
        soft_cap_bits: float_bits(document, "final_logit_softcapping")?,
        embedding_scale_bits: gemma4_embedding_scale_bits(hidden),
        epsilon_bits: float_bits(document, "attention.layer_norm_rms_epsilon")?,
        layers: table,
    };
    block.admit().map_err(|error| refusal(error.to_string()))?;
    Ok(block)
}

/// The profile's code of a tensor type the file stores, where the profile keeps it.
const fn encoding_of(quantization: QuantizationType) -> Option<u32> {
    match quantization {
        QuantizationType::F32 => Some(GEMMA4_F32),
        QuantizationType::F16 => Some(GEMMA4_F16),
        QuantizationType::Q6K => Some(GEMMA4_Q6_K),
        QuantizationType::Q4_0 => Some(GEMMA4_Q4_0),
        _ => None,
    }
}

/// **Every tensor the file holds**, as the profile names them: its own name, its span, its dimensions (GGUF order), its
/// encoding and the reader's SHA-256 of its payload. A tensor in a type the profile does not keep is refused by name.
///
/// # Errors
///
/// A tensor of another type, or a span past the file.
pub fn gemma4_source_spans(document: &GgufDocument) -> ServingResult<Vec<Gemma4SourceSpan>> {
    let mut spans = Vec::with_capacity(document.tensors().len());
    for (index, tensor) in document.tensors().iter().enumerate() {
        let encoding = encoding_of(tensor.quantization).ok_or_else(|| {
            refusal(format!(
                "{} is stored as {:?}; gemma4-text keeps F32, F16, Q6_K and Q4_0 as stored",
                tensor.name, tensor.quantization
            ))
        })?;
        let digest = document
            .tensor_sha256(index)
            .ok_or_else(|| refusal(format!("the reader has no digest of {}", tensor.name)))?;
        spans.push(Gemma4SourceSpan {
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

/// **The model snapshot of a Gemma 4 text file**: the whole file's identity and length, the profile and every word of
/// the block, under `model-snapshot`/1.
fn snapshot_hash(
    admitted: &AdmittedSourceDescriptor,
    profile: &ResidentProfile,
    block: &Gemma4Metadata,
) -> ServingResult<ContentHash> {
    let mut hasher = Sha256::new();
    hasher.update(b"tentaforge/gemma4-text-model-snapshot/1\0");
    hasher.update(admitted.identity.digest());
    hasher.update(admitted.length.to_le_bytes());
    hasher.update(profile.name.as_bytes());
    hasher.update(profile.version.to_le_bytes());
    hasher.update(profile.body_hash.digest());
    hasher.update(block.to_bytes());
    content_hash("model-snapshot", hasher.finalize().into())
}

/// **A Gemma 4 text file's resident metadata**: the admitted source, the metadata (every source placed) and its encoded
/// section, which has passed the codec's own checks under the binding it was encoded for.
#[derive(Clone, Debug, PartialEq)]
pub struct Gemma4Resident {
    pub admitted: AdmittedSourceDescriptor,
    pub metadata: ResidentMetadata,
    pub metadata_bytes: Vec<u8>,
}

/// **The resident metadata of a read Gemma 4 text document** under `binding` (the `decode-v1` schema;
/// `ManifestProducer::decoder_binding_schema`).
///
/// # Errors
///
/// A document that is not a Gemma 4 text file the profile admits.
pub fn gemma4_resident(
    document: &GgufDocument,
    binding: &BindingSchemaExpectation,
) -> ServingResult<Gemma4Resident> {
    if document.byte_order() != GgufByteOrder::Little {
        return Err(refusal("the file is not little-endian"));
    }
    let profile = gemma4_profile()?;
    let block = gemma4_block(document)?;
    let spans = gemma4_source_spans(document)?;
    let admitted = AdmittedSourceDescriptor {
        identity: content_hash("gguf-artifact", document.sha256())?,
        length: document.file_len(),
    };
    let snapshot = snapshot_hash(&admitted, profile, &block)?;
    let metadata = gemma4_resident_metadata(block, snapshot.clone(), &admitted.identity, &spans)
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
    Ok(Gemma4Resident {
        admitted,
        metadata,
        metadata_bytes,
    })
}

impl Gemma4Resident {
    /// **The snapshot a load of this artifact begins with**: the admitted source, the `gemma4-text` profile, the shape
    /// the metadata carries and the metadata's own snapshot hash.
    ///
    /// # Errors
    ///
    /// A refusal when a hash or the profile reference cannot be represented.
    pub fn load_snapshot(&self) -> ServingResult<tenta_device::plugin::repr::ModelSnapshotRepr> {
        crate::whisper_artifact::resident_load_snapshot(
            SUBJECT,
            &self.admitted,
            &self.metadata,
            gemma4_profile()?,
        )
    }
}

/// **The Gemma 4 text metadata of an admitted file** under `binding` ([`gemma4_resident`] over the document admission
/// read).
///
/// # Errors
///
/// What [`gemma4_resident`] refuses.
pub fn gemma4_resident_of(
    model: &crate::model::AdmittedModel,
    binding: &BindingSchemaExpectation,
) -> ServingResult<Gemma4Resident> {
    gemma4_resident(model.source().document(), binding)
}

/// **The snapshot a Gemma 4 text load begins with**, for an admitted file: [`Gemma4Resident`]'s under the `decode-v1`
/// binding, the snapshot the manifest `ManifestProducer::produce_gemma4` writes names.
///
/// # Errors
///
/// What [`gemma4_resident`] refuses, or the binding schema.
pub fn gemma4_load_snapshot(
    model: &crate::model::AdmittedModel,
) -> ServingResult<tenta_device::plugin::repr::ModelSnapshotRepr> {
    let schema = crate::producer::ManifestProducer::decoder_binding_schema()?;
    let expected = BindingSchemaExpectation {
        id: schema.id().as_str().to_owned(),
        version: schema.version().get(),
        hash: schema.canonical_hash().clone(),
    };
    gemma4_resident_of(model, &expected)?.load_snapshot()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parameters(
        temperature: f32,
        top_k: u32,
    ) -> tenta_request_runtime::intake::GenerationParameters {
        tenta_request_runtime::intake::GenerationParameters {
            max_tokens: 8,
            temperature,
            top_p: 1.0,
            top_k,
            stop: Vec::new(),
            stop_tokens: Vec::new(),
            seed: 7,
            max_time_seconds: None,
            response_format: tenta_request_runtime::intake::ResponseFormat::Text,
        }
    }

    /// **A Gemma 4 text model answers greedy requests and refuses sampled ones by name** (decision 8 not landed):
    /// temperature 0, `top_k` 1 and the identity pair are greedy; a temperature of 0.7 is refused with the sentence.
    ///
    /// **Mutation caught:** the check answering `Ok` for every request (a raw-head draw served).
    #[test]
    fn a_gemma4_text_model_refuses_a_sampled_request_by_name() {
        for greedy in [parameters(0.0, 0), parameters(0.7, 1), parameters(1.0, 0)] {
            assert_eq!(gemma4_admits_draw(&greedy), Ok(()));
        }
        let refusal = gemma4_admits_draw(&parameters(0.7, 0)).expect_err("a sampled request");
        assert!(
            refusal.to_string().contains(GEMMA4_SAMPLED_NOT_LANDED),
            "{refusal}"
        );
    }

    #[test]
    fn only_gemma4_e2b_is_a_gemma4_text_file() {
        for profile in FrozenModelProfile::ALL {
            assert_eq!(
                is_gemma4_text(profile),
                profile == FrozenModelProfile::Gemma4E2bQatQ4_0,
                "{profile:?}"
            );
            assert_eq!(
                is_gemma4_text(profile),
                crate::model::resident_profile_kind(profile)
                    == tenta_execution_artifact::ResidentProfileKind::Gemma4Text
            );
        }
        assert_eq!(encoding_of(QuantizationType::Q4_0), Some(108));
        assert_eq!(encoding_of(QuantizationType::Q6K), Some(4));
        assert_eq!(encoding_of(QuantizationType::F16), Some(2));
        assert_eq!(encoding_of(QuantizationType::F32), Some(0));
        assert_eq!(encoding_of(QuantizationType::Q8_0), None);
    }
}
