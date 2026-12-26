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
//! profile keeps unchanged, and finalizes the manifest. A backend whose engine runs the profile admits it at its load
//! (the Apple GPU's dense engine, ADR-0016 amendment of 2026-12-02, slice 7); every other refuses it by name.

use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, SchemaId};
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
        SchemaId::of_source(domain).map_err(|error| refusal(error.to_string()))?,
        digest,
    ))
}

/// The registered `gemma4-text` profile, version 3.
///
/// # Errors
///
/// When the registry does not hold it.
pub fn gemma4_profile() -> ServingResult<&'static ResidentProfile> {
    resident_profiles()
        .map_err(|error| refusal(error.to_string()))?
        .iter()
        .find(|profile| profile.name == GEMMA4_TEXT_PROFILE_NAME && profile.version == 4)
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

/// **A count the file states a layer, or once for every layer** (`feed_forward_length`: a width a layer on E2B, one on
/// E4B; `attention.head_count_kv`: one on E2B and E4B, a count a layer on the 12B and 31B).
fn per_layer_counts(document: &GgufDocument, suffix: &str, layers: u32) -> ServingResult<Vec<u32>> {
    let counts: Vec<u32> = match document.array(&key(suffix)) {
        Some(MetadataArray::Uint32(counts)) => counts.clone(),
        Some(MetadataArray::Int32(counts)) => counts
            .iter()
            .map(|count| u32::try_from(*count))
            .collect::<Result<_, _>>()
            .map_err(|_| refusal(format!("a {} entry is negative", key(suffix))))?,
        Some(_) => {
            return Err(refusal(format!(
                "{} is not an array of counts",
                key(suffix)
            )));
        }
        None => vec![count(document, suffix)?; layers as usize],
    };
    if counts.len() != layers as usize {
        return Err(refusal(format!("{} is not one entry a block", key(suffix))));
    }
    Ok(counts)
}

/// **The Gemma 4 text block a file declares**: its constants from the `gemma4.*` keys, the word table's rows as the
/// vocabulary, and the per-layer table derived from `attention.sliding_window_pattern`, `attention.shared_kv_layers`,
/// `feed_forward_length` and `attention.head_count_kv` (each a count a layer, or one count every layer's), the two key
/// widths and the tensors (`tenta_execution_artifact::gemma4_layer_table`): an owning layer with no `attn_v` reads its
/// values from its keys, and a shared layer takes its producer's road. Another architecture, value widths unequal to
/// the key widths, or keys that disagree with each other are refused by name.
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
    let feed_forward = per_layer_counts(document, "feed_forward_length", layers)?;
    let kv_heads = per_layer_counts(document, "attention.head_count_kv", layers)?;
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
    let shared = count(document, "attention.shared_kv_layers")?;
    let owning = (layers as usize).saturating_sub(shared as usize);
    let has_tensor = |name: &str| document.tensors().iter().any(|tensor| tensor.name == name);
    // only a full layer may read its values from its keys; a sliding layer without `attn_v` is refused by the block
    let mut values_from_keys: Vec<bool> = (0..owning)
        .map(|layer| {
            sliding.get(layer) == Some(&false) && !has_tensor(&format!("blk.{layer}.attn_v.weight"))
        })
        .collect();
    for layer in owning..layers as usize {
        let producer = (0..owning)
            .rev()
            .find(|earlier| sliding.get(*earlier) == sliding.get(layer));
        let road = producer.and_then(|producer| values_from_keys.get(producer).copied());
        values_from_keys.push(road.unwrap_or(false));
    }
    let table = gemma4_layer_table(
        sliding,
        shared,
        (&feed_forward, &kv_heads, &values_from_keys),
        (sliding_width, full_width),
    )
    .map_err(|error| refusal(error.to_string()))?;
    let hidden = count(document, "embedding_length")?;
    let block = Gemma4Metadata {
        hidden,
        query_heads: count(document, "attention.head_count")?,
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
        // a safetensors release (profile version 2): its `BF16` vectors and sidecars, and its MLX affine code words
        QuantizationType::Bf16 => Some(tenta_execution_artifact::GEMMA4_BF16),
        QuantizationType::I32 => Some(tenta_core_types::encoding_code::MLX_AFFINE_SOURCE),
        // AMD's Quark release (profile version 3): its matrices as the door lays them, ggml `MXFP4` blocks
        QuantizationType::Mxfp4 => Some(tenta_core_types::encoding_code::MXFP4_SOURCE),
        // NVIDIA's ModelOpt release (profile version 4): its feed-forward matrices as the door lays them, ggml `NVFP4`
        // blocks, and their global and activation scales (`F32 [1]`)
        QuantizationType::Nvfp4 => Some(tenta_core_types::encoding_code::NVFP4_RESIDENT),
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
                "{} is stored as {:?}; gemma4-text keeps F32, BF16, F16, Q6_K, Q4_0, MXFP4, NVFP4 and MLX affine codes as stored",
                tensor.name, tensor.quantization
            ))
        })?;
        let digest = document
            .tensor_digest(index)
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
    /// The tokens the file's picks never answer (ABI 85), its own `tokenizer.ggml.suppress_tokens`.
    pub suppressed: Vec<u32>,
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
        identity: content_hash("gguf-artifact", document.digest())?,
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
    let suppressed =
        crate::whisper_artifact::document_suppressed(document, metadata.shape.vocabulary)?;
    Ok(Gemma4Resident {
        admitted,
        metadata,
        metadata_bytes,
        suppressed,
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
            &self.suppressed,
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

    #[test]
    fn only_the_gemma4_family_loads_as_gemma4_text() {
        for family in tenta_core_types::ModelFamily::ALL {
            assert_eq!(
                family == tenta_core_types::ModelFamily::Gemma4Text,
                crate::model::resident_profile_kind(family, &[])
                    == tenta_execution_artifact::ResidentProfileKind::Gemma4Text,
                "{family:?}"
            );
        }
        assert_eq!(encoding_of(QuantizationType::Q4_0), Some(108));
        assert_eq!(encoding_of(QuantizationType::Q6K), Some(4));
        assert_eq!(encoding_of(QuantizationType::F16), Some(2));
        assert_eq!(encoding_of(QuantizationType::F32), Some(0));
        assert_eq!(encoding_of(QuantizationType::Mxfp4), Some(180));
        assert_eq!(encoding_of(QuantizationType::Q8_0), None);
    }
}
