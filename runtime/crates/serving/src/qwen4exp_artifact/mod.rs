// =============================================================================
// File: qwen4exp_artifact/mod.rs
// Description: A llama.cpp `qwen4exp` GGUF's resident metadata (profile `qwen4-exp` version 2, kind 14, ADR-0068 amendment of 2026-12-08): the shape and the n-gram hash read by the format crate's `read_qwen4exp`, every tensor but the n-gram table a source in the encoding the file stores it in, the table one GGUF tensor read in place, placed by `tenta-execution-artifact`.
// Example: let resident = qwen4exp_resident(document, &binding)?;
// =============================================================================

//! **What this is.** The host half of producing a plain llama.cpp `qwen4exp` file's resident layout through the one
//! path (Qwen4-35B-A3B's `Q4_K_M` first). The workspace's GGUF reader admits the file (its metadata, every tensor's span
//! and SHA-256) and recognises it by its own metadata (`general.architecture = qwen4exp`, ADR-0070). This module reads the
//! shape and the n-gram hash with `tenta_model_formats::read_qwen4exp` (the hash from the file's own buffers, never
//! recomputed), names every tensor but the table as a source in its own encoding (`F32`, `BF16`, `F16`, `Q4_K`, `Q6_K`,
//! `Q8_0`; any other refused by name), records the table (`per_layer_token_embd.weight`, `IQ4_NL` in the published files)
//! as one [`StreamTableTensor`] in its file's row encoding, and lets `tenta-execution-artifact` place the sources and
//! encode the metadata under `decode-routed-stream`. `ManifestProducer::produce_qwen4exp` cuts the leaves of the
//! payloads, which the profile keeps unchanged, and finalizes the manifest.
//!
//! **No backend admits it yet**: AMD, the CPU and the Apple GPU refuse the profile `qwen4-exp` by name at their load,
//! whatever its version, and NVIDIA has no engine for schedule class 5.
//!
//! **What is not read here.** The prediction block of the published release is a sidecar file
//! (`mtp-Qwen4-35B-A3B-Q8_0.gguf`); a sidecar is no model of its own (recognition refuses it), and no drafter catalogue
//! entry names it yet. The vision tower is out of this profile.

use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, ModelShape, SchemaId};
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, ROUTED_STREAM_PROFILE_NAME,
    ResidentMetadata, ResidentMetadataContext, ResidentProfile, STREAM_GGUF_BF16, STREAM_GGUF_F16,
    STREAM_GGUF_F32, STREAM_GGUF_Q4_K, STREAM_GGUF_Q6_K, STREAM_GGUF_Q8_0, STREAM_TABLE_TENSOR,
    StreamMetadata, StreamSourceSpan, StreamTable, StreamTableTensor, resident_profiles,
    stream_gguf_resident_metadata,
};
use tenta_model_formats::{GgufByteOrder, GgufDocument, QuantizationType, Qwen4ExpRole};
use tenta_ngram::RowEncoding;

use crate::error::{ServingRefusal, ServingResult};

/// The subject a `qwen4exp` artifact's refusals name.
const SUBJECT: &str = "qwen4exp artifact";

/// The profile version a llama.cpp `qwen4exp` file loads under (version 1 is Flash-Next's converted artifact).
pub const QWEN4EXP_GGUF_PROFILE_VERSION: u32 = 2;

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

/// The registered `qwen4-exp` profile, version 2.
///
/// # Errors
///
/// When the registry does not hold it.
pub fn qwen4exp_profile() -> ServingResult<&'static ResidentProfile> {
    resident_profiles()
        .map_err(|error| refusal(error.to_string()))?
        .iter()
        .find(|profile| {
            profile.name == ROUTED_STREAM_PROFILE_NAME
                && profile.version == QWEN4EXP_GGUF_PROFILE_VERSION
        })
        .ok_or_else(|| refusal("the qwen4-exp profile version 2 is not registered"))
}

/// The profile's code of a tensor type the file stores, where version 2 keeps it.
const fn encoding_of(quantization: QuantizationType) -> Option<u32> {
    match quantization {
        QuantizationType::F32 => Some(STREAM_GGUF_F32),
        QuantizationType::Bf16 => Some(STREAM_GGUF_BF16),
        QuantizationType::F16 => Some(STREAM_GGUF_F16),
        QuantizationType::Q4K => Some(STREAM_GGUF_Q4_K),
        QuantizationType::Q6K => Some(STREAM_GGUF_Q6_K),
        QuantizationType::Q8_0 => Some(STREAM_GGUF_Q8_0),
        _ => None,
    }
}

/// The n-gram table's row encoding of a tensor type, where `tenta-ngram` reads rows of it.
const fn row_encoding_of(quantization: QuantizationType) -> Option<RowEncoding> {
    match quantization {
        QuantizationType::Bf16 => Some(RowEncoding::Bf16),
        QuantizationType::F16 => Some(RowEncoding::F16),
        QuantizationType::F32 => Some(RowEncoding::F32),
        QuantizationType::Q4_0 => Some(RowEncoding::Q4_0),
        QuantizationType::Q5_1 => Some(RowEncoding::Q5_1),
        QuantizationType::Q8_0 => Some(RowEncoding::Q8_0),
        QuantizationType::Iq4Nl => Some(RowEncoding::Iq4Nl),
        _ => None,
    }
}

/// **A `qwen4exp` file's shape and stream block**: the reader's shape and hash, the table's buffers the file's own
/// (`StreamTable::of_hash` with no recorded derivation, one part), and the table tensor where it lies in the file, its
/// rows, its row bytes and the reader's SHA-256 of it.
///
/// # Errors
///
/// A file the reader refuses, a sidecar, a table in a row encoding no reader takes, or a block the codec refuses.
pub fn qwen4exp_block(document: &GgufDocument) -> ServingResult<(ModelShape, StreamMetadata)> {
    let model =
        tenta_model_formats::read_qwen4exp(document).map_err(|error| refusal(error.to_string()))?;
    if !model.has_decoder {
        return Err(refusal(
            "the file carries prediction blocks alone (a sidecar), never a model of its own",
        ));
    }
    let hash = model
        .ngram
        .as_ref()
        .ok_or_else(|| refusal("the file states no n-gram table"))?;
    let table = model
        .tensor(Qwen4ExpRole::NgramTable, None)
        .ok_or_else(|| refusal(format!("the file lacks {STREAM_TABLE_TENSOR}")))?;
    let descriptor = document
        .tensors()
        .get(table.index)
        .ok_or_else(|| refusal(format!("{STREAM_TABLE_TENSOR} is outside the directory")))?;
    // an MLX release's table is affine rows over three tensors; a GGUF file's one tensor in a ggml row encoding
    let encoding = match table.affine {
        Some(affine) => affine.row_encoding(),
        None => row_encoding_of(table.quantization),
    }
    .ok_or_else(|| {
        refusal(format!(
            "{STREAM_TABLE_TENSOR} is stored as {:?}; the n-gram table is read in BF16, F16, F32, Q4_0, Q5_1, Q8_0, \
             IQ4_NL or MLX affine rows",
            table.quantization
        ))
    })?;
    let rows = *table
        .dimensions
        .get(1)
        .ok_or_else(|| refusal(format!("{STREAM_TABLE_TENSOR} is not a matrix")))?;
    if rows == 0 || descriptor.byte_len % rows != 0 {
        return Err(refusal(format!(
            "{STREAM_TABLE_TENSOR}'s {} bytes are not {rows} rows",
            descriptor.byte_len
        )));
    }
    let at = |index: usize| -> ServingResult<u64> {
        let descriptor = document
            .tensors()
            .get(index)
            .ok_or_else(|| refusal(format!("{STREAM_TABLE_TENSOR} is outside the directory")))?;
        document
            .data_offset()
            .checked_add(descriptor.relative_offset)
            .ok_or_else(|| refusal(format!("{STREAM_TABLE_TENSOR} lies past the file")))
    };
    let digest_of = |index: usize| {
        document
            .tensor_sha256(index)
            .ok_or_else(|| refusal(format!("the reader has no digest of {STREAM_TABLE_TENSOR}")))
    };
    let (parameter_offsets, digest) = match table.affine {
        // the three tensors' digests, codes then scales then biases
        Some(affine) => {
            let mut hasher = Sha256::new();
            for index in [table.index, affine.scales, affine.biases] {
                hasher.update(digest_of(index)?);
            }
            (
                Some([at(affine.scales)?, at(affine.biases)?]),
                hasher.finalize().into(),
            )
        }
        None => (None, digest_of(table.index)?),
    };
    let tensor = StreamTableTensor {
        name: STREAM_TABLE_TENSOR.to_owned(),
        encoding,
        offset: at(table.index)?,
        rows,
        stride: descriptor.byte_len / rows,
        content_sha256: digest,
        parameter_offsets,
    };
    let block =
        StreamMetadata::of_gguf(&model.shape, StreamTable::of_hash(hash, 0, 0, 0, 1), tensor)
            .map_err(|error| refusal(error.to_string()))?;
    Ok((model.shape, block))
}

/// **Every tensor the file holds but the n-gram table**, as the profile names them: its own name, its span, its
/// dimensions (GGUF order), its encoding and the reader's SHA-256 of its payload. A tensor in a type version 2 does not
/// keep is refused by name.
///
/// # Errors
///
/// A tensor of another type, or a span past the file.
pub fn qwen4exp_source_spans(document: &GgufDocument) -> ServingResult<Vec<StreamSourceSpan>> {
    let mut spans = Vec::with_capacity(document.tensors().len());
    // the table's tensor and, in an MLX release, its scales and biases
    let table = [
        STREAM_TABLE_TENSOR.to_owned(),
        STREAM_TABLE_TENSOR.replace(".weight", ".scales"),
        STREAM_TABLE_TENSOR.replace(".weight", ".biases"),
    ];
    for (index, tensor) in document.tensors().iter().enumerate() {
        if table.contains(&tensor.name) {
            continue;
        }
        let encoding = encoding_of(tensor.quantization).ok_or_else(|| {
            if tensor.quantization == QuantizationType::I32 {
                refusal(format!(
                    "{} is an MLX affine matrix's code words; qwen4-exp version 2 keeps no MLX affine source (a \
                     release's resident sources wait for their profile row, ADR-0068 amendment of 2026-12-09)",
                    tensor.name
                ))
            } else {
                refusal(format!(
                    "{} is stored as {:?}; qwen4-exp version 2 keeps F32, BF16, F16, Q4_K, Q6_K and Q8_0 as stored",
                    tensor.name, tensor.quantization
                ))
            }
        })?;
        let digest = document
            .tensor_sha256(index)
            .ok_or_else(|| refusal(format!("the reader has no digest of {}", tensor.name)))?;
        spans.push(StreamSourceSpan {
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

/// **The model snapshot of a `qwen4exp` file**: the whole file's identity and length, the profile and every byte of
/// the stream block (its table tensor's record included), under `model-snapshot`/1.
fn snapshot_hash(
    admitted: &AdmittedSourceDescriptor,
    profile: &ResidentProfile,
    block: &StreamMetadata,
) -> ServingResult<ContentHash> {
    let mut hasher = Sha256::new();
    hasher.update(b"tentaforge/qwen4exp-gguf-model-snapshot/1\0");
    hasher.update(admitted.identity.digest());
    hasher.update(admitted.length.to_le_bytes());
    hasher.update(profile.name.as_bytes());
    hasher.update(profile.version.to_le_bytes());
    hasher.update(profile.body_hash.digest());
    hasher.update(
        block
            .to_bytes()
            .map_err(|error| refusal(error.to_string()))?,
    );
    content_hash("model-snapshot", hasher.finalize().into())
}

/// **A `qwen4exp` file's resident metadata**: the admitted source, the metadata (every source placed, the stream block
/// with its table tensor) and its encoded section, which has passed the codec's own checks under the binding it was
/// encoded for.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4ExpResident {
    pub admitted: AdmittedSourceDescriptor,
    pub metadata: ResidentMetadata,
    pub metadata_bytes: Vec<u8>,
}

/// **The resident metadata of a read `qwen4exp` document** under `binding` (the `decode-routed-stream` schema;
/// `ManifestProducer::stream_decoder_binding_schema`).
///
/// # Errors
///
/// A document that is not a `qwen4exp` file version 2 admits.
pub fn qwen4exp_resident(
    document: &GgufDocument,
    binding: &BindingSchemaExpectation,
) -> ServingResult<Qwen4ExpResident> {
    if document.byte_order() != GgufByteOrder::Little {
        return Err(refusal("the file is not little-endian"));
    }
    let profile = qwen4exp_profile()?;
    let (shape, block) = qwen4exp_block(document)?;
    let spans = qwen4exp_source_spans(document)?;
    let admitted = AdmittedSourceDescriptor {
        identity: content_hash("gguf-artifact", document.sha256())?,
        length: document.file_len(),
    };
    let snapshot = snapshot_hash(&admitted, profile, &block)?;
    let metadata =
        stream_gguf_resident_metadata(block, shape, snapshot.clone(), &admitted.identity, &spans)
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
    Ok(Qwen4ExpResident {
        admitted,
        metadata,
        metadata_bytes,
    })
}

impl Qwen4ExpResident {
    /// **The snapshot a load of this artifact begins with**: the admitted source, the `qwen4-exp` profile version 2,
    /// the shape the metadata carries and the metadata's own snapshot hash.
    ///
    /// # Errors
    ///
    /// A refusal when a hash or the profile reference cannot be represented.
    pub fn load_snapshot(&self) -> ServingResult<tenta_device::plugin::repr::ModelSnapshotRepr> {
        crate::whisper_artifact::resident_load_snapshot(
            SUBJECT,
            &self.admitted,
            &self.metadata,
            qwen4exp_profile()?,
        )
    }
}

/// The `decode-routed-stream` binding a `qwen4exp` manifest and its metadata are encoded under.
fn stream_binding() -> ServingResult<BindingSchemaExpectation> {
    let schema = crate::producer::ManifestProducer::stream_decoder_binding_schema()?;
    Ok(BindingSchemaExpectation {
        id: schema.id().as_str().to_owned(),
        version: schema.version().get(),
        hash: schema.canonical_hash().clone(),
    })
}

/// **The `qwen4exp` metadata of an admitted file** under `binding` ([`qwen4exp_resident`] over the document admission
/// read).
///
/// # Errors
///
/// What [`qwen4exp_resident`] refuses.
pub fn qwen4exp_resident_of(
    model: &crate::model::AdmittedModel,
    binding: &BindingSchemaExpectation,
) -> ServingResult<Qwen4ExpResident> {
    qwen4exp_resident(model.source().document(), binding)
}

/// **The snapshot a `qwen4exp` load begins with**, for an admitted file: [`Qwen4ExpResident`]'s under the
/// `decode-routed-stream` binding, the snapshot the manifest `ManifestProducer::produce_qwen4exp` writes names.
///
/// # Errors
///
/// What [`qwen4exp_resident`] refuses, or the binding schema.
pub fn qwen4exp_load_snapshot(
    model: &crate::model::AdmittedModel,
) -> ServingResult<tenta_device::plugin::repr::ModelSnapshotRepr> {
    qwen4exp_resident_of(model, &stream_binding()?)?.load_snapshot()
}

#[cfg(test)]
mod tests;
