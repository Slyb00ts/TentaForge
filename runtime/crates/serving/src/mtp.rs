// =============================================================================
// File: mtp.rs
// Description: Cuts the multi-token-prediction head out of an admitted stock Qwen 3.8 27B GGUF
//              into the resident MTP drafter image, byte for byte, and describes the load that
//              writes it (MTP slice S4a).
// Example: let image = MtpImage::from_admitted(&model)?; let load = image.load(context)?;
// =============================================================================

//! **The head is already in the target's file.** The stock Qwen 3.8 27B Q4_K_M GGUF carries one
//! block more than the target runs — `qwen35.block_count` 65 with `qwen35.nextn_predict_layers` 1 —
//! and the target's frozen profile deliberately leaves that block out of its manifest. Block
//! `block_count - 1` is the MTP head: a projection of the target's last hidden state joined with
//! the next token's embedding, then one gated-attention and MLP block, then the target's own
//! output head.
//!
//! This module reads its fifteen tensors from the **already admitted** file with positioned reads
//! through [`AdmittedModel::tensor`] (the admission hashed the file once; nothing here hashes or
//! reads the other ~16.5 GB), refuses anything but exactly the expected names, dimensions and
//! storage types, and copies the raw bytes — no re-quantisation — into the image
//! `tenta_execution_artifact::encode_image` lays out. The image records the SHA-256 of the whole
//! file it was cut from and [`MTP_TRANSFORMATION`]; the snapshot and manifest follow DFlash's
//! (`DFlashImage::load`), under the `apple-mtp-drafter` profile.

use sha2::{Digest, Sha256};
use tenta_execution_artifact::{
    MTP_RECORDS, MTP_ROLES, MtpFormat, MtpRole, encode_image, encode_mtp_shape,
    planned_image_length,
};
use tenta_model_formats::{MetadataValue, QuantizationType, TensorDescriptor};

use crate::dflash::{DFlashChunk, DFlashLoad};
use crate::error::{ServingRefusal, ServingResult};
use crate::model::AdmittedModel;

/// The destination encoding the image declares, and the shape placement sizes.
pub use tenta_execution_artifact::{MTP_ALIGN, MTP_IMAGE_ENCODING, MtpShape};

/// The conversion this module performs, recorded beside every image: the head's tensors copied raw.
pub const MTP_TRANSFORMATION: &str = "gguf-nextn-block-raw/1";

/// **The head of the stock Qwen 3.8 27B file**, as `planned` sizes it before anything is read and
/// as [`MtpImage::from_admitted`] proves the file's own metadata and tensors to be.
pub const STOCK_SHAPE: MtpShape = MtpShape {
    hidden: 5120,
    query_heads: 24,
    kv_heads: 4,
    head_dim: 256,
    feed_forward: 17408,
    rotary_dim: 64,
    gated: true,
};

/// One write of a MTP load, the same piece a DFlash load writes.
pub type MtpChunk<'a> = DFlashChunk<'a>;
/// What a MTP load begins with and writes: the same record a DFlash load is.
pub type MtpLoad = DFlashLoad;

fn refused(reason: impl Into<String>) -> ServingRefusal {
    ServingRefusal::ModelAdmissionRefused {
        subject: "MTP drafter conversion",
        reason: reason.into(),
    }
}

/// How the stock file stores each role: `Q4_K` except the value projection and the MLP's down
/// projection (`Q6_K`) and the norm vectors (`F32`).
const fn stock_format(role: MtpRole) -> MtpFormat {
    match role {
        MtpRole::Value | MtpRole::FfnDown => MtpFormat::Q6K,
        MtpRole::EhProj
        | MtpRole::Query
        | MtpRole::Key
        | MtpRole::Output
        | MtpRole::FfnGate
        | MtpRole::FfnUp => MtpFormat::Q4K,
        MtpRole::Enorm
        | MtpRole::Hnorm
        | MtpRole::AttnNorm
        | MtpRole::QueryNorm
        | MtpRole::KeyNorm
        | MtpRole::PostNorm
        | MtpRole::HeadNorm => MtpFormat::F32,
    }
}

/// The GGUF tensor name of `role` in block `block`.
fn tensor_name(block: u64, role: MtpRole) -> String {
    let part = match role {
        MtpRole::EhProj => "nextn.eh_proj.weight",
        MtpRole::Query => "attn_q.weight",
        MtpRole::Key => "attn_k.weight",
        MtpRole::Value => "attn_v.weight",
        MtpRole::Output => "attn_output.weight",
        MtpRole::FfnGate => "ffn_gate.weight",
        MtpRole::FfnUp => "ffn_up.weight",
        MtpRole::FfnDown => "ffn_down.weight",
        MtpRole::Enorm => "nextn.enorm.weight",
        MtpRole::Hnorm => "nextn.hnorm.weight",
        MtpRole::AttnNorm => "attn_norm.weight",
        MtpRole::QueryNorm => "attn_q_norm.weight",
        MtpRole::KeyNorm => "attn_k_norm.weight",
        MtpRole::PostNorm => "post_attention_norm.weight",
        MtpRole::HeadNorm => "nextn.shared_head_norm.weight",
    };
    format!("blk.{block}.{part}")
}

fn format_of(quantization: QuantizationType) -> Option<MtpFormat> {
    match quantization {
        QuantizationType::Q4K => Some(MtpFormat::Q4K),
        QuantizationType::Q6K => Some(MtpFormat::Q6K),
        QuantizationType::F32 => Some(MtpFormat::F32),
        _ => None,
    }
}

/// **What placement needs of a MTP drafter before anything is read.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpPlan {
    pub shape: MtpShape,
    /// The image's bytes, a multiple of the image's 64-byte alignment.
    pub image_bytes: u64,
}

/// **The plan for the head of `target`'s file**, answered from what its header reads (ADR-0070): a hybrid of the
/// stock Qwen 3.8 27B class (64 layers of 5,120, the hybrid profile) that carries its prediction block, the one class
/// whose head this converter is measured on. [`MtpImage::from_admitted`] proves the file to be this shape and its
/// head's tensors to be stored as planned.
pub fn planned(target: &crate::dflash::DraftTarget) -> ServingResult<MtpPlan> {
    let class = &target.class;
    let stock_class = class.kind == tenta_execution_artifact::ResidentProfileKind::Qwen35Hybrid
        && (class.decoder_layers, class.hidden) == (64, STOCK_SHAPE.hidden as usize);
    if !target.predicts || !stock_class {
        return Err(refused(format!(
            "a file of {:?} with {} layers of {} has no MTP head this converter reads",
            class.kind, class.decoder_layers, class.hidden
        )));
    }
    let formats = MTP_ROLES.map(stock_format);
    let length =
        planned_image_length(&STOCK_SHAPE, &formats).map_err(|error| refused(error.to_string()))?;
    Ok(MtpPlan {
        shape: STOCK_SHAPE,
        image_bytes: length as u64,
    })
}

/// **What the converter reads of a file**: the block count and nextn count its metadata declares,
/// the head's shape, and its tensor directory. A value rather than the document, so a test builds
/// one without a frozen file.
struct Facts<'a> {
    block_count: u64,
    nextn_predict_layers: u64,
    shape: MtpShape,
    tensors: &'a [TensorDescriptor],
}

/// **A converted head**: its shape and the raw image of its tensors.
#[derive(Debug)]
pub struct MtpImage {
    pub shape: MtpShape,
    /// The whole image, laid out by `tenta_execution_artifact::encode_image`.
    pub bytes: Vec<u8>,
    /// SHA-256 of the whole GGUF the head was cut from, taken by its admission.
    pub source_sha256: [u8; 32],
    /// The conversion that made it: [`MTP_TRANSFORMATION`].
    pub transformation: &'static str,
    /// The block of the file the head is (`block_count - 1`).
    pub block: u32,
    /// The target's rotary base, read from the same file; the drafter rotates with it.
    pub rope_base: f32,
    /// The target's RMS epsilon.
    pub epsilon: f32,
    /// The target's vocabulary, whose output head the drafter proposes through.
    pub vocabulary: u32,
}

fn unsigned(document: &tenta_model_formats::GgufDocument, key: &str) -> ServingResult<u64> {
    match document.metadata(key) {
        Some(MetadataValue::Unsigned(value)) => Ok(*value),
        _ => Err(refused(format!(
            "`{key}` is absent or not an unsigned integer"
        ))),
    }
}

fn narrow(value: u64, what: &str) -> ServingResult<u32> {
    u32::try_from(value).map_err(|_| refused(format!("{what} {value} does not fit 32 bits")))
}

impl MtpImage {
    /// **Cuts the head out of `model`, the admitted stock Qwen 3.8 27B file.** Refuses a file that
    /// declares no `nextn_predict_layers` of exactly one, a head whose widths are not the stock
    /// shape, any of the fifteen tensors missing, misnamed, of other dimensions or storage, and any
    /// other tensor in the head's block.
    pub fn from_admitted(model: &AdmittedModel) -> ServingResult<Self> {
        let plan = planned(&model.draft_target())?;
        let source = model.source();
        let document = source.document();
        let architecture = model.recognised().family.architecture();
        let key = |suffix: &str| format!("{architecture}.{suffix}");
        let block_count = unsigned(document, &key("block_count"))?;
        let nextn_predict_layers = unsigned(document, &key("nextn_predict_layers"))?;
        let query_rows = document
            .tensors()
            .iter()
            .find(|tensor| {
                block_count
                    .checked_sub(1)
                    .is_some_and(|block| tensor.name == format!("blk.{block}.attn_q.weight"))
            })
            .and_then(|tensor| tensor.dimensions.get(1).copied());
        let heads = unsigned(document, &key("attention.head_count"))?;
        let head_dim = unsigned(document, &key("attention.key_length"))?;
        let gated = match query_rows {
            Some(rows) if Some(rows) == heads.checked_mul(head_dim) => false,
            Some(rows)
                if Some(rows) == heads.checked_mul(head_dim).and_then(|w| w.checked_mul(2)) =>
            {
                true
            }
            _ => {
                return Err(refused(
                    "the head's query projection is neither plain nor gated",
                ));
            }
        };
        let shape = MtpShape {
            hidden: narrow(
                unsigned(document, &key("embedding_length"))?,
                "the model width",
            )?,
            query_heads: narrow(heads, "the query head count")?,
            kv_heads: narrow(
                unsigned(document, &key("attention.head_count_kv"))?,
                "the key/value head count",
            )?,
            head_dim: narrow(head_dim, "the head width")?,
            feed_forward: narrow(
                unsigned(document, &key("feed_forward_length"))?,
                "the feed-forward width",
            )?,
            rotary_dim: narrow(
                unsigned(document, &key("rope.dimension_count"))?,
                "the rotary width",
            )?,
            gated,
        };
        if shape != plan.shape {
            return Err(refused(format!(
                "the file declares a head of {shape:?}; the stock identity's is {:?}",
                plan.shape
            )));
        }
        let facts = Facts {
            block_count,
            nextn_predict_layers,
            shape,
            tensors: document.tensors(),
        };
        let (block, bytes) = assemble(&facts, &mut |descriptor| {
            let length = usize::try_from(descriptor.byte_len)
                .map_err(|_| refused(format!("{} is longer than memory", descriptor.name)))?;
            model.tensor(&descriptor.name)?.read(0, length)
        })?;
        let vocabulary = model
            .vocabulary_size()
            .map_err(|error| refused(format!("the target's vocabulary: {error}")))?;
        Ok(Self {
            shape,
            bytes,
            source_sha256: source.sha256(),
            transformation: MTP_TRANSFORMATION,
            block,
            rope_base: source.rope_frequency_base(),
            epsilon: source.rms_norm_epsilon(),
            vocabulary,
        })
    }

    /// **The load this image is written through**: a manifest whose one weights tensor is the
    /// image, and a snapshot naming the head's shape for a seat context of `context` positions.
    pub fn load(&self, context: u64) -> ServingResult<MtpLoad> {
        use tenta_core_types::{ContentHash, SchemaId};
        use tenta_device::plugin::repr::{
            ContentHashRepr, ModelShapeRepr, ModelSnapshotRepr, ProfileRefRepr,
        };
        let hash = |schema: &str, bytes: &[u8]| -> ServingResult<ContentHash> {
            Ok(ContentHash::new(
                SchemaId::new(schema, 1).map_err(|error| refused(format!("{error:?}")))?,
                Sha256::digest(bytes).into(),
            ))
        };
        let repr = |value: &ContentHash| {
            ContentHashRepr::of(value).map_err(|refusal| refused(refusal.to_string()))
        };
        let shape = &self.shape;
        let shape_bytes = encode_mtp_shape(shape);
        let source = ContentHash::new(
            SchemaId::new("tentaforge-model-source", 1)
                .map_err(|error| refused(format!("{error:?}")))?,
            self.source_sha256,
        );
        let mut identity = Vec::new();
        identity.extend_from_slice(&self.source_sha256);
        identity.extend_from_slice(self.transformation.as_bytes());
        identity.extend_from_slice(&shape_bytes);
        let snapshot_hash = hash("tentaforge-model-snapshot", &identity)?;
        let threads = std::thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .min(16);
        let leaves = tenta_execution_artifact::chunk_leaves_parallel(&self.bytes, threads);
        let binding = tenta_execution_artifact::MtpBinding {
            id: "draft-v1".to_owned(),
            version: 1,
            hash: hash("tentaforge-binding-schema", b"draft-v1")?,
        };
        let artifact = tenta_execution_artifact::mtp_artifact(
            shape,
            self.bytes.len() as u64,
            leaves.clone(),
            snapshot_hash.clone(),
            &binding,
        )
        .map_err(|error| refused(error.to_string()))?;
        let manifest = artifact
            .manifest
            .encode()
            .map_err(|error| refused(error.to_string()))?;
        let address = artifact
            .manifest
            .content_address()
            .map_err(|error| refused(error.to_string()))?;
        let profile = &artifact.manifest.profile;
        let words = |value: u32| u64::from(value);
        let snapshot = ModelSnapshotRepr {
            struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
            source_artifact_hash: repr(&source)?,
            source_artifact_length: self.bytes.len() as u64,
            profile: ProfileRefRepr::new(
                &profile.name,
                profile.version,
                repr(&profile.body_hash)?,
                repr(&profile.schema_ref)?,
            )
            .map_err(|refusal| refused(refusal.to_string()))?,
            shape_hash: repr(&hash("tentaforge-model-shape", &shape_bytes)?)?,
            shape: ModelShapeRepr {
                struct_size: std::mem::size_of::<ModelShapeRepr>(),
                layers: 1,
                hidden: words(shape.hidden),
                feed_forward: words(shape.feed_forward),
                query_heads: words(shape.query_heads),
                kv_heads: words(shape.kv_heads),
                head_dim: words(shape.head_dim),
                kv_elements: words(shape.kv_heads) * words(shape.head_dim),
                rotary_dim: words(shape.rotary_dim),
                rope_base_bits: self.rope_base.to_bits(),
                epsilon_bits: self.epsilon.to_bits(),
                context,
                vocabulary: u64::from(self.vocabulary),
                recurrence_present: 0,
                recurrence_reserved: 0,
                gdp: [0; 4],
                recurrence_state: 0,
                recurrence_key_heads: 0,
                recurrence_value_heads: 0,
                recurrence_conv_kernel: 0,
                recurrence_full_attention_interval: 0,
                moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
                stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
                kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::NONE,
                suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
            },
            pinned_model_hash: repr(&source)?,
            pinned_processors_hash: repr(&source)?,
            pinned_configuration_hash: repr(&hash(
                "tentaforge-configuration",
                self.transformation.as_bytes(),
            )?)?,
            snapshot_hash: repr(&snapshot_hash)?,
        };
        Ok(MtpLoad::assembled(
            manifest,
            repr(&address)?,
            snapshot,
            artifact.metadata,
            leaves,
        ))
    }
}

/// **Finds, checks and reads the head's fifteen tensors and lays out the image.** `read` answers
/// the raw bytes of one descriptor. Answers the head's block and the image.
fn assemble(
    facts: &Facts<'_>,
    read: &mut dyn FnMut(&TensorDescriptor) -> ServingResult<Vec<u8>>,
) -> ServingResult<(u32, Vec<u8>)> {
    if facts.nextn_predict_layers != 1 {
        return Err(refused(format!(
            "the file declares {} next-token prediction layers; the head is exactly one",
            facts.nextn_predict_layers
        )));
    }
    let block = facts
        .block_count
        .checked_sub(1)
        .filter(|block| *block >= 1)
        .ok_or_else(|| refused("the file declares no block past the first"))?;
    let block_narrow = narrow(block, "the head's block")?;
    let prefix = format!("blk.{block}.");
    let expected: Vec<String> = MTP_ROLES
        .iter()
        .map(|role| tensor_name(block, *role))
        .collect();
    if let Some(extra) = facts
        .tensors
        .iter()
        .find(|tensor| tensor.name.starts_with(&prefix) && !expected.contains(&tensor.name))
    {
        return Err(refused(format!(
            "block {block} holds {}, which the MTP head does not",
            extra.name
        )));
    }
    let mut payloads: Vec<(MtpRole, MtpFormat, u32, u32, Vec<u8>)> =
        Vec::with_capacity(MTP_RECORDS);
    for (role, name) in MTP_ROLES.iter().zip(&expected) {
        let descriptor = facts
            .tensors
            .iter()
            .find(|tensor| &tensor.name == name)
            .ok_or_else(|| refused(format!("the file has no tensor `{name}`")))?;
        let (rows, columns) = role
            .geometry(&facts.shape)
            .ok_or_else(|| refused(format!("`{name}` has a geometry that overflows")))?;
        // GGUF dimensions are innermost first: a matrix is [columns, rows], a vector [elements].
        let wanted: &[u64] = if role.is_matrix() {
            &[u64::from(columns), u64::from(rows)]
        } else {
            &[u64::from(columns)]
        };
        if descriptor.dimensions != wanted {
            return Err(refused(format!(
                "`{name}` has dimensions {:?} where the head needs {wanted:?}",
                descriptor.dimensions
            )));
        }
        let format = stock_format(*role);
        if format_of(descriptor.quantization) != Some(format) {
            return Err(refused(format!(
                "`{name}` is stored as {} where the head needs {format:?}",
                descriptor.quantization.name()
            )));
        }
        let size = format.payload_bytes(rows, columns);
        if size.and_then(|size| u64::try_from(size).ok()) != Some(descriptor.byte_len) {
            return Err(refused(format!(
                "`{name}` is {} bytes where its geometry takes {size:?}",
                descriptor.byte_len
            )));
        }
        let bytes = read(descriptor)?;
        if u64::try_from(bytes.len()).ok() != Some(descriptor.byte_len) {
            return Err(refused(format!("`{name}` was read short")));
        }
        payloads.push((*role, format, rows, columns, bytes));
    }
    let records: Vec<(MtpRole, MtpFormat, u32, u32, &[u8])> = payloads
        .iter()
        .map(|(role, format, rows, columns, bytes)| {
            (*role, *format, *rows, *columns, bytes.as_slice())
        })
        .collect();
    let image = encode_image(facts.shape, &records).map_err(|error| refused(error.to_string()))?;
    Ok((block_narrow, image))
}

#[cfg(test)]
mod mtp_tests {
    use super::*;
    use tenta_execution_artifact::{MtpImageView, parse_image};
    use tenta_model_formats::{GgufDocument, PlannedTensor, WrittenValue, write_gguf};

    /// A head small enough to build in a test and whole in 256-column blocks everywhere.
    fn small() -> MtpShape {
        MtpShape {
            hidden: 256,
            query_heads: 2,
            kv_heads: 1,
            head_dim: 128,
            feed_forward: 256,
            rotary_dim: 64,
            gated: true,
        }
    }

    /// The directory of a file with `blocks` blocks of which the last is a head: the planned
    /// tensors in the order the stock file lists block 64 (alphabetical by name).
    fn planned_tensors(shape: &MtpShape, block: u64) -> Vec<PlannedTensor> {
        let mut tensors: Vec<PlannedTensor> = MTP_ROLES
            .iter()
            .map(|role| {
                let (rows, columns) = role.geometry(shape).expect("geometry");
                PlannedTensor {
                    name: tensor_name(block, *role),
                    dimensions: if role.is_matrix() {
                        vec![u64::from(columns), u64::from(rows)]
                    } else {
                        vec![u64::from(columns)]
                    },
                    quantization: match stock_format(*role) {
                        MtpFormat::Q4K => QuantizationType::Q4K,
                        MtpFormat::Q6K => QuantizationType::Q6K,
                        MtpFormat::F32 => QuantizationType::F32,
                    },
                }
            })
            .collect();
        tensors.sort_by(|a, b| a.name.cmp(&b.name));
        tensors
    }

    /// The bytes of tensor `index`: a pattern each tensor has to itself.
    fn pattern(index: usize, length: usize) -> Vec<u8> {
        (0..length).map(|n| (index * 17 + n * 7) as u8).collect()
    }

    fn metadata(shape: &MtpShape, block_count: u32, nextn: u32) -> Vec<(String, WrittenValue)> {
        let entry = |key: &str, value: u32| (format!("qwen35.{key}"), WrittenValue::Uint32(value));
        vec![
            entry("block_count", block_count),
            entry("nextn_predict_layers", nextn),
            entry("embedding_length", shape.hidden),
            entry("feed_forward_length", shape.feed_forward),
            entry("attention.head_count", shape.query_heads),
            entry("attention.head_count_kv", shape.kv_heads),
            entry("attention.key_length", shape.head_dim),
            entry("rope.dimension_count", shape.rotary_dim),
        ]
    }

    /// Writes a GGUF of `tensors` and answers its bytes and the document the reader makes of it.
    fn file(meta: &[(String, WrittenValue)], tensors: &[PlannedTensor]) -> (Vec<u8>, GgufDocument) {
        let mut bytes = Vec::new();
        write_gguf(&mut bytes, meta, tensors, |index, out| {
            let length = tensors[index].byte_len().expect("sized") as usize;
            out.extend_from_slice(&pattern(index, length));
            Ok(())
        })
        .expect("written");
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "tenta-mtp-{}-{}.gguf",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::write(&path, &bytes).expect("a file");
        let mut read = tenta_model_formats::GgufReadConstruction::<std::io::Empty>::holding(
            tenta_model_formats::GgufReadInput::Path { path: path.clone() },
            tenta_model_formats::GgufLimits::default(),
        );
        GgufDocument::read(&mut read, None).expect("a document");
        let tenta_model_formats::GgufReadOutcome::Ready(ready) = read.into_ready() else {
            panic!("the fixture reads whole");
        };
        let document = ready.document().clone();
        std::fs::remove_file(&path).expect("cleaned");
        (bytes, document)
    }

    fn convert(
        bytes: &[u8],
        document: &GgufDocument,
        shape: MtpShape,
    ) -> ServingResult<(u32, Vec<u8>)> {
        let facts = Facts {
            block_count: unsigned(document, "qwen35.block_count")?,
            nextn_predict_layers: unsigned(document, "qwen35.nextn_predict_layers")?,
            shape,
            tensors: document.tensors(),
        };
        assemble(&facts, &mut |descriptor| {
            let start = (document.data_offset() + descriptor.relative_offset) as usize;
            Ok(bytes[start..start + descriptor.byte_len as usize].to_vec())
        })
    }

    #[test]
    fn the_head_is_cut_byte_for_byte_into_an_image_a_backend_parses() {
        let shape = small();
        // A file with a body block as well, so the head is found by the block count.
        let mut tensors = planned_tensors(&shape, 2);
        tensors.push(PlannedTensor {
            name: "blk.1.attn_norm.weight".to_owned(),
            dimensions: vec![256],
            quantization: QuantizationType::F32,
        });
        let (bytes, document) = file(&metadata(&shape, 3, 1), &tensors);
        let (block, image) = convert(&bytes, &document, shape).expect("an image");
        assert_eq!(block, 2);
        let view: MtpImageView<'_> = parse_image(&image).expect("parsed");
        assert_eq!(view.shape, shape);
        for role in MTP_ROLES {
            let descriptor = document
                .tensors()
                .iter()
                .find(|tensor| tensor.name == tensor_name(2, role))
                .expect("a tensor");
            let start = (document.data_offset() + descriptor.relative_offset) as usize;
            let source = &bytes[start..start + descriptor.byte_len as usize];
            assert_eq!(view.payload(role), Some(source), "{role:?}");
        }
        // The other block's tensor is not in it.
        assert_eq!(
            image.len(),
            planned_image_length(&shape, &MTP_ROLES.map(stock_format)).expect("length")
        );
    }

    #[test]
    fn a_file_that_is_not_the_head_is_refused_precisely() {
        let shape = small();
        let tensors = planned_tensors(&shape, 2);
        let (bytes, document) = file(&metadata(&shape, 3, 1), &tensors);
        assert!(convert(&bytes, &document, shape).is_ok());

        // No nextn layer, or two.
        for nextn in [0, 2] {
            let (b, d) = file(&metadata(&shape, 3, nextn), &tensors);
            let error = convert(&b, &d, shape).unwrap_err().to_string();
            assert!(error.contains("next-token prediction layers"), "{error}");
        }

        // A block count that puts the head where the file has no tensors.
        let (b, d) = file(&metadata(&shape, 4, 1), &tensors);
        let error = convert(&b, &d, shape).unwrap_err().to_string();
        assert!(error.contains("blk.3.nextn.eh_proj.weight"), "{error}");

        // A tensor missing.
        let mut fewer = tensors.clone();
        fewer.retain(|tensor| !tensor.name.ends_with("attn_k_norm.weight"));
        let (b, d) = file(&metadata(&shape, 3, 1), &fewer);
        let error = convert(&b, &d, shape).unwrap_err().to_string();
        assert!(error.contains("blk.2.attn_k_norm.weight"), "{error}");

        // A tensor the head does not have.
        let mut more = tensors.clone();
        more.push(PlannedTensor {
            name: "blk.2.nextn.embed_tokens.weight".to_owned(),
            dimensions: vec![256],
            quantization: QuantizationType::F32,
        });
        let (b, d) = file(&metadata(&shape, 3, 1), &more);
        let error = convert(&b, &d, shape).unwrap_err().to_string();
        assert!(error.contains("nextn.embed_tokens"), "{error}");

        // Wrong dimensions.
        let mut tall = tensors.clone();
        for tensor in &mut tall {
            if tensor.name.ends_with("ffn_up.weight") {
                tensor.dimensions = vec![256, 512];
            }
        }
        let (b, d) = file(&metadata(&shape, 3, 1), &tall);
        let error = convert(&b, &d, shape).unwrap_err().to_string();
        assert!(
            error.contains("ffn_up.weight") && error.contains("dimensions"),
            "{error}"
        );

        // Wrong storage: the value projection is Q6_K, not Q4_K.
        let mut other = tensors.clone();
        for tensor in &mut other {
            if tensor.name.ends_with("attn_v.weight") {
                tensor.quantization = QuantizationType::Q4K;
            }
        }
        let (b, d) = file(&metadata(&shape, 3, 1), &other);
        let error = convert(&b, &d, shape).unwrap_err().to_string();
        assert!(
            error.contains("attn_v.weight") && error.contains("stored as"),
            "{error}"
        );

        // A vector in F16.
        let mut half = tensors;
        for tensor in &mut half {
            if tensor.name.ends_with("nextn.enorm.weight") {
                tensor.quantization = QuantizationType::F16;
            }
        }
        let (b, d) = file(&metadata(&shape, 3, 1), &half);
        let error = convert(&b, &d, shape).unwrap_err().to_string();
        assert!(
            error.contains("enorm") && error.contains("stored as"),
            "{error}"
        );
    }

    #[test]
    fn the_stock_plan_is_the_directory_s_own_bytes() {
        use tenta_execution_artifact::ResidentProfileKind as Kind;
        let stock = crate::dflash::DraftTarget {
            architecture: "qwen35".to_owned(),
            vocabulary: [0; 32],
            class: crate::dflash::DraftClass {
                kind: Kind::Qwen35Hybrid,
                bulk: QuantizationType::Q4K,
                decoder_layers: 64,
                hidden: 5120,
            },
            predicts: true,
            lineage: tenta_model_formats::Lineage::default(),
        };
        let plan = planned(&stock).expect("a plan");
        assert_eq!(plan.shape, STOCK_SHAPE);
        assert_eq!(plan.image_bytes % 64, 0);
        // blk.64 spans 16,536,406,016 ..= 16,799,699,424 in the file (alignment padding included).
        assert!(plan.image_bytes > 263_208_960 && plan.image_bytes < 263_400_000);
        // the mixed conversion (another kind, no block), a stock-class file without its block, and another size:
        // no head
        let mut other = stock.clone();
        other.class.kind = Kind::Qwen38Mixed;
        assert!(planned(&other).is_err());
        let mut other = stock.clone();
        other.predicts = false;
        assert!(planned(&other).is_err());
        let mut other = stock;
        other.class.hidden = 2560;
        assert!(planned(&other).is_err());
    }

    #[test]
    fn a_load_describes_the_image_under_the_mtp_profile() {
        let shape = small();
        let tensors = planned_tensors(&shape, 2);
        let (bytes, document) = file(&metadata(&shape, 3, 1), &tensors);
        let (block, image) = convert(&bytes, &document, shape).expect("an image");
        let image = MtpImage {
            shape,
            bytes: image,
            source_sha256: [9; 32],
            transformation: MTP_TRANSFORMATION,
            block,
            rope_base: 1.0e7,
            epsilon: 1.0e-6,
            vocabulary: 1000,
        };
        let load = image.load(512).expect("a load");
        let manifest =
            tenta_execution_artifact::ExecutionManifest::decode(&load.manifest).expect("decoded");
        assert!(tenta_execution_artifact::is_mtp_profile(
            &manifest.profile.name,
            manifest.profile.version
        ));
        assert_eq!(manifest.tensors[0].encoding, MTP_IMAGE_ENCODING);
        assert_eq!(manifest.tensors[0].length, image.bytes.len() as u64);
        assert_eq!(
            tenta_execution_artifact::decode_mtp_shape(&load.metadata).expect("shape"),
            shape
        );
        assert_eq!(load.snapshot.shape.context, 512);
        assert_eq!(load.snapshot.shape.layers, 1);
        assert_eq!(load.snapshot.shape.recurrence_present, 0);
        assert_eq!(load.snapshot.shape.hidden, 256);
        assert_eq!(load.snapshot.shape.kv_elements, 128);
        assert_eq!(load.snapshot.shape.rope_base_bits, 1.0e7_f32.to_bits());
        // The metadata chunk first, then the image in whole writes that cover it exactly.
        let chunks = load.chunks(&image.bytes).expect("chunks");
        assert_eq!(
            chunks[0].component,
            tenta_execution_artifact::COMPONENT_METADATA
        );
        assert_eq!(chunks[0].bytes, load.metadata.as_slice());
        let written: usize = chunks[1..].iter().map(|chunk| chunk.bytes.len()).sum();
        assert_eq!(written, image.bytes.len());
        assert!(
            chunks[1..]
                .iter()
                .all(|chunk| chunk.component == tenta_execution_artifact::COMPONENT_WEIGHTS)
        );
        // The same inputs make the same address.
        let again = image.load(512).expect("again");
        assert_eq!(again.hash, load.hash);
    }
}
