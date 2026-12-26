// =============================================================================
// File: weights.rs
// Description: The one input path every weight format takes: metadata, manifest, tensor registry,
//              canonical weight mapping, graph builder.
// Example: ArtifactStage::of(&mut body)?.bind()?.registry()?.map()?
// =============================================================================

//! Chapter 19 draws the input path once and says every format walks it:
//!
//! ```text
//! metadata → manifest → tensor registry → canonical weight mapping → graph builder
//! ```
//!
//! Every stage runs on one retained [`ModelLoadBody`] (ADR-0012 amendment of 2026-10-03, original
//! model-load stage ownership): the stages are loans of that body, each one consumes the previous
//! loan by value, and the body's lifecycle fences refuse a stage that is out of order, entered
//! twice or outside the body's purpose. There is no call sequence that reaches the graph builder
//! without having read the metadata, matched the manifest, built the registry and resolved the
//! mapping, and a refusal, a budget stop or a panic leaves the source, the partial progress and the
//! typed cause in the body rather than in dropped locals. The loan chain keeps the shape of
//! `tenta-compiler`'s `VerifiedStage`, one layer up.
//!
//! ## What has a reader in this build, and what does not
//!
//! [`WeightArtifactFormat`] names four families because chapter 19 names four. Two of them have a
//! GGUF and safetensors readers plus the declared NPY reader [`NpyWeightSource`] over
//! `tenta-model-formats`. Unimplemented container identities refuse with
//! [`crate::error::ModelRuntimeRefusal::NoReaderForFormat`] rather than being guessed at. Neither
//! source parses anything: the container parsers are `tenta-model-formats`', and a second copy of
//! one here would be the duplication this tree keeps paying for. What this crate owns is that the
//! *path* is one path, and that a format with no reader is a refusal instead of a silent fallback
//! to another reader.
//!
//! ## What the canonical digest is invariant to, and why that is the point
//!
//! Chapter 19 says a bundle survives a format swap "if the canonical tensor mapping and fingerprint
//! remain compatible". A digest that bakes in the things which *differ* between containers cannot
//! ever say yes, so it is not a check — it is a check-shaped refusal. Two things differ between
//! every real GGUF/safetensors pair on this host:
//!
//! - **Dimension order.** GGUF declares `blk.0.attn_q.weight` as `[6656, 4096]` and the safetensors
//!   export of the same weight declares `[4096, 6656]`. [`TensorDimensionOrder`] names the
//!   convention each container uses and [`SourceTensorDescriptor::canonical_dimensions`] normalises
//!   to one of them, so the digest sees one shape.
//! - **Element encoding.** A GGUF may be a k-quantized derivative of a BF16 safetensors original.
//!   That is a real difference in the numbers, and it is *not* a difference in which weights the
//!   model has or how big they are. It leaves [`ResolvedWeightMapping::canonical_shape_digest`] and
//!   lands in [`ResolvedWeightMapping::physical_encoding_digest`], which is carried beside it in
//!   [`crate::compatibility::WeightArtifactBinding`] so a re-quantization is still visible.
//!
//! Nothing was dropped to make the answer come out yes. The two questions — "does this artifact
//! carry the same weights at the same shapes" and "does it carry them in the same element format" —
//! were one digest that could only answer the second, and are now two digests that each answer one.

use crate::canonical::CanonicalWrite;
use crate::error::{ModelArithmeticSite, ModelRuntimeRefusal, ModelRuntimeResult};
use std::collections::BTreeMap;
use std::fmt;
use tenta_core_types::ContentHash;
use tenta_model_formats::GgufByteOrder;
use tenta_model_formats::{
    GGUF_AGGREGATE_METADATA_LIMIT, GgufDocument, MetadataArray, MetadataValue, QuantizationType,
    SafetensorsDocument, SafetensorsDtype,
};
use tenta_quant::SemanticName;
use tenta_security::CanonicalWriter;

pub(crate) mod load;
mod onnx_association;
mod onnx_graph;
mod onnx_int_fold;
mod onnx_schema;
pub use load::{
    ArtifactStage, CanonicalMappingProgress, ManifestStage, MappedStage, ModelGraphBuildInput,
    ModelGraphBuildTarget, ModelGraphBuilder, ModelGraphCauseView, ModelGraphConstruction,
    ModelGraphOutcome, ModelLoadBody, ModelLoadBudget, ModelLoadCauseView, ModelLoadOutcome,
    ModelLoadPhaseState, ModelLoadPurpose, ModelLoadSource, ModelLoadSourceCauseView,
    ModelLoadStep, ModelMappingInput, RegistryStage, RetainedModelGraph, RetainedModelLoad,
    TensorRegistryProgress,
};
pub use onnx_association::{
    OnnxAssociationBuilder, OnnxAssociationPartial, OnnxAssociationRefusal, OnnxInputSlot,
    OnnxNodeAssociation, OnnxOutputAssociation, OnnxOutputSlot, OnnxProducer,
    OnnxSourceAssociations, OnnxValueAssociation, OnnxValueRole,
};
mod onnx_graph_load;
pub use onnx_graph::{
    OnnxArtifactPartial, OnnxArtifactRefusal, OnnxGraphArtifact, OnnxGraphBuildPartial,
    OnnxGraphBuildRefusal, OnnxGraphBuilder, OnnxInferencePartial, OnnxInferenceRefusal,
    OnnxInferredNode, OnnxPortList, onnx_graph_profile, onnx_graph_profile_for,
};
pub use onnx_graph_load::{
    OnnxGraphAllowance, OnnxGraphConstruction, OnnxGraphPrepareRefusal, build_onnx_graph,
    onnx_materialization_bound, prepare_onnx_graph,
};
pub use onnx_schema::{
    OnnxNodeSchema, OnnxSchemaBuildPartial, OnnxSchemaBuildRefusal, OnnxSchemaBuilder,
    OnnxSchemaGraph, OnnxSchemaPartial, OnnxSchemaRefusal, OnnxSchemaRefusalKind,
    OnnxSchemaResolution,
};

/// The largest number of tensors this crate will admit from one artifact.
///
/// The frozen Qwen 3.8 file has 1378. The bound is a refusal on untrusted input, not a capacity
/// estimate, and it is stated once here rather than repeated at each call site.
pub const MAX_ARTIFACT_TENSORS: u64 = 65_536;

/// The physical container a component's weights arrive in.
///
/// Closed on purpose: a format nobody wrote a reader for has to be nameable so it can be refused
/// by name, and adding one is a change to this enum and to the reader table together.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WeightArtifactFormat {
    Gguf,
    Safetensors,
    /// A directory of shards in some format, with the shard count part of the identity.
    Sharded {
        format: SemanticName,
        shards: u32,
    },
    /// A vendor container, named by vendor, format and version.
    Vendor {
        vendor: SemanticName,
        format: SemanticName,
        version: u32,
    },
}

impl WeightArtifactFormat {
    /// Whether this build can read the container.
    ///
    /// It is a question rather than an attempt so a planner can refuse before opening a file.
    #[must_use]
    pub fn has_reader(&self) -> bool {
        match self {
            Self::Gguf | Self::Safetensors => true,
            Self::Vendor {
                vendor,
                format,
                version,
            } => {
                (vendor.as_str() == "numpy"
                    && ((format.as_str() == "npy" && (1..=3).contains(version))
                        || (format.as_str() == "npz" && *version == 1)))
                    || (vendor.as_str() == "onnx"
                        && format.as_str() == "protobuf"
                        && tenta_model_formats::onnx::supported_ir(u64::from(*version)))
            }
            Self::Sharded { .. } => false,
        }
    }

    /// Refuses a format with no reader in this build.
    pub fn require_reader(&self) -> ModelRuntimeResult<()> {
        if self.has_reader() {
            Ok(())
        } else {
            Err(ModelRuntimeRefusal::NoReaderForFormat {
                format: self.clone(),
            })
        }
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::Gguf => writer.u32(1),
            Self::Safetensors => writer.u32(2),
            Self::Sharded { format, shards } => {
                writer.u32(3);
                writer.text(format.as_str());
                writer.u32(*shards);
            }
            Self::Vendor {
                vendor,
                format,
                version,
            } => {
                writer.u32(4);
                writer.text(vendor.as_str());
                writer.text(format.as_str());
                writer.u32(*version);
            }
        }
    }
}

impl fmt::Display for WeightArtifactFormat {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf => formatter.write_str("gguf"),
            Self::Safetensors => formatter.write_str("safetensors"),
            Self::Sharded { format, shards } => write!(formatter, "sharded:{format}x{shards}"),
            Self::Vendor {
                vendor,
                format,
                version,
            } => write!(formatter, "vendor:{vendor}/{format}/v{version}"),
        }
    }
}

/// One metadata scalar or the digest of a bounded metadata array.
///
/// F32 bits, F64 bits and opaque source byte strings remain separate source identities.
#[derive(Clone, Debug, PartialEq)]
pub enum MetadataScalar {
    Unsigned(u64),
    Signed(i64),
    Float(f64),
    Bool(bool),
    Text(String),
    /// A metadata array, by the digest of its contents.
    ///
    /// Built by [`gguf_metadata_array_digest`] and by nothing else, so the pre-image has one
    /// definition. It is a [`ContentHash`] rather than text because text was what it used to be —
    /// `array:{element_type:?}:{count}` — and that had two defects at once: it depended on a
    /// `Debug` format, and two vocabularies of equal length hashed alike.
    Array(ContentHash),
    Float32Bits(u32),
    Bytes(Box<[u8]>),
}

impl MetadataScalar {
    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::Unsigned(value) => {
                writer.u32(1);
                writer.u64(*value);
            }
            Self::Signed(value) => {
                writer.u32(2);
                // Two's-complement bits, not a numeric conversion: the encoding has to be
                // injective, and `as` on `i64` preserves every bit pattern.
                #[allow(clippy::cast_sign_loss)]
                writer.u64(*value as u64);
            }
            Self::Float(value) => {
                writer.u32(3);
                writer.u64(value.to_bits());
            }
            Self::Bool(value) => {
                writer.u32(4);
                writer.flag(*value);
            }
            Self::Text(value) => {
                writer.u32(5);
                writer.text(value);
            }
            Self::Array(digest) => {
                writer.u32(6);
                writer.digest(digest);
            }
            Self::Float32Bits(bits) => {
                writer.u32(7);
                writer.u32(*bits);
            }
            Self::Bytes(bytes) => {
                writer.u32(8);
                writer.u64(bytes.len() as u64);
                writer.list(bytes.len());
                for byte in bytes.iter() {
                    writer.u64(u64::from(*byte));
                }
            }
        }
    }
}

/// Running source traversal bounds shared by every entry in one GGUF metadata projection.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GgufMetadataUsage {
    values: u64,
    array_elements: u64,
    string_bytes: u64,
}

impl GgufMetadataUsage {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn charge(
        counter: &mut u64,
        amount: u64,
        limit: u64,
        name: &'static str,
    ) -> ModelRuntimeResult<()> {
        let value = counter
            .checked_add(amount)
            .ok_or(ModelRuntimeRefusal::LimitExceeded {
                name,
                value: u64::MAX,
                limit,
            })?;
        if value > limit {
            return Err(ModelRuntimeRefusal::LimitExceeded { name, value, limit });
        }
        *counter = value;
        Ok(())
    }

    fn charge_values(&mut self, count: u64) -> ModelRuntimeResult<()> {
        Self::charge(
            &mut self.values,
            count,
            GGUF_AGGREGATE_METADATA_LIMIT,
            "GGUF metadata values",
        )
    }

    fn charge_strings(&mut self, count: u64) -> ModelRuntimeResult<()> {
        Self::charge(
            &mut self.string_bytes,
            count,
            64 * 1024 * 1024,
            "GGUF metadata string bytes",
        )
    }
}

/// The digest of one GGUF metadata array: its element type, its length and its elements.
///
/// One pre-image, one place. The element type is written as text from
/// [`tenta_model_formats::ValueType`]'s own `Debug`-free spelling — there is none, so it is spelled
/// here, in the single `match` that turns an array into bytes, and adding a variant to
/// [`MetadataArray`] is a compile error here rather than a silent collision.
///
/// A `String` element is a byte string, not a `str`: `tenta-model-formats` keeps array strings as
/// bytes on purpose, because a vocabulary piece that splits a multi-byte character is ordinary and
/// refusing it would refuse files this tree reads today. `CanonicalWriter::text` takes a `&str`, so
/// the bytes are written through their length and their `u64`-widened values, which is injective
/// for the same reason the tagged encoder is.
pub fn gguf_metadata_array_digest(
    array: &MetadataArray,
    usage: &mut GgufMetadataUsage,
) -> ModelRuntimeResult<ContentHash> {
    fn visit(
        array: &MetadataArray,
        usage: &mut GgufMetadataUsage,
        depth: u32,
    ) -> ModelRuntimeResult<ContentHash> {
        if depth >= 64 {
            return Err(ModelRuntimeRefusal::LimitExceeded {
                name: "GGUF metadata array depth",
                value: u64::from(depth),
                limit: 63,
            });
        }
        usage.charge_values(1)?;
        GgufMetadataUsage::charge(
            &mut usage.array_elements,
            array.len(),
            GGUF_AGGREGATE_METADATA_LIMIT,
            "GGUF metadata array elements",
        )?;
        if matches!(array, MetadataArray::Array(_)) {
            if array.len() > GGUF_AGGREGATE_METADATA_LIMIT - usage.values {
                return Err(ModelRuntimeRefusal::LimitExceeded {
                    name: "GGUF metadata values",
                    value: usage.values + array.len(),
                    limit: GGUF_AGGREGATE_METADATA_LIMIT,
                });
            }
        } else {
            usage.charge_values(array.len())?;
        }
        if let MetadataArray::String(values) = array {
            for value in values {
                usage.charge_strings(value.len() as u64)?;
            }
        }
        let version = if matches!(array, MetadataArray::Array(_)) {
            2
        } else {
            1
        };
        let domain = tenta_core_types::SchemaId::new("gguf-metadata-array", version)
            .map_err(ModelRuntimeRefusal::Core)?;
        let mut writer = CanonicalWriter::new();
        writer.u64(array.len());
        match array {
            MetadataArray::Uint8(values) => {
                writer.text("u8");
                writer.sequence(values, |writer, value| writer.u64(u64::from(*value)));
            }
            MetadataArray::Int8(values) => {
                writer.text("i8");
                writer.sequence(values, |writer, value| {
                    writer.u64(u64::from(value.to_le_bytes()[0]));
                });
            }
            MetadataArray::Uint16(values) => {
                writer.text("u16");
                writer.sequence(values, |writer, value| writer.u64(u64::from(*value)));
            }
            MetadataArray::Int16(values) => {
                writer.text("i16");
                writer.sequence(values, |writer, value| {
                    writer.u64(u64::from(u16::from_le_bytes(value.to_le_bytes())));
                });
            }
            MetadataArray::Uint32(values) => {
                writer.text("u32");
                writer.sequence(values, |writer, value| writer.u64(u64::from(*value)));
            }
            MetadataArray::Int32(values) => {
                writer.text("i32");
                writer.sequence(values, |writer, value| {
                    writer.u64(u64::from(u32::from_le_bytes(value.to_le_bytes())));
                });
            }
            MetadataArray::Float32(values) => {
                writer.text("f32");
                writer.sequence(values, |writer, value| writer.float(*value));
            }
            MetadataArray::Bool(values) => {
                writer.text("bool");
                writer.sequence(values, |writer, value| writer.flag(*value));
            }
            MetadataArray::String(values) => {
                writer.text("string");
                writer.sequence(values, |writer, value| {
                    writer.u64(value.len() as u64);
                    for byte in value.iter() {
                        writer.u64(u64::from(*byte));
                    }
                });
            }
            MetadataArray::Uint64(values) => {
                writer.text("u64");
                writer.sequence(values, |writer, value| writer.u64(*value));
            }
            MetadataArray::Int64(values) => {
                writer.text("i64");
                writer.sequence(values, |writer, value| {
                    writer.u64(u64::from_le_bytes(value.to_le_bytes()));
                });
            }
            MetadataArray::Float64(values) => {
                writer.text("f64");
                writer.sequence(values, |writer, value| writer.u64(value.to_bits()));
            }
            MetadataArray::Array(children) => {
                writer.text("array");
                writer.list(children.len());
                for child in children {
                    writer.digest(&visit(child, usage, depth + 1)?);
                }
            }
        }
        writer.hash(domain).map_err(ModelRuntimeRefusal::Security)
    }
    visit(array, usage, 0)
}

/// The metadata stage: what the container says about itself, flattened to scalars.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ArtifactMetadata {
    entries: BTreeMap<String, MetadataScalar>,
}

impl ArtifactMetadata {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records one entry, refusing a duplicate key rather than overwriting.
    pub fn declare(&mut self, key: &str, value: MetadataScalar) -> ModelRuntimeResult<()> {
        if self.entries.contains_key(key) {
            return Err(ModelRuntimeRefusal::DuplicateSourceTensor {
                name: key.to_owned(),
            });
        }
        self.entries.insert(key.to_owned(), value);
        Ok(())
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&MetadataScalar> {
        self.entries.get(key)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        // A `BTreeMap` iterates in key order, which is the canonical sorting chapter 19 asks for.
        let entries: Vec<(&String, &MetadataScalar)> = self.entries.iter().collect();
        writer.sequence(&entries, |writer, (key, value)| {
            writer.text(key);
            value.encode(writer);
        });
    }
}

/// Which end of a shape a container writes first.
///
/// Not a preference and not a guess: it is a property of the container format, declared once by
/// each source at the seam where the container's vocabulary is translated into this one, and
/// carried on every descriptor because the registry stores descriptors and the digest is taken from
/// them.
///
/// [`Self::OutermostFirst`] is the canonical order. It is the order safetensors and PyTorch write —
/// a projection is `[out_features, in_features]` — and the order the High IR states a weight's
/// shape in, so choosing it means the canonical shape is the shape the architecture already talks
/// about rather than a third convention nobody uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TensorDimensionOrder {
    /// Outermost dimension first. safetensors, PyTorch, and this crate's canonical form.
    OutermostFirst,
    /// Fastest-varying dimension first. GGUF.
    InnermostFirst,
}

impl TensorDimensionOrder {
    /// The spelling a digest uses, so it does not depend on a `Debug` format.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OutermostFirst => "outermost-first",
            Self::InnermostFirst => "innermost-first",
        }
    }
}

impl fmt::Display for TensorDimensionOrder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Declared source byte order; none of these tags is execution authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceEndian {
    Independent,
    Little,
    Big,
    NativeLittle,
    NativeBig,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceUse {
    Weight,
    Constant,
    Intermediate,
    SourceOnly,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SourceValueIdentity {
    Scalar(tenta_quant::ElementType),
    EncodedStorage(tenta_quant::RegisteredSemanticRef),
    SourceOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceStorageGeometry {
    Bits(u32),
    Blocks { elements: u64, bytes: u64 },
    ByteStrings,
}

/// Source mappings retain unresolved registry meaning without inventing an executable body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceEncoding {
    container: String,
    spelling: String,
    source_schema_profile: u32,
    endian: SourceEndian,
    use_class: SourceUse,
    value: SourceValueIdentity,
    geometry: SourceStorageGeometry,
    storage: Option<tenta_quant::RegisteredSemanticRef>,
    layout: Option<tenta_quant::RegisteredSemanticRef>,
    parameters: Option<(ContentHash, ContentHash)>,
}

impl SourceEncoding {
    pub fn source_only(
        container: String,
        spelling: String,
        source_schema_profile: u32,
        endian: SourceEndian,
        use_class: SourceUse,
        geometry: SourceStorageGeometry,
    ) -> Self {
        Self {
            container,
            spelling,
            source_schema_profile,
            endian,
            use_class,
            value: SourceValueIdentity::SourceOnly,
            geometry,
            storage: None,
            layout: None,
            parameters: None,
        }
    }

    pub fn gguf(
        quantization: QuantizationType,
        version: u32,
        byte_order: GgufByteOrder,
    ) -> ModelRuntimeResult<Self> {
        let container = match (version, byte_order) {
            (2, GgufByteOrder::Little) => "gguf/2",
            (3, _) => "gguf/3",
            _ => {
                return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "GGUF source version and byte order",
                ));
            }
        };
        let (elements, bytes) = quantization.storage();
        let geometry = if elements == 1 {
            SourceStorageGeometry::Bits((bytes * 8) as u32)
        } else {
            SourceStorageGeometry::Blocks { elements, bytes }
        };
        Ok(Self::source_only(
            container.into(),
            quantization.name().into(),
            1,
            match byte_order {
                GgufByteOrder::Little => SourceEndian::Little,
                GgufByteOrder::Big => SourceEndian::Big,
            },
            if quantization.is_intermediate() {
                SourceUse::Intermediate
            } else {
                SourceUse::Weight
            },
            geometry,
        ))
    }

    pub fn safetensors(dtype: SafetensorsDtype) -> Self {
        Self::source_only(
            "safetensors".into(),
            dtype.name().into(),
            1,
            SourceEndian::Little,
            SourceUse::Weight,
            SourceStorageGeometry::Bits(dtype.bit_width()),
        )
    }

    pub fn onnx(
        dtype: tenta_model_formats::onnx::Dtype,
        ir: u64,
        use_class: SourceUse,
    ) -> ModelRuntimeResult<Self> {
        if !dtype.supports_ir(ir) {
            return Err(ModelRuntimeRefusal::SourceGeometryInvalid("ONNX source IR"));
        }
        let geometry = match dtype.bits() {
            Some(bits) => SourceStorageGeometry::Bits(
                u32::try_from(bits)
                    .map_err(|_| ModelRuntimeRefusal::SourceGeometryInvalid("ONNX source width"))?,
            ),
            None => SourceStorageGeometry::ByteStrings,
        };
        Ok(Self::source_only(
            "onnx".into(),
            dtype.name().into(),
            ir as u32,
            match dtype.storage_endian() {
                tenta_model_formats::onnx::StorageEndian::Independent => SourceEndian::Independent,
                tenta_model_formats::onnx::StorageEndian::Little => SourceEndian::Little,
            },
            use_class,
            geometry,
        ))
    }

    pub fn bind_scalar(
        &mut self,
        registry: &tenta_quant::NumericRegistry,
        element: tenta_quant::ElementType,
        storage: Option<tenta_quant::RegisteredSemanticRef>,
    ) -> ModelRuntimeResult<()> {
        if matches!(
            element,
            tenta_quant::ElementType::Quantized(_) | tenta_quant::ElementType::Custom(_)
        ) {
            return Err(ModelRuntimeRefusal::SourceGeometryInvalid("scalar kind"));
        }
        let mut npy_kind = None;
        let alias = match (
            self.container.as_str(),
            self.spelling.as_str(),
            self.source_schema_profile,
            self.endian,
        ) {
            ("gguf/2", spelling, 1, SourceEndian::Little)
            | ("gguf/3", spelling, 1, SourceEndian::Little | SourceEndian::Big) => match spelling {
                "f16" => Some("fp16"),
                "bf16" => Some("bf16"),
                "f32" => Some("fp32"),
                "f64" => Some("fp64"),
                "i8" => Some("int8"),
                "i16" => Some("int16"),
                "i32" => Some("int32"),
                "i64" => Some("int64"),
                _ => {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "unresolved source numeric mapping",
                    ));
                }
            },
            ("safetensors", spelling, 1, SourceEndian::Little) => match spelling {
                "F32" | "C64" => Some("fp32"),
                "BF16" => Some("bf16"),
                "F64" => Some("fp64"),
                "F16" => Some("fp16"),
                "I8" => Some("int8"),
                "I16" => Some("int16"),
                "I32" => Some("int32"),
                "I64" => Some("int64"),
                "U8" => Some("uint8"),
                "U16" => Some("uint16"),
                "U32" => Some("uint32"),
                "U64" => Some("uint64"),
                "BOOL" => None,
                _ => {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "unresolved source numeric mapping",
                    ));
                }
            },
            ("npy/1.0" | "npy/2.0" | "npy/3.0", _, 1, _) => {
                use tenta_model_formats::npy::{ByteOrder, NpyEndian, StoredKind};
                let native = match self.endian {
                    SourceEndian::NativeLittle => Some(NpyEndian::Little),
                    SourceEndian::NativeBig => Some(NpyEndian::Big),
                    _ => None,
                };
                let dtype = tenta_model_formats::npy::stored_dtype(self.spelling.clone(), native)
                    .map_err(|_| {
                    ModelRuntimeRefusal::SourceGeometryInvalid("NPY scalar dtype")
                })?;
                let order = match dtype.order {
                    ByteOrder::Little => SourceEndian::Little,
                    ByteOrder::Big => SourceEndian::Big,
                    ByteOrder::Independent => SourceEndian::Independent,
                    ByteOrder::Native(NpyEndian::Little) => SourceEndian::NativeLittle,
                    ByteOrder::Native(NpyEndian::Big) => SourceEndian::NativeBig,
                };
                if order != self.endian {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "NPY scalar endian",
                    ));
                }
                npy_kind = Some(dtype.kind);
                match (dtype.kind, dtype.item_bytes) {
                    (StoredKind::Bool, 1) => None,
                    (StoredKind::Signed, 1) => Some("int8"),
                    (StoredKind::Signed, 2) => Some("int16"),
                    (StoredKind::Signed, 4) => Some("int32"),
                    (StoredKind::Signed, 8) => Some("int64"),
                    (StoredKind::Unsigned, 1) => Some("uint8"),
                    (StoredKind::Unsigned, 2) => Some("uint16"),
                    (StoredKind::Unsigned, 4) => Some("uint32"),
                    (StoredKind::Unsigned, 8) => Some("uint64"),
                    (StoredKind::Float, 2) => Some("fp16"),
                    (StoredKind::Float, 4) | (StoredKind::Complex, 8) => Some("fp32"),
                    (StoredKind::Float, 8) => Some("fp64"),
                    _ => {
                        return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                            "unresolved source numeric mapping",
                        ));
                    }
                }
            }
            _ => {
                return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "unresolved source numeric mapping",
                ));
            }
        };
        let standard = tenta_quant::NumericRegistry::with_standard_formats()
            .map_err(ModelRuntimeRefusal::Numeric)?;
        match (alias, &element, &storage) {
            (Some(name), tenta_quant::ElementType::Float(value), Some(reference)) => {
                if self.spelling == "C64"
                    || npy_kind == Some(tenta_model_formats::npy::StoredKind::Complex)
                {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "source numeric kind",
                    ));
                }
                let expected = tenta_quant::standard_alias(&standard, name)
                    .map_err(ModelRuntimeRefusal::Numeric)?;
                if value.id() != &expected || reference.id() != &expected {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "source numeric identity",
                    ));
                }
                standard
                    .resolve_ref(reference)
                    .map_err(ModelRuntimeRefusal::Numeric)?;
            }
            (Some(name), tenta_quant::ElementType::Integer(value), Some(reference)) => {
                let expected = tenta_quant::standard_alias(&standard, name)
                    .map_err(ModelRuntimeRefusal::Numeric)?;
                if value.id() != &expected || reference.id() != &expected {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "source numeric identity",
                    ));
                }
                standard
                    .resolve_ref(reference)
                    .map_err(ModelRuntimeRefusal::Numeric)?;
            }
            (Some("fp32"), tenta_quant::ElementType::Complex(value), Some(reference))
                if self.spelling == "C64"
                    || npy_kind == Some(tenta_model_formats::npy::StoredKind::Complex) =>
            {
                let expected = tenta_quant::standard_alias(&standard, "fp32")
                    .map_err(ModelRuntimeRefusal::Numeric)?;
                if value.id() != &expected || reference.id() != &expected {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "source numeric identity",
                    ));
                }
                standard
                    .resolve_ref(reference)
                    .map_err(ModelRuntimeRefusal::Numeric)?;
            }
            (None, tenta_quant::ElementType::Boolean, None) => {}
            _ => {
                return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "source numeric kind",
                ));
            }
        }
        let resolved = registry
            .resolve_element(&element)
            .map_err(ModelRuntimeRefusal::Numeric)?;
        let (id, bits) = match (&element, resolved) {
            (tenta_quant::ElementType::Float(value), tenta_quant::ResolvedElement::Float(body)) => {
                (Some(value.id()), u32::from(body.storage_bits()))
            }
            (
                tenta_quant::ElementType::Integer(value),
                tenta_quant::ResolvedElement::Integer(body),
            ) => (Some(value.id()), u32::from(body.storage_bits())),
            (
                tenta_quant::ElementType::Complex(value),
                tenta_quant::ResolvedElement::Complex { component },
            ) => (Some(value.id()), u32::from(component.storage_bits()) * 2),
            (tenta_quant::ElementType::Boolean, tenta_quant::ResolvedElement::Boolean) => (None, 8),
            _ => {
                return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "scalar body kind",
                ));
            }
        };
        match (id, &storage) {
            (Some(id), Some(reference)) if id == reference.id() => {
                registry
                    .resolve_ref(reference)
                    .map_err(ModelRuntimeRefusal::Numeric)?;
            }
            (None, None) => {}
            _ => {
                return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "scalar body association",
                ));
            }
        }
        if self.geometry != SourceStorageGeometry::Bits(bits) {
            return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "scalar storage width",
            ));
        }
        self.value = SourceValueIdentity::Scalar(element);
        self.storage = storage;
        Ok(())
    }

    pub fn bind_encoded_storage(
        &mut self,
        registry: &tenta_quant::NumericRegistry,
        storage: tenta_quant::RegisteredSemanticRef,
    ) -> ModelRuntimeResult<()> {
        if self.layout.is_some() || self.parameters.is_some() {
            return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "dependent block layout",
            ));
        }
        let alias = match (
            self.container.as_str(),
            self.spelling.as_str(),
            self.source_schema_profile,
            self.endian,
        ) {
            ("gguf/2" | "gguf/3", "q4-0", 1, SourceEndian::Little) => "gguf-q4-0",
            ("gguf/2" | "gguf/3", "q5-0", 1, SourceEndian::Little) => "gguf-q5-0",
            ("gguf/2" | "gguf/3", "q8-0", 1, SourceEndian::Little) => "gguf-q8-0",
            ("gguf/2" | "gguf/3", "q4-1", 1, SourceEndian::Little) => "gguf-q4-1",
            ("gguf/2" | "gguf/3", "q5-1", 1, SourceEndian::Little) => "gguf-q5-1",
            ("gguf/2" | "gguf/3", "q4-k", 1, SourceEndian::Little) => "gguf-q4-k",
            ("gguf/2" | "gguf/3", "q5-k", 1, SourceEndian::Little) => "gguf-q5-k",
            ("gguf/2" | "gguf/3", "q6-k", 1, SourceEndian::Little) => "gguf-q6-k",
            ("gguf/2" | "gguf/3", "q2-k", 1, SourceEndian::Little) => "gguf-q2-k",
            ("gguf/2" | "gguf/3", "q3-k", 1, SourceEndian::Little) => "gguf-q3-k",
            ("gguf/2" | "gguf/3", "iq4-nl", 1, SourceEndian::Little) => "gguf-iq4-nl",
            ("gguf/2" | "gguf/3", "iq4-xs", 1, SourceEndian::Little) => "gguf-iq4-xs",
            ("gguf/2" | "gguf/3", "iq2-xxs", 1, SourceEndian::Little) => "gguf-iq2-xxs",
            ("gguf/2" | "gguf/3", "iq2-xs", 1, SourceEndian::Little) => "gguf-iq2-xs",
            ("gguf/2" | "gguf/3", "iq2-s", 1, SourceEndian::Little) => "gguf-iq2-s",
            ("gguf/2" | "gguf/3", "iq3-xxs", 1, SourceEndian::Little) => "gguf-iq3-xxs",
            ("gguf/2" | "gguf/3", "iq3-s", 1, SourceEndian::Little) => "gguf-iq3-s",
            ("gguf/2" | "gguf/3", "iq1-s", 1, SourceEndian::Little) => "gguf-iq1-s",
            ("gguf/2" | "gguf/3", "iq1-m", 1, SourceEndian::Little) => "gguf-iq1-m",
            ("gguf/2" | "gguf/3", "tq1-0", 1, SourceEndian::Little) => "gguf-tq1-0",
            ("gguf/2" | "gguf/3", "q1-0", 1, SourceEndian::Little) => "gguf-q1-0",
            ("gguf/2" | "gguf/3", "q2-0", 1, SourceEndian::Little) => "gguf-q2-0",
            ("gguf/2" | "gguf/3", "tq2-0", 1, SourceEndian::Little) => "gguf-tq2-0",
            ("gguf/2" | "gguf/3", "mxfp4", 1, SourceEndian::Little) => "gguf-mxfp4",
            ("gguf/2" | "gguf/3", "nvfp4", 1, SourceEndian::Little) => "gguf-nvfp4",
            _ => {
                return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "unresolved block source profile",
                ));
            }
        };
        let standard = tenta_quant::NumericRegistry::with_standard_formats()
            .map_err(ModelRuntimeRefusal::Numeric)?;
        let expected =
            tenta_quant::standard_alias(&standard, alias).map_err(ModelRuntimeRefusal::Numeric)?;
        if storage.id() != &expected {
            return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "block source identity",
            ));
        }
        standard
            .resolve_ref(&storage)
            .map_err(ModelRuntimeRefusal::Numeric)?;
        let body = registry
            .resolve_block_storage(&storage)
            .map_err(ModelRuntimeRefusal::Numeric)?;
        if self.geometry
            != (SourceStorageGeometry::Blocks {
                elements: body.block_elements(),
                bytes: body.block_bytes(),
            })
        {
            return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "block source geometry",
            ));
        }
        self.value = SourceValueIdentity::EncodedStorage(storage.clone());
        self.storage = Some(storage);
        Ok(())
    }

    /// Reconstructs declared block bits from borrowed bytes without proving artifact or model authority.
    pub fn decode_block<'a>(
        &'a self,
        registry: &tenta_quant::NumericRegistry,
        input: &[u8],
        offset: u64,
        output: &'a mut [u32],
        budget: &mut tenta_quant::BlockDecodeBudget,
    ) -> ModelRuntimeResult<tenta_quant::DecodedBlock<'a>> {
        if self.layout.is_some() || self.parameters.is_some() {
            return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "dependent block layout",
            ));
        }
        let reference = match (&self.value, &self.storage) {
            (SourceValueIdentity::EncodedStorage(value), Some(storage)) if value == storage => {
                storage
            }
            _ => {
                return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "unresolved block value",
                ));
            }
        };
        let order = match self.endian {
            SourceEndian::Little => tenta_quant::ScalarByteOrder::Little,
            _ => {
                return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "unresolved block byte order",
                ));
            }
        };
        tenta_quant::decode_block(
            registry,
            reference,
            tenta_quant::BlockInput {
                bytes: input,
                offset,
                order,
            },
            output,
            budget,
        )
        .map_err(ModelRuntimeRefusal::Numeric)
    }

    /// Extracts checked borrowed scalar bits without proving artifact affiliation or model authority.
    pub fn decode_scalar<'a>(
        &'a self,
        registry: &tenta_quant::NumericRegistry,
        input: &[u8],
        offset: u64,
        budget: &mut tenta_quant::ScalarDecodeBudget,
    ) -> ModelRuntimeResult<tenta_quant::DecodedScalar<'a>> {
        if self.layout.is_some() || self.parameters.is_some() {
            return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "dependent scalar layout",
            ));
        }
        let element = match &self.value {
            SourceValueIdentity::Scalar(element) => element,
            _ => {
                return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "unresolved scalar value",
                ));
            }
        };
        let order = match self.endian {
            SourceEndian::Little | SourceEndian::NativeLittle => {
                tenta_quant::ScalarByteOrder::Little
            }
            SourceEndian::Big | SourceEndian::NativeBig => tenta_quant::ScalarByteOrder::Big,
            SourceEndian::Independent if self.geometry == SourceStorageGeometry::Bits(8) => {
                tenta_quant::ScalarByteOrder::Little
            }
            _ => {
                return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "scalar byte order",
                ));
            }
        };
        tenta_quant::decode_scalar(
            registry,
            element,
            self.storage.as_ref(),
            tenta_quant::ScalarInput {
                bytes: input,
                offset,
                order,
            },
            budget,
        )
        .map_err(ModelRuntimeRefusal::Numeric)
    }

    pub fn container(&self) -> &str {
        &self.container
    }
    pub fn spelling(&self) -> &str {
        &self.spelling
    }
    pub const fn geometry(&self) -> SourceStorageGeometry {
        self.geometry
    }
    pub const fn value_identity(&self) -> &SourceValueIdentity {
        &self.value
    }

    pub const fn source_schema_profile(&self) -> u32 {
        self.source_schema_profile
    }
    pub const fn endian(&self) -> SourceEndian {
        self.endian
    }
    pub const fn use_class(&self) -> SourceUse {
        self.use_class
    }
    pub const fn storage_reference(&self) -> Option<&tenta_quant::RegisteredSemanticRef> {
        self.storage.as_ref()
    }
    pub const fn layout_reference(&self) -> Option<&tenta_quant::RegisteredSemanticRef> {
        self.layout.as_ref()
    }
    pub const fn parameters(&self) -> Option<&(ContentHash, ContentHash)> {
        self.parameters.as_ref()
    }

    fn encode(&self, writer: &mut CanonicalWriter) -> ModelRuntimeResult<()> {
        writer.text(&self.container);
        writer.text(&self.spelling);
        writer.u32(self.source_schema_profile);
        writer.u32(self.endian as u32);
        writer.u32(self.use_class as u32);
        match &self.value {
            SourceValueIdentity::Scalar(element) => {
                writer.u32(0);
                writer.digest(
                    &tenta_quant::element_digest(element).map_err(ModelRuntimeRefusal::Numeric)?,
                );
            }
            SourceValueIdentity::EncodedStorage(reference) => {
                writer.u32(1);
                encode_source_ref(reference, writer);
            }
            SourceValueIdentity::SourceOnly => writer.u32(2),
        }
        match self.geometry {
            SourceStorageGeometry::Bits(bits) => {
                writer.u32(0);
                writer.u32(bits);
            }
            SourceStorageGeometry::Blocks { elements, bytes } => {
                writer.u32(1);
                writer.u64(elements);
                writer.u64(bytes);
            }
            SourceStorageGeometry::ByteStrings => writer.u32(2),
        }
        for reference in [&self.storage, &self.layout] {
            match reference {
                None => writer.u32(0),
                Some(reference) => {
                    writer.u32(1);
                    encode_source_ref(reference, writer);
                }
            }
        }
        match &self.parameters {
            None => writer.u32(0),
            Some((schema, body)) => {
                writer.u32(1);
                writer.digest(schema);
                writer.digest(body);
            }
        }
        Ok(())
    }
}

impl fmt::Display for SourceEncoding {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}:{}", self.container, self.spelling)
    }
}

fn encode_source_ref(reference: &tenta_quant::RegisteredSemanticRef, writer: &mut CanonicalWriter) {
    let id = reference.id();
    writer.text(id.namespace().as_str());
    writer.text(id.name().as_str());
    writer.u32(id.version().get());
    writer.digest(id.schema_hash());
    writer.digest(reference.body_hash());
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceRange {
    pub artifact: u32,
    pub offset: u64,
    pub length: u64,
}

impl SourceRange {
    fn end(self) -> ModelRuntimeResult<u64> {
        self.offset
            .checked_add(self.length)
            .ok_or(ModelRuntimeRefusal::ArithmeticOverflow {
                site: ModelArithmeticSite::TensorByteLength,
            })
    }
    fn encode(self, writer: &mut CanonicalWriter) {
        writer.u32(self.artifact);
        writer.u64(self.offset);
        writer.u64(self.length);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceTraversal {
    C,
    Fortran,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitOrder {
    LowFirst,
    HighFirst,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackedBoundary {
    WholeBytes,
    FinalBytePadding,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaddingPolicy {
    Preserve,
    RequireZero,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireScalarEncoding {
    Int32,
    Int64,
    Uint64,
    Fixed32,
    Fixed64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireValueChunk {
    pub encoded_field: SourceRange,
    pub value_bytes: SourceRange,
    pub field_number: u32,
    pub wire_type: u32,
    pub wire_order: u64,
    pub scalar_encoding: WireScalarEncoding,
    pub slot_count: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseIndexLayout {
    Linear,
    Coordinates,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SourcePayload {
    Dense {
        range: SourceRange,
        element_bytes: u64,
        traversal: SourceTraversal,
    },
    Blocks {
        range: SourceRange,
        block_elements: u64,
        block_bytes: u64,
        logical_axis: u32,
        row_elements: u64,
        row_bytes: u64,
    },
    WireList {
        chunks: Vec<WireValueChunk>,
        slots: u64,
        components_per_element: u32,
        elements_per_slot: u32,
    },
    ByteStrings {
        items: Vec<SourceRange>,
    },
    Empty,
    Sparse {
        values: Box<SourceTensorDescriptor>,
        indices: Box<SourceTensorDescriptor>,
        index_layout: SparseIndexLayout,
    },
    BitPacked {
        range: SourceRange,
        element_bits: u32,
        bit_strides: Vec<u64>,
        bit_order: BitOrder,
        boundary: PackedBoundary,
        final_byte_valid_bits: u32,
        padding: PaddingPolicy,
    },
}

impl SourcePayload {
    pub fn contiguous(
        encoding: &SourceEncoding,
        dimensions: &[u64],
        order: TensorDimensionOrder,
        range: SourceRange,
    ) -> ModelRuntimeResult<Self> {
        let traversal = if order == TensorDimensionOrder::OutermostFirst {
            SourceTraversal::C
        } else {
            SourceTraversal::Fortran
        };
        if dimensions.contains(&0) {
            return Ok(Self::Empty);
        }
        match encoding.geometry() {
            SourceStorageGeometry::Bits(bits) => {
                if bits == 0 || bits % 8 != 0 {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "byte source width",
                    ));
                }
                Ok(Self::Dense {
                    range,
                    element_bytes: u64::from(bits / 8),
                    traversal,
                })
            }
            SourceStorageGeometry::Blocks { elements, bytes } => {
                if dimensions.is_empty() || elements == 0 || bytes == 0 {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "block source controls",
                    ));
                }
                let logical_axis = if order == TensorDimensionOrder::OutermostFirst {
                    dimensions.len() - 1
                } else {
                    0
                };
                let row_elements = *dimensions.get(logical_axis).ok_or(
                    ModelRuntimeRefusal::SourceGeometryInvalid("block source controls"),
                )?;
                if row_elements % elements != 0 {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "block source row",
                    ));
                }
                let row_bytes = (row_elements / elements).checked_mul(bytes).ok_or(
                    ModelRuntimeRefusal::ArithmeticOverflow {
                        site: ModelArithmeticSite::TensorByteLength,
                    },
                )?;
                Ok(Self::Blocks {
                    range,
                    block_elements: elements,
                    block_bytes: bytes,
                    logical_axis: logical_axis as u32,
                    row_elements,
                    row_bytes,
                })
            }
            SourceStorageGeometry::ByteStrings => Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "variable byte source requires item ranges",
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SidecarRole {
    Code,
    Scale,
    Bias,
    ZeroPoint,
    GlobalScale,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceSidecarBinding {
    pub role: SidecarRole,
    pub tensor_name: String,
    pub group_axis: Option<u32>,
    pub group_size: Option<u64>,
    pub binding_semantic: Option<tenta_quant::RegisteredSemanticRef>,
    pub parameters: Option<(ContentHash, ContentHash)>,
}

/// Declarations become checked source facts through the original registry's bounded validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceTensorDescriptor {
    name: String,
    dimensions: Vec<u64>,
    dimension_order: TensorDimensionOrder,
    encoding: SourceEncoding,
    payload: SourcePayload,
    sidecars: Vec<SourceSidecarBinding>,
}

impl SourceTensorDescriptor {
    pub fn new(
        name: String,
        dimensions: Vec<u64>,
        dimension_order: TensorDimensionOrder,
        encoding: SourceEncoding,
        payload: SourcePayload,
        sidecars: Vec<SourceSidecarBinding>,
    ) -> Self {
        Self {
            name,
            dimensions,
            dimension_order,
            encoding,
            payload,
            sidecars,
        }
    }
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn dimensions(&self) -> &[u64] {
        &self.dimensions
    }
    pub const fn dimension_order(&self) -> TensorDimensionOrder {
        self.dimension_order
    }
    pub fn canonical_dimensions(&self) -> Vec<u64> {
        match self.dimension_order {
            TensorDimensionOrder::OutermostFirst => self.dimensions.clone(),
            TensorDimensionOrder::InnermostFirst => self.dimensions.iter().rev().copied().collect(),
        }
    }
    pub const fn source_encoding(&self) -> &SourceEncoding {
        &self.encoding
    }
    pub const fn payload(&self) -> &SourcePayload {
        &self.payload
    }
    pub fn sidecars(&self) -> &[SourceSidecarBinding] {
        &self.sidecars
    }
    pub fn elements(&self) -> ModelRuntimeResult<u64> {
        if self.dimensions.contains(&0) {
            return Ok(0);
        }
        self.dimensions.iter().try_fold(1u64, |n, extent| {
            n.checked_mul(*extent)
                .ok_or(ModelRuntimeRefusal::ArithmeticOverflow {
                    site: ModelArithmeticSite::TensorElementCount,
                })
        })
    }
    pub fn byte_len(&self) -> ModelRuntimeResult<u64> {
        match &self.payload {
            SourcePayload::Dense { range, .. }
            | SourcePayload::Blocks { range, .. }
            | SourcePayload::BitPacked { range, .. } => Ok(range.length),
            SourcePayload::Sparse {
                values, indices, ..
            } => values.byte_len()?.checked_add(indices.byte_len()?).ok_or(
                ModelRuntimeRefusal::ArithmeticOverflow {
                    site: ModelArithmeticSite::TensorByteLength,
                },
            ),
            SourcePayload::Empty => Ok(0),
            SourcePayload::WireList { chunks, .. } => chunks.iter().try_fold(0u64, |n, c| {
                n.checked_add(c.encoded_field.length).ok_or(
                    ModelRuntimeRefusal::ArithmeticOverflow {
                        site: ModelArithmeticSite::TensorByteLength,
                    },
                )
            }),
            SourcePayload::ByteStrings { items } => items.iter().try_fold(0u64, |n, r| {
                n.checked_add(r.length)
                    .ok_or(ModelRuntimeRefusal::ArithmeticOverflow {
                        site: ModelArithmeticSite::TensorByteLength,
                    })
            }),
        }
    }
    fn check_range(&self, range: SourceRange, artifacts: &[u64]) -> ModelRuntimeResult<()> {
        let length = artifacts.get(range.artifact as usize).ok_or(
            ModelRuntimeRefusal::SourceGeometryInvalid("artifact ordinal"),
        )?;
        if range.end()? > *length {
            return Err(ModelRuntimeRefusal::TensorOutOfArtifact {
                name: self.name.clone(),
            });
        }
        Ok(())
    }
    pub fn validate_source(&self, artifacts: &[u64]) -> ModelRuntimeResult<()> {
        if self.dimensions.len() > 64 || self.sidecars.len() > 16 {
            return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "source rank or sidecars",
            ));
        }
        if (self.name.is_empty() && self.encoding.use_class == SourceUse::Weight)
            || self.name.len() > 4096
            || self.encoding.container.is_empty()
            || self.encoding.container.len() > 4096
            || self.encoding.spelling.is_empty()
            || self.encoding.spelling.len() > 4096
            || self.encoding.source_schema_profile == 0
        {
            return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "source identity controls",
            ));
        }
        match self.encoding.geometry {
            SourceStorageGeometry::Bits(0)
            | SourceStorageGeometry::Blocks { elements: 0, .. }
            | SourceStorageGeometry::Blocks { bytes: 0, .. } => {
                return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "source storage geometry",
                ));
            }
            _ => {}
        }
        let n = self.elements()?;
        let multiply = |a: u64, b: u64| {
            a.checked_mul(b)
                .ok_or(ModelRuntimeRefusal::ArithmeticOverflow {
                    site: ModelArithmeticSite::TensorByteLength,
                })
        };
        match &self.payload {
            SourcePayload::Sparse {
                values,
                indices,
                index_layout,
            } => {
                if matches!(values.payload, SourcePayload::Sparse { .. })
                    || matches!(indices.payload, SourcePayload::Sparse { .. })
                    || !values.sidecars.is_empty()
                    || !indices.sidecars.is_empty()
                {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "sparse child source kind",
                    ));
                }
                if values.dimensions.len() != 1 {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "sparse values shape",
                    ));
                }
                let nnz = *values.dimensions.first().ok_or(
                    ModelRuntimeRefusal::SourceGeometryInvalid("sparse values shape"),
                )?;
                if nnz > n {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "sparse nonzero count",
                    ));
                }
                let expected_indices = match index_layout {
                    SparseIndexLayout::Linear => vec![nnz],
                    SparseIndexLayout::Coordinates => vec![nnz, self.dimensions.len() as u64],
                };
                let mut value_encoding = values.encoding.clone();
                value_encoding.use_class = self.encoding.use_class;
                let parent_dtype =
                    tenta_model_formats::onnx::dtype_from_name(&self.encoding.spelling).ok_or(
                        ModelRuntimeRefusal::SourceGeometryInvalid("sparse source dtype"),
                    )?;
                let parent_source = SourceEncoding::onnx(
                    parent_dtype,
                    u64::from(self.encoding.source_schema_profile),
                    self.encoding.use_class,
                )?;
                if self.encoding.container != "onnx"
                    || self.encoding.endian != parent_source.endian
                    || self.encoding.geometry != parent_source.geometry
                    || value_encoding != self.encoding
                    || indices.dimensions != expected_indices
                    || indices.encoding.container != "onnx"
                    || indices.encoding.spelling != "INT64"
                    || indices.encoding.source_schema_profile != self.encoding.source_schema_profile
                    || indices.encoding.endian != SourceEndian::Little
                    || indices.encoding.geometry != SourceStorageGeometry::Bits(64)
                    || indices.dimension_order != TensorDimensionOrder::OutermostFirst
                    || values.dimension_order != TensorDimensionOrder::OutermostFirst
                {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "sparse source association",
                    ));
                }
                values.validate_source(artifacts)?;
                indices.validate_source(artifacts)?;
            }
            SourcePayload::Empty => {
                if n != 0 {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "nonempty source",
                    ));
                }
            }
            SourcePayload::Dense {
                range,
                element_bytes,
                traversal,
            } => {
                self.check_range(*range, artifacts)?;
                let bits = u32::try_from(multiply(*element_bytes, 8)?).map_err(|_| {
                    ModelRuntimeRefusal::SourceGeometryInvalid("dense source width")
                })?;
                if *element_bytes == 0
                    || self.encoding.geometry != SourceStorageGeometry::Bits(bits)
                    || multiply(n, *element_bytes)? != range.length
                {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "dense source geometry",
                    ));
                }
                source_strides(&self.dimensions, *element_bytes, *traversal)?;
            }
            SourcePayload::Blocks {
                range,
                block_elements,
                block_bytes,
                logical_axis,
                row_elements,
                row_bytes,
            } => {
                self.check_range(*range, artifacts)?;
                if *block_elements == 0
                    || *block_bytes == 0
                    || self.encoding.geometry
                        != (SourceStorageGeometry::Blocks {
                            elements: *block_elements,
                            bytes: *block_bytes,
                        })
                    || self.dimensions.get(*logical_axis as usize) != Some(row_elements)
                    || row_elements % block_elements != 0
                    || multiply(row_elements / block_elements, *block_bytes)? != *row_bytes
                    || n % block_elements != 0
                    || multiply(n / block_elements, *block_bytes)? != range.length
                {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "block source geometry",
                    ));
                }
            }
            SourcePayload::BitPacked {
                range,
                element_bits,
                bit_strides,
                boundary,
                final_byte_valid_bits,
                ..
            } => {
                self.check_range(*range, artifacts)?;
                if *element_bits == 0
                    || self.encoding.geometry != SourceStorageGeometry::Bits(*element_bits)
                {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "bit source width",
                    ));
                }
                let bits = multiply(n, u64::from(*element_bits))?;
                let expected =
                    bits.checked_add(7)
                        .ok_or(ModelRuntimeRefusal::ArithmeticOverflow {
                            site: ModelArithmeticSite::TensorByteLength,
                        })?
                        / 8;
                if range.length != expected
                    || (*boundary == PackedBoundary::WholeBytes && bits % 8 != 0)
                    || *final_byte_valid_bits
                        != if bits == 0 {
                            0
                        } else if bits % 8 == 0 {
                            8
                        } else {
                            (bits % 8) as u32
                        }
                {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "bit source tail",
                    ));
                }
                if *bit_strides
                    != source_strides(
                        &self.dimensions,
                        u64::from(*element_bits),
                        SourceTraversal::C,
                    )?
                    && *bit_strides
                        != source_strides(
                            &self.dimensions,
                            u64::from(*element_bits),
                            SourceTraversal::Fortran,
                        )?
                {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "unregistered bit traversal",
                    ));
                }
            }
            SourcePayload::WireList {
                chunks,
                slots,
                components_per_element,
                elements_per_slot,
            } => {
                if chunks.len() > 65_536 || *components_per_element == 0 || *elements_per_slot == 0
                {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "wire source controls",
                    ));
                }
                let components = multiply(n, u64::from(*components_per_element))?;
                let expected = components
                    .checked_add(u64::from(*elements_per_slot) - 1)
                    .ok_or(ModelRuntimeRefusal::ArithmeticOverflow {
                        site: ModelArithmeticSite::TensorElementCount,
                    })?
                    / u64::from(*elements_per_slot);
                let mut total = 0u64;
                let mut prior: Option<&WireValueChunk> = None;
                for chunk in chunks {
                    self.check_range(chunk.encoded_field, artifacts)?;
                    self.check_range(chunk.value_bytes, artifacts)?;
                    if chunk.field_number == 0
                        || chunk.field_number > 536_870_911
                        || chunk.encoded_field.artifact != chunk.value_bytes.artifact
                        || chunk.value_bytes.offset < chunk.encoded_field.offset
                        || chunk.value_bytes.end()? > chunk.encoded_field.end()?
                    {
                        return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                            "wire source range",
                        ));
                    }
                    if let Some(old) = prior
                        && (chunk.wire_order <= old.wire_order
                            || chunk.encoded_field.artifact != old.encoded_field.artifact
                            || chunk.encoded_field.offset < old.encoded_field.end()?)
                    {
                        return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                            "wire source order",
                        ));
                    }
                    let width = match chunk.scalar_encoding {
                        WireScalarEncoding::Fixed32 => 4,
                        WireScalarEncoding::Fixed64 => 8,
                        _ => 0,
                    };
                    let matching_wire = match chunk.scalar_encoding {
                        WireScalarEncoding::Fixed32 => matches!(chunk.wire_type, 2 | 5),
                        WireScalarEncoding::Fixed64 => matches!(chunk.wire_type, 1 | 2),
                        WireScalarEncoding::Int32
                        | WireScalarEncoding::Int64
                        | WireScalarEncoding::Uint64 => matches!(chunk.wire_type, 0 | 2),
                    };
                    if !matching_wire
                        || (chunk.wire_type != 2 && chunk.slot_count != 1)
                        || (width != 0
                            && multiply(chunk.slot_count, width)? != chunk.value_bytes.length)
                    {
                        return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                            "wire source width",
                        ));
                    }
                    total = total.checked_add(chunk.slot_count).ok_or(
                        ModelRuntimeRefusal::ArithmeticOverflow {
                            site: ModelArithmeticSite::TensorElementCount,
                        },
                    )?;
                    prior = Some(chunk);
                }
                if total != *slots || *slots != expected {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "wire source slots",
                    ));
                }
            }
            SourcePayload::ByteStrings { items } => {
                if self.encoding.geometry != SourceStorageGeometry::ByteStrings
                    || items.len() > 65_536
                    || items.len() as u64 != n
                {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "byte string source geometry",
                    ));
                }
                for range in items {
                    self.check_range(*range, artifacts)?;
                }
            }
        }
        let mut keys = std::collections::BTreeSet::new();
        for sidecar in &self.sidecars {
            if sidecar.tensor_name.is_empty()
                || sidecar.tensor_name.len() > 4096
                || !keys.insert((sidecar.role as u32, sidecar.tensor_name.as_str()))
                || sidecar
                    .group_axis
                    .is_some_and(|axis| axis as usize >= self.dimensions.len())
                || sidecar.group_size == Some(0)
            {
                return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "sidecar source binding",
                ));
            }
        }
        Ok(())
    }
    pub fn source_facts_digest(&self) -> ModelRuntimeResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        self.encode(&mut writer)?;
        writer
            .hash(tenta_core_types::SchemaId::new(
                "source-tensor-description",
                1,
            )?)
            .map_err(ModelRuntimeRefusal::Security)
    }
    fn encode(&self, writer: &mut CanonicalWriter) -> ModelRuntimeResult<()> {
        writer.text(&self.name);
        writer.sequence(&self.dimensions, |w, d| w.u64(*d));
        writer.u32(
            if self.dimension_order == TensorDimensionOrder::OutermostFirst {
                0
            } else {
                1
            },
        );
        self.encoding.encode(writer)?;
        self.encode_payload(writer, false)?;
        self.encode_sidecars(writer, false);
        Ok(())
    }
    fn canonical_axis(&self, axis: u32) -> u32 {
        if self.dimension_order == TensorDimensionOrder::InnermostFirst {
            (self.dimensions.len() as u32)
                .saturating_sub(1)
                .saturating_sub(axis)
        } else {
            axis
        }
    }
    fn encode_sidecars(&self, writer: &mut CanonicalWriter, normalized: bool) {
        writer.list(self.sidecars.len());
        for binding in &self.sidecars {
            writer.u32(binding.role as u32);
            writer.text(&binding.tensor_name);
            match binding.group_axis {
                None => writer.u32(0),
                Some(axis) => {
                    writer.u32(1);
                    writer.u32(if normalized {
                        self.canonical_axis(axis)
                    } else {
                        axis
                    });
                }
            }
            match binding.group_size {
                None => writer.u32(0),
                Some(size) => {
                    writer.u32(1);
                    writer.u64(size);
                }
            }
            match &binding.binding_semantic {
                None => writer.u32(0),
                Some(reference) => {
                    writer.u32(1);
                    encode_source_ref(reference, writer);
                }
            }
            match &binding.parameters {
                None => writer.u32(0),
                Some((schema, body)) => {
                    writer.u32(1);
                    writer.digest(schema);
                    writer.digest(body);
                }
            }
        }
    }
    fn encode_payload(
        &self,
        writer: &mut CanonicalWriter,
        normalized: bool,
    ) -> ModelRuntimeResult<()> {
        let range = |writer: &mut CanonicalWriter, r: SourceRange| {
            if normalized {
                writer.u64(r.length);
            } else {
                r.encode(writer);
            }
        };
        let strides = |writer: &mut CanonicalWriter, mut values: Vec<u64>| {
            if normalized && self.dimension_order == TensorDimensionOrder::InnermostFirst {
                values.reverse();
            }
            writer.sequence(&values, |w, n| w.u64(*n));
        };
        match &self.payload {
            SourcePayload::Dense {
                range: r,
                element_bytes,
                traversal,
            } => {
                writer.u32(0);
                range(writer, *r);
                writer.u64(*element_bytes);
                if normalized {
                    strides(
                        writer,
                        source_strides(&self.dimensions, *element_bytes, *traversal)?,
                    );
                } else {
                    writer.u32(*traversal as u32);
                }
            }
            SourcePayload::Blocks {
                range: r,
                block_elements,
                block_bytes,
                logical_axis,
                row_elements,
                row_bytes,
            } => {
                writer.u32(1);
                range(writer, *r);
                writer.u64(*block_elements);
                writer.u64(*block_bytes);
                writer.u32(if normalized {
                    self.canonical_axis(*logical_axis)
                } else {
                    *logical_axis
                });
                writer.u64(*row_elements);
                writer.u64(*row_bytes);
            }
            SourcePayload::WireList {
                chunks,
                slots,
                components_per_element,
                elements_per_slot,
            } => {
                writer.u32(2);
                if normalized {
                    let mut runs: Vec<(WireScalarEncoding, u64)> = Vec::new();
                    for chunk in chunks {
                        if let Some((encoding, count)) = runs.last_mut()
                            && *encoding == chunk.scalar_encoding
                        {
                            *count = count.checked_add(chunk.slot_count).ok_or(
                                ModelRuntimeRefusal::ArithmeticOverflow {
                                    site: ModelArithmeticSite::TensorElementCount,
                                },
                            )?;
                            continue;
                        }
                        runs.push((chunk.scalar_encoding, chunk.slot_count));
                    }
                    writer.list(runs.len());
                    for (encoding, count) in runs {
                        writer.u32(encoding as u32);
                        writer.u64(count);
                    }
                } else {
                    writer.list(chunks.len());
                    for chunk in chunks {
                        chunk.encoded_field.encode(writer);
                        chunk.value_bytes.encode(writer);
                        writer.u32(chunk.field_number);
                        writer.u32(chunk.wire_type);
                        writer.u64(chunk.wire_order);
                        writer.u32(chunk.scalar_encoding as u32);
                        writer.u64(chunk.slot_count);
                    }
                }
                writer.u64(*slots);
                writer.u32(*components_per_element);
                writer.u32(*elements_per_slot);
            }
            SourcePayload::ByteStrings { items } => {
                writer.u32(3);
                writer.list(items.len());
                for item in items {
                    range(writer, *item);
                }
            }
            SourcePayload::Sparse {
                values,
                indices,
                index_layout,
            } => {
                writer.u32(6);
                writer.u32(*index_layout as u32);
                if normalized {
                    writer.sequence(&self.canonical_dimensions(), |writer, dimension| {
                        writer.u64(*dimension)
                    });
                    writer.u32(
                        if self.dimension_order == TensorDimensionOrder::OutermostFirst {
                            0
                        } else {
                            1
                        },
                    );
                    for child in [values.as_ref(), indices.as_ref()] {
                        child.encoding.encode(writer)?;
                        child.encode_payload(writer, true)?;
                        child.encode_sidecars(writer, true);
                    }
                } else {
                    values.encode(writer)?;
                    indices.encode(writer)?;
                }
            }
            SourcePayload::Empty => writer.u32(4),
            SourcePayload::BitPacked {
                range: r,
                element_bits,
                bit_strides,
                bit_order,
                boundary,
                final_byte_valid_bits,
                padding,
            } => {
                writer.u32(5);
                range(writer, *r);
                writer.u32(*element_bits);
                strides(writer, bit_strides.clone());
                writer.u32(*bit_order as u32);
                writer.u32(*boundary as u32);
                writer.u32(*final_byte_valid_bits);
                writer.u32(*padding as u32);
            }
        }
        Ok(())
    }
}

fn source_strides(
    dimensions: &[u64],
    width: u64,
    traversal: SourceTraversal,
) -> ModelRuntimeResult<Vec<u64>> {
    if dimensions.len() > 64 {
        return Err(ModelRuntimeRefusal::SourceGeometryInvalid("source rank"));
    }
    let mut strides = vec![0; dimensions.len()];
    let mut stride = width;
    for i in 0..dimensions.len() {
        let axis = if traversal == SourceTraversal::C {
            dimensions.len() - 1 - i
        } else {
            i
        };
        *strides
            .get_mut(axis)
            .ok_or(ModelRuntimeRefusal::SourceGeometryInvalid("source rank"))? = stride;
        let extent = *dimensions
            .get(axis)
            .ok_or(ModelRuntimeRefusal::SourceGeometryInvalid("source rank"))?;
        stride = stride
            .checked_mul(extent)
            .ok_or(ModelRuntimeRefusal::ArithmeticOverflow {
                site: ModelArithmeticSite::TensorByteLength,
            })?;
    }
    Ok(strides)
}

/// A declared artifact table; parsed hashes and caller hashes remain identity values, not receipts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SourceTransformIdentity {
    Registered(tenta_quant::RegisteredSemanticRef),
    SourceOnly {
        container: String,
        spelling: String,
        source_schema_profile: u32,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceDerivation {
    pub inputs: Vec<SourceRange>,
    pub transform: SourceTransformIdentity,
    pub parameters: Option<(ContentHash, ContentHash)>,
    pub declared_output_hash: Option<ContentHash>,
}

impl SourceDerivation {
    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.list(self.inputs.len());
        for input in &self.inputs {
            input.encode(writer);
        }
        match &self.transform {
            SourceTransformIdentity::Registered(reference) => {
                writer.u32(0);
                encode_source_ref(reference, writer);
            }
            SourceTransformIdentity::SourceOnly {
                container,
                spelling,
                source_schema_profile,
            } => {
                writer.u32(1);
                writer.text(container);
                writer.text(spelling);
                writer.u32(*source_schema_profile);
            }
        }
        match &self.parameters {
            None => writer.u32(0),
            Some((schema, body)) => {
                writer.u32(1);
                writer.digest(schema);
                writer.digest(body);
            }
        }
        match &self.declared_output_hash {
            None => writer.u32(0),
            Some(hash) => {
                writer.u32(1);
                writer.digest(hash);
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceArtifactFact {
    pub ordinal: u32,
    pub role: u32,
    pub relative_locator: String,
    pub archive_member: Option<String>,
    pub format: WeightArtifactFormat,
    pub byte_length: u64,
    pub declared_hash: Option<ContentHash>,
    pub derivation: Option<SourceDerivation>,
}

pub fn source_artifact_facts_digest(
    artifacts: &[SourceArtifactFact],
) -> ModelRuntimeResult<ContentHash> {
    if artifacts.len() > 65_536 {
        return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
            "artifact table size",
        ));
    }
    let mut sorted: Vec<&SourceArtifactFact> = artifacts.iter().collect();
    sorted.sort_by(|a, b| {
        (a.role, &a.relative_locator, &a.archive_member).cmp(&(
            b.role,
            &b.relative_locator,
            &b.archive_member,
        ))
    });
    let mut dependencies = vec![0usize; sorted.len()];
    let mut outputs = vec![Vec::<usize>::new(); sorted.len()];
    let mut total_inputs = 0usize;
    for (output, artifact) in sorted.iter().enumerate() {
        if let Some(derivation) = &artifact.derivation {
            if derivation.inputs.is_empty() || derivation.inputs.len() > 65_536 {
                return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "source derivation inputs",
                ));
            }
            total_inputs = total_inputs.checked_add(derivation.inputs.len()).ok_or(
                ModelRuntimeRefusal::SourceGeometryInvalid("source derivation count"),
            )?;
            if total_inputs > 65_536 {
                return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "source derivation count",
                ));
            }
            if let SourceTransformIdentity::SourceOnly {
                container,
                spelling,
                source_schema_profile,
            } = &derivation.transform
                && (container.is_empty()
                    || container.len() > 4096
                    || spelling.is_empty()
                    || spelling.len() > 4096
                    || *source_schema_profile == 0)
            {
                return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "source transform profile",
                ));
            }
            for input in &derivation.inputs {
                let source = sorted.get(input.artifact as usize).ok_or(
                    ModelRuntimeRefusal::SourceGeometryInvalid("source derivation ordinal"),
                )?;
                if input.end()? > source.byte_length {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "source derivation extent",
                    ));
                }
                let degree = dependencies.get_mut(output).ok_or(
                    ModelRuntimeRefusal::SourceGeometryInvalid("source derivation ordinal"),
                )?;
                *degree =
                    degree
                        .checked_add(1)
                        .ok_or(ModelRuntimeRefusal::SourceGeometryInvalid(
                            "source derivation degree",
                        ))?;
                outputs
                    .get_mut(input.artifact as usize)
                    .ok_or(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "source derivation ordinal",
                    ))?
                    .push(output);
            }
        }
    }
    let mut ready = std::collections::VecDeque::new();
    for (ordinal, count) in dependencies.iter().enumerate() {
        if *count == 0 {
            ready.push_back(ordinal);
        }
    }
    let mut visited = 0usize;
    while let Some(input) = ready.pop_front() {
        visited += 1;
        for output in outputs
            .get(input)
            .ok_or(ModelRuntimeRefusal::SourceGeometryInvalid(
                "source derivation ordinal",
            ))?
        {
            let degree =
                dependencies
                    .get_mut(*output)
                    .ok_or(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "source derivation ordinal",
                    ))?;
            *degree = degree
                .checked_sub(1)
                .ok_or(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "source derivation degree",
                ))?;
            if *degree == 0 {
                ready.push_back(*output);
            }
        }
    }
    if visited != sorted.len() {
        return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
            "source derivation cycle",
        ));
    }
    let mut writer = CanonicalWriter::new();
    writer.list(sorted.len());
    let mut prior: Option<&SourceArtifactFact> = None;
    for (ordinal, artifact) in sorted.into_iter().enumerate() {
        let portable_key = |key: &str| {
            !key.is_empty()
                && !key.starts_with('/')
                && !key.contains(['\\', ':', '\0'])
                && !key
                    .split('/')
                    .any(|part| part.is_empty() || matches!(part, "." | ".."))
        };
        if artifact.ordinal as usize != ordinal
            || artifact.role > 7
            || !portable_key(&artifact.relative_locator)
            || artifact
                .archive_member
                .as_deref()
                .is_some_and(|member| !portable_key(member))
        {
            return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "artifact source key",
            ));
        }
        if let Some(old) = prior
            && old.role == artifact.role
            && old.relative_locator == artifact.relative_locator
            && old.archive_member == artifact.archive_member
        {
            return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "duplicate source artifact",
            ));
        }
        writer.u32(artifact.ordinal);
        writer.u32(artifact.role);
        writer.text(&artifact.relative_locator);
        match &artifact.archive_member {
            None => writer.u32(0),
            Some(member) => {
                writer.u32(1);
                writer.text(member);
            }
        }
        artifact.format.encode(&mut writer);
        writer.u64(artifact.byte_length);
        match &artifact.declared_hash {
            None => writer.u32(0),
            Some(hash) => {
                writer.u32(1);
                writer.digest(hash);
            }
        }
        match &artifact.derivation {
            None => writer.u32(0),
            Some(derivation) => {
                writer.u32(1);
                derivation.encode(&mut writer);
            }
        }
        prior = Some(artifact);
    }
    writer
        .hash(tenta_core_types::SchemaId::new("source-artifact-set", 1)?)
        .map_err(ModelRuntimeRefusal::Security)
}

/// A container this crate can read tensors and metadata out of.
///
/// The trait is the seam every format meets the common path at. It reports rather than parses on
/// demand. Actual reader implementations validate their original container bytes; the public trait
/// itself carries declarations and cannot establish verified artifact or arithmetic authority.
pub trait WeightArtifactSource {
    /// Which container this is. Borrowed: each source stores its format once, when it is built
    /// (ONNX B1 decision D2), so reading it allocates nothing before a charge.
    fn format(&self) -> &WeightArtifactFormat;
    /// The content hash of the artifact's bytes.
    fn artifact_hash(&self) -> &ContentHash;
    /// The artifact's length in bytes, which every tensor extent is checked against.
    fn artifact_len(&self) -> u64;
    /// Declared source artifacts; no declaration establishes verified ownership. Borrowed and
    /// stored once by the source's constructor (decision D2), so their sizes are in hand.
    fn source_artifacts(&self) -> &[SourceArtifactFact];
    /// The metadata stage.
    fn metadata(&self) -> &ArtifactMetadata;
    /// Every tensor the container declares.
    fn tensors(&self) -> &[SourceTensorDescriptor];
}

/// A canonical tensor name: the name the architecture builder knows a weight by.
///
/// Not a `SemanticName`: canonical weight names carry dots and underscores (`blk.0.attn_q.weight`),
/// which that charset refuses. The charset here is the one those names actually use, and it still
/// refuses anything else — a name is untrusted input.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CanonicalTensorName(String);

impl CanonicalTensorName {
    /// Builds a canonical name, refusing anything outside `[a-z0-9._-]`.
    pub fn new(text: &str) -> ModelRuntimeResult<Self> {
        let legal = !text.is_empty()
            && text.len() <= 256
            && text.bytes().all(|byte| {
                byte.is_ascii_lowercase()
                    || byte.is_ascii_digit()
                    || byte == b'.'
                    || byte == b'_'
                    || byte == b'-'
            });
        if legal {
            Ok(Self(text.to_owned()))
        } else {
            Err(ModelRuntimeRefusal::TensorMappingMismatch {
                canonical_name: String::from("<malformed canonical tensor name>"),
            })
        }
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for CanonicalTensorName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// How one container spells the weights this tree names canonically.
///
/// The canonical vocabulary is the GGUF block spelling — `blk.0.attn_q.weight`, `output_norm.weight`
/// — because that is the spelling `tenta-architectures` already builds a graph from and the one
/// chapter 19's worked example uses. Choosing an existing vocabulary rather than inventing a third
/// one is deliberate: a third would need a translation on *both* sides and two tables that have to
/// agree.
///
/// The asymmetry between the two schemes is intentional and is the fail-closed part. Canonicalising
/// a GGUF name is validation, because it is already canonical. Canonicalising a Hugging Face module
/// path is a *translation*, and translations here are closed: a spelling the table does not carry
/// is [`ModelRuntimeRefusal::UnknownContainerTensorName`], never the name passed through unchanged.
/// A passthrough would produce a canonical mapping whose names look plausible and bind nothing,
/// which is precisely the heuristic attachment chapter 19 forbids.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CanonicalNameScheme {
    /// GGUF's `blk.{layer}.{module}` spelling. Canonical already; validated, not translated.
    GgufBlockNames,
    /// The Hugging Face module path a safetensors export carries, with or without a `model.` prefix.
    HuggingFaceModulePaths,
}

/// Per-layer Hugging Face module suffixes, and the canonical suffix each one means.
///
/// One row per module. The left column is what appears after `layers.{n}.`, the right is what
/// appears after `blk.{n}.`.
const HUGGING_FACE_LAYER_MODULES: &[(&str, &str)] = &[
    ("input_layernorm.weight", "attn_norm.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight"),
    ("self_attn.q_proj.bias", "attn_q.bias"),
    ("self_attn.k_proj.bias", "attn_k.bias"),
    ("self_attn.v_proj.bias", "attn_v.bias"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
];

/// Top-level Hugging Face names, and the canonical name each one means.
///
/// The last two rows are `dflash`'s encoder head, which is the architecture the only complete
/// GGUF/safetensors pair on this host uses. They are written out rather than pattern-matched
/// because a pattern would also accept spellings no file has.
const HUGGING_FACE_TOP_LEVEL: &[(&str, &str)] = &[
    ("embed_tokens.weight", "token_embd.weight"),
    ("norm.weight", "output_norm.weight"),
    ("lm_head.weight", "output.weight"),
    ("encoder.fc.weight", "fc.weight"),
    ("encoder.output_norm_enc.weight", "enc.output_norm.weight"),
];

impl CanonicalNameScheme {
    /// The scheme's name, for a refusal that has to say which table did not know a spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GgufBlockNames => "gguf-block-names",
            Self::HuggingFaceModulePaths => "hugging-face-module-paths",
        }
    }

    /// Turns one container spelling into the canonical name it denotes.
    pub fn canonicalize(self, container_name: &str) -> ModelRuntimeResult<CanonicalTensorName> {
        match self {
            // Already canonical. `CanonicalTensorName::new` still runs, because a container name is
            // untrusted input and the charset is part of what canonical means.
            Self::GgufBlockNames => CanonicalTensorName::new(container_name),
            Self::HuggingFaceModulePaths => {
                let unknown = || ModelRuntimeRefusal::UnknownContainerTensorName {
                    scheme: self.as_str(),
                    name: container_name.to_owned(),
                };
                // Some exports prefix everything with `model.`; both spellings denote one weight.
                let name = container_name
                    .strip_prefix("model.")
                    .unwrap_or(container_name);
                if let Some(rest) = name.strip_prefix("layers.") {
                    let (index, module) = rest.split_once('.').ok_or_else(unknown)?;
                    // The index is validated rather than copied, so `layers.03.` and `layers.+7.`
                    // are refusals instead of a second canonical name for layer three. A leading
                    // zero is rejected explicitly: `parse` would accept it and two container names
                    // would canonicalise onto one weight.
                    let legal_index = !index.is_empty()
                        && index.bytes().all(|byte| byte.is_ascii_digit())
                        && (index == "0" || !index.starts_with('0'));
                    if !legal_index {
                        return Err(unknown());
                    }
                    let index: u32 = index.parse().map_err(|_| unknown())?;
                    let suffix = HUGGING_FACE_LAYER_MODULES
                        .iter()
                        .find(|(hugging_face, _)| *hugging_face == module)
                        .map(|(_, canonical)| *canonical)
                        .ok_or_else(unknown)?;
                    return CanonicalTensorName::new(&format!("blk.{index}.{suffix}"));
                }
                let canonical = HUGGING_FACE_TOP_LEVEL
                    .iter()
                    .find(|(hugging_face, _)| *hugging_face == name)
                    .map(|(_, canonical)| *canonical)
                    .ok_or_else(unknown)?;
                CanonicalTensorName::new(canonical)
            }
        }
    }
}

/// Canonical name to container name, for one component.
///
/// This is the half of a bundle's identity that survives a format swap: GGUF calls a weight
/// `blk.0.attn_q.weight` and a safetensors export calls it `model.layers.0.self_attn.q_proj.weight`,
/// and the bundle is the same bundle as long as the canonical names and their shapes agree.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CanonicalTensorMapping {
    entries: BTreeMap<CanonicalTensorName, String>,
}

impl CanonicalTensorMapping {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Maps one canonical name onto one container name, refusing a second mapping for either side.
    ///
    /// Both directions matter: two canonical names onto one source tensor would make the mapping
    /// ambiguous in the direction the graph builder reads it, and a canonical name mapped twice
    /// would make it ambiguous in the other.
    pub fn map(&mut self, canonical: CanonicalTensorName, source: &str) -> ModelRuntimeResult<()> {
        if self.entries.contains_key(&canonical) {
            return Err(ModelRuntimeRefusal::TensorMappingMismatch {
                canonical_name: canonical.as_str().to_owned(),
            });
        }
        if self.entries.values().any(|existing| existing == source) {
            return Err(ModelRuntimeRefusal::DuplicateSourceTensor {
                name: source.to_owned(),
            });
        }
        self.entries.insert(canonical, source.to_owned());
        Ok(())
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[must_use]
    pub fn source_of(&self, canonical: &CanonicalTensorName) -> Option<&str> {
        self.entries.get(canonical).map(String::as_str)
    }

    /// The canonical names this mapping declares, in canonical order.
    ///
    /// The semantic half on its own, which is what two containers of one model have in common and
    /// the only half [`Self::encode_semantic`] writes.
    pub fn canonical_names(&self) -> impl Iterator<Item = &CanonicalTensorName> {
        self.entries.keys()
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        let entries: Vec<(&CanonicalTensorName, &String)> = self.entries.iter().collect();
        writer.sequence(&entries, |writer, (canonical, source)| {
            writer.text(canonical.as_str());
            writer.text(source);
        });
    }

    /// The part of the mapping that is the bundle's semantic identity.
    ///
    /// Only the canonical names, not what the current container calls them. That is precisely why
    /// swapping GGUF for safetensors leaves the bundle's fingerprint alone: the source names change
    /// and the canonical names do not.
    pub(crate) fn encode_semantic(&self, writer: &mut CanonicalWriter) {
        let names: Vec<&CanonicalTensorName> = self.entries.keys().collect();
        writer.sequence(&names, |writer, name| writer.text(name.as_str()));
    }
}

/// The tensor registry stage: every tensor the container declares, by name, bounds-checked.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorRegistry {
    format: WeightArtifactFormat,
    artifact_hash: ContentHash,
    artifact_len: u64,
    source_artifacts: Vec<SourceArtifactFact>,
    metadata: ArtifactMetadata,
    tensors: BTreeMap<String, SourceTensorDescriptor>,
}

impl TensorRegistry {
    #[must_use]
    pub const fn format(&self) -> &WeightArtifactFormat {
        &self.format
    }

    #[must_use]
    pub const fn artifact_hash(&self) -> &ContentHash {
        &self.artifact_hash
    }

    #[must_use]
    pub const fn artifact_len(&self) -> u64 {
        self.artifact_len
    }

    #[must_use]
    pub fn source_artifacts(&self) -> &[SourceArtifactFact] {
        &self.source_artifacts
    }

    #[must_use]
    pub const fn metadata(&self) -> &ArtifactMetadata {
        &self.metadata
    }

    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&SourceTensorDescriptor> {
        self.tensors.get(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// The identity of the artifact *as read*: its format, its metadata and every tensor it
    /// declares, offsets included.
    ///
    /// This is deliberately not the bundle's semantic identity. Two containers that carry the same
    /// model produce different values here and the same
    /// [`ResolvedWeightMapping::canonical_shape_digest`], and the pair is what a format swap is
    /// checked with: the physical digest moves, the semantic one does not. Since this digest is the
    /// artifact *as read*, it keeps the container's declared dimension order and element encoding —
    /// that is the difference it exists to record.
    /// # Schema version
    ///
    /// Domain version **4** retains raw F32 and byte-string metadata identities, together with
    /// declared source artifact facts and neutral source encoding/payload/sidecar geometry.
    /// These hashes identify declarations; they do not grant
    /// verified artifact, arithmetic or model authority. The original primary artifact hash remains
    /// the independent input to the existing owner-authenticated binding path.
    pub fn digest(&self) -> ModelRuntimeResult<ContentHash> {
        let domain = tenta_core_types::SchemaId::new("weight-artifact-registry", 4)
            .map_err(ModelRuntimeRefusal::Core)?;
        let mut writer = CanonicalWriter::new();
        self.format.encode(&mut writer);
        writer.digest(&source_artifact_facts_digest(&self.source_artifacts)?);
        self.metadata.encode(&mut writer);
        let tensors: Vec<&SourceTensorDescriptor> = self.tensors.values().collect();
        writer.list(tensors.len());
        for descriptor in tensors {
            descriptor.encode(&mut writer)?;
        }
        writer.hash(domain).map_err(ModelRuntimeRefusal::Security)
    }
}

/// The canonical weight mapping stage: canonical names bound to the tensors that carry them.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedWeightMapping {
    format: WeightArtifactFormat,
    artifact_hash: ContentHash,
    entries: BTreeMap<CanonicalTensorName, SourceTensorDescriptor>,
}

impl ResolvedWeightMapping {
    #[must_use]
    pub const fn format(&self) -> &WeightArtifactFormat {
        &self.format
    }

    #[must_use]
    pub const fn artifact_hash(&self) -> &ContentHash {
        &self.artifact_hash
    }

    #[must_use]
    pub fn tensor(&self, canonical: &CanonicalTensorName) -> Option<&SourceTensorDescriptor> {
        self.entries.get(canonical)
    }

    pub fn entries(&self) -> impl Iterator<Item = (&CanonicalTensorName, &SourceTensorDescriptor)> {
        self.entries.iter()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Which canonical weights this artifact carries, and how big each one is.
    ///
    /// Three things the container decides are deliberately **not** in it:
    ///
    /// - the container's own names for the tensors, because the canonical names are the semantic
    ///   half and the container's spelling is not;
    /// - the container's dimension order, because GGUF and safetensors write opposite ends first
    ///   and the extents are normalised through [`SourceTensorDescriptor::canonical_dimensions`]
    ///   before they are written;
    /// - the element encoding, because a k-quantized derivative of a BF16 export has the same
    ///   weights at the same shapes stored differently. That difference is real and it is kept — in
    ///   [`Self::physical_encoding_digest`], not here.
    ///
    /// This is what chapter 19 means by "the canonical tensor mapping remains compatible", and it is the
    /// digest `weight_format_swap_preserves_bundle` compares. Two artifacts of one model in two
    /// containers produce one value here; that is a checkable claim, and
    /// `examples/format-pair-canonical.rs` checks it against a real pair on disk.
    ///
    /// # Schema version
    ///
    /// Domain version **2**. Version 1 wrote the container's declared dimension order and the
    /// quantization, so it could not agree across containers by construction. A version-1 digest
    /// taken before this change does not compare equal to a version-2 one — it refuses, because
    /// [`ContentHash::try_equals`] refuses across domains, and a refusal is the correct answer for
    /// a digest that was asking a different question.
    pub fn canonical_shape_digest(&self) -> ModelRuntimeResult<ContentHash> {
        let domain = tenta_core_types::SchemaId::new("model-canonical-weight-shape", 2)
            .map_err(ModelRuntimeRefusal::Core)?;
        let mut writer = CanonicalWriter::new();
        let entries: Vec<(&CanonicalTensorName, &SourceTensorDescriptor)> =
            self.entries.iter().collect();
        writer.sequence(&entries, |writer, (canonical, descriptor)| {
            writer.text(canonical.as_str());
            let canonical_dimensions = descriptor.canonical_dimensions();
            writer.sequence(&canonical_dimensions, |writer, extent| writer.u64(*extent));
        });
        writer.hash(domain).map_err(ModelRuntimeRefusal::Security)
    }

    /// Declared source-profile physical geometry of each canonical weight.
    ///
    /// Identity retains container, literal spelling, source profile, registered references,
    /// normalized storage layout, strides and sidecars. Absolute artifact placement is omitted.
    /// Dimensions can affect normalized strides, blocks and sparse coordinates; the canonical
    /// shape digest remains separate. Re-exporting under a different source profile can change
    /// this digest even when the registered numeric meaning is identical. This declaration hash
    /// proves neither equal values nor portable numeric equivalence.
    pub fn physical_encoding_digest(&self) -> ModelRuntimeResult<ContentHash> {
        let domain = tenta_core_types::SchemaId::new("model-physical-weight-encoding", 2)
            .map_err(ModelRuntimeRefusal::Core)?;
        let mut writer = CanonicalWriter::new();
        let entries: Vec<(&CanonicalTensorName, &SourceTensorDescriptor)> =
            self.entries.iter().collect();
        writer.list(entries.len());
        for (canonical, descriptor) in entries {
            writer.text(canonical.as_str());
            descriptor.encoding.encode(&mut writer)?;
            descriptor.encode_payload(&mut writer, true)?;
            descriptor.encode_sidecars(&mut writer, true);
        }
        writer.hash(domain).map_err(ModelRuntimeRefusal::Security)
    }
}

// The ordered path (ArtifactStage, ManifestStage, RegistryStage, MappedStage), the registry and
// mapping algorithms and the graph builder contract live in `load`, on the retained
// `ModelLoadBody`.

/// The one-artifact fact table of a single-file source: the primary artifact, ordinal 0, role 0,
/// declared by the source's own hash. Built once by the source's constructor (decision D2) with the
/// same values the accessor built on every call before.
fn single_primary_artifact(
    format: &WeightArtifactFormat,
    byte_length: u64,
    artifact_hash: &ContentHash,
) -> Vec<SourceArtifactFact> {
    vec![SourceArtifactFact {
        ordinal: 0,
        role: 0,
        relative_locator: "primary".into(),
        archive_member: None,
        format: format.clone(),
        byte_length,
        declared_hash: Some(artifact_hash.clone()),
        derivation: None,
    }]
}

// ---- the two readers this build has ------------------------------------------------------------

/// A GGUF document seen as a weight artifact source.
///
/// It takes the document by reference and copies out what the path needs. The document itself is
/// `tenta-model-formats`', including every bound and every refusal that produced it; nothing is
/// re-parsed here.
#[derive(Clone, Debug, PartialEq)]
pub struct GgufWeightSource {
    artifact_hash: ContentHash,
    artifact_len: u64,
    format: WeightArtifactFormat,
    artifacts: Vec<SourceArtifactFact>,
    metadata: ArtifactMetadata,
    tensors: Vec<SourceTensorDescriptor>,
}

impl GgufWeightSource {
    /// Reads a validated GGUF document into the common path's vocabulary.
    ///
    /// Tensor offsets are made absolute here, against `data_offset`, refusing a sum that would
    /// wrap — the document stores them relative and the registry checks them against the file
    /// length, so the two have to be in the same coordinates.
    pub fn of(document: &GgufDocument) -> ModelRuntimeResult<Self> {
        let domain = tenta_core_types::SchemaId::of_source("gguf-artifact")
            .map_err(ModelRuntimeRefusal::Core)?;
        let artifact_hash = ContentHash::new(domain, document.digest());
        let mut metadata = ArtifactMetadata::new();
        let mut usage = GgufMetadataUsage::new();
        for entry in document.metadata_entries() {
            usage.charge_strings(entry.key.len() as u64)?;
            if !matches!(&entry.value, MetadataValue::Array { .. }) {
                usage.charge_values(1)?;
            }
            let value = match &entry.value {
                MetadataValue::Unsigned(value) => MetadataScalar::Unsigned(*value),
                MetadataValue::Signed(value) => MetadataScalar::Signed(*value),
                MetadataValue::Float(value) => MetadataScalar::Float(*value),
                MetadataValue::Float32Bits(bits) => MetadataScalar::Float32Bits(*bits),
                MetadataValue::Bytes(bytes) => {
                    usage.charge_strings(bytes.len() as u64)?;
                    MetadataScalar::Bytes(bytes.clone())
                }
                MetadataValue::Bool(value) => MetadataScalar::Bool(*value),
                MetadataValue::String(value) => {
                    usage.charge_strings(value.len() as u64)?;
                    MetadataScalar::Text(value.clone())
                }
                // An array enters by the digest of its contents. `GgufDocument` retains the
                // elements unconditionally, so `None` here would mean "the file declares an array
                // and the reader lost it", which is a refusal rather than a value: the count and
                // the elements are one fact in that crate and must stay one fact here.
                MetadataValue::Array { .. } => {
                    let array = document.array(&entry.key).ok_or_else(|| {
                        ModelRuntimeRefusal::TensorMappingMismatch {
                            canonical_name: entry.key.clone(),
                        }
                    })?;
                    MetadataScalar::Array(gguf_metadata_array_digest(array, &mut usage)?)
                }
            };
            metadata.declare(&entry.key, value)?;
        }
        let data_offset = document.data_offset();
        let mut tensors = Vec::with_capacity(document.tensors().len());
        for descriptor in document.tensors() {
            let byte_offset = data_offset.checked_add(descriptor.relative_offset).ok_or(
                ModelRuntimeRefusal::ArithmeticOverflow {
                    site: ModelArithmeticSite::TensorByteLength,
                },
            )?;
            tensors.push({
                let name: String = descriptor.name.clone();
                let dimensions = descriptor.dimensions.clone();
                let order = // GGUF writes the fastest-varying extent first: `blk.0.attn_q.weight` is
                // `[6656, 4096]` where the safetensors export of the same weight is `[4096, 6656]`.
                // The convention is declared here, at the one seam that knows the container, and
                // nothing downstream has to remember it.
                TensorDimensionOrder::InnermostFirst;
                let encoding = SourceEncoding::gguf(
                    descriptor.quantization,
                    document.version(),
                    document.byte_order(),
                )?;
                let range = crate::weights::SourceRange {
                    artifact: 0,
                    offset: byte_offset,
                    length: descriptor.byte_len,
                };
                let payload = crate::weights::SourcePayload::contiguous(
                    &encoding,
                    &dimensions,
                    order,
                    range,
                )?;
                SourceTensorDescriptor::new(name, dimensions, order, encoding, payload, Vec::new())
            });
        }
        let format = WeightArtifactFormat::Gguf;
        let artifacts = single_primary_artifact(&format, document.file_len(), &artifact_hash);
        Ok(Self {
            artifact_hash,
            artifact_len: document.file_len(),
            format,
            artifacts,
            metadata,
            tensors,
        })
    }
}

impl WeightArtifactSource for GgufWeightSource {
    fn format(&self) -> &WeightArtifactFormat {
        &self.format
    }

    fn artifact_hash(&self) -> &ContentHash {
        &self.artifact_hash
    }

    fn artifact_len(&self) -> u64 {
        self.artifact_len
    }

    fn source_artifacts(&self) -> &[SourceArtifactFact] {
        &self.artifacts
    }

    fn metadata(&self) -> &ArtifactMetadata {
        &self.metadata
    }

    fn tensors(&self) -> &[SourceTensorDescriptor] {
        &self.tensors
    }
}

/// A safetensors document seen as a weight artifact source.
///
/// The mirror of [`GgufWeightSource`] and the same shape: it takes a validated document by
/// reference and copies out what the path needs. The header parse, its bounds and every refusal
/// that produced them are `tenta-model-formats`' (`TF-P02-035`); nothing is re-parsed here, and
/// this crate holds no second container parser.
///
/// `TF-P02-035` reported that the abstraction did not have to change to admit safetensors — every
/// field [`WeightArtifactSource`] asks for, [`SafetensorsDocument`] already reports. That turned out
/// to be right: this type is a translation, not a design.
#[derive(Clone, Debug, PartialEq)]
pub struct SafetensorsWeightSource {
    artifact_hash: ContentHash,
    artifact_len: u64,
    format: WeightArtifactFormat,
    artifacts: Vec<SourceArtifactFact>,
    metadata: ArtifactMetadata,
    tensors: Vec<SourceTensorDescriptor>,
}

impl SafetensorsWeightSource {
    /// Reads a validated safetensors document into the common path's vocabulary.
    ///
    /// Tensor offsets are made absolute against `data_offset`, refusing a sum that would wrap, for
    /// the same reason [`GgufWeightSource::of`] does it: the document stores them relative and the
    /// registry checks them against the file length, so the two have to be in one coordinate system.
    ///
    /// A safetensors header's `__metadata__` is a flat string-to-string map, so every entry is a
    /// [`MetadataScalar::Text`]. There is no array case to fold, and inventing one would be a
    /// second answer to a question this container does not ask.
    pub fn of(document: &SafetensorsDocument) -> ModelRuntimeResult<Self> {
        let domain = tenta_core_types::SchemaId::new("safetensors-artifact", 1)
            .map_err(ModelRuntimeRefusal::Core)?;
        let artifact_hash = ContentHash::new(domain, document.sha256());
        let mut metadata = ArtifactMetadata::new();
        for (key, value) in document.metadata_entries() {
            metadata.declare(key, MetadataScalar::Text(value.clone()))?;
        }
        let data_offset = document.data_offset();
        let mut tensors = Vec::with_capacity(document.tensors().len());
        for tensor in document.tensors() {
            let byte_offset = data_offset.checked_add(tensor.relative_offset).ok_or(
                ModelRuntimeRefusal::ArithmeticOverflow {
                    site: ModelArithmeticSite::TensorByteLength,
                },
            )?;
            tensors.push({
                let name: String = tensor.name.clone();
                let dimensions = tensor.shape.clone();
                let order = // safetensors writes the outermost extent first, which is the canonical order.
                TensorDimensionOrder::OutermostFirst;
                let encoding = SourceEncoding::safetensors(tensor.dtype);
                let range = crate::weights::SourceRange {
                    artifact: 0,
                    offset: byte_offset,
                    length: tensor.byte_len,
                };
                let payload = crate::weights::SourcePayload::contiguous(
                    &encoding,
                    &dimensions,
                    order,
                    range,
                )?;
                SourceTensorDescriptor::new(name, dimensions, order, encoding, payload, Vec::new())
            });
        }
        let format = WeightArtifactFormat::Safetensors;
        let artifacts = single_primary_artifact(&format, document.file_len(), &artifact_hash);
        Ok(Self {
            artifact_hash,
            artifact_len: document.file_len(),
            format,
            artifacts,
            metadata,
            tensors,
        })
    }
}

impl WeightArtifactSource for SafetensorsWeightSource {
    fn format(&self) -> &WeightArtifactFormat {
        &self.format
    }

    fn artifact_hash(&self) -> &ContentHash {
        &self.artifact_hash
    }

    fn artifact_len(&self) -> u64 {
        self.artifact_len
    }

    fn source_artifacts(&self) -> &[SourceArtifactFact] {
        &self.artifacts
    }

    fn metadata(&self) -> &ArtifactMetadata {
        &self.metadata
    }

    fn tensors(&self) -> &[SourceTensorDescriptor] {
        &self.tensors
    }
}

#[cfg(test)]
mod source_fact_wire_tests {
    use super::*;

    fn chunk(
        source: (u32, u64, u64, u64, u64),
        wire_type: u32,
        wire_order: u64,
        slots: u64,
    ) -> WireValueChunk {
        let (artifact, offset, length, value_offset, value_length) = source;
        WireValueChunk {
            encoded_field: SourceRange {
                artifact,
                offset,
                length,
            },
            value_bytes: SourceRange {
                artifact,
                offset: value_offset,
                length: value_length,
            },
            field_number: 4,
            wire_type,
            wire_order,
            scalar_encoding: WireScalarEncoding::Fixed32,
            slot_count: slots,
        }
    }

    fn descriptor(chunks: Vec<WireValueChunk>) -> SourceTensorDescriptor {
        SourceTensorDescriptor::new(
            "w".into(),
            vec![3],
            TensorDimensionOrder::OutermostFirst,
            SourceEncoding::source_only(
                "onnx".into(),
                "FLOAT".into(),
                1,
                SourceEndian::Little,
                SourceUse::Constant,
                SourceStorageGeometry::Bits(32),
            ),
            SourcePayload::WireList {
                chunks,
                slots: 3,
                components_per_element: 1,
                elements_per_slot: 1,
            },
            Vec::new(),
        )
    }

    fn hex(hash: &ContentHash) -> String {
        hash.digest()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    #[test]
    fn literal_wire_transcripts_preserve_source_framing_and_normalize_logical_mapping() {
        let descriptors = [
            descriptor(vec![chunk((0, 10, 14, 12, 12), 2, 0, 3)]),
            descriptor(vec![
                chunk((1, 90, 6, 92, 4), 2, 8, 1),
                chunk((1, 96, 10, 98, 8), 2, 9, 2),
            ]),
            descriptor(vec![
                chunk((0, 10, 5, 11, 4), 5, 0, 1),
                chunk((0, 15, 5, 16, 4), 5, 1, 1),
                chunk((0, 20, 5, 21, 4), 5, 2, 1),
            ]),
        ];
        assert_eq!(
            hex(&descriptors[0].source_facts_digest().unwrap()),
            "276d8c698fb0d97ba0ed20fb384a7c88ba54c5b9ebd0e25112f302e96e5990a6"
        );
        assert_eq!(
            hex(&descriptors[1].source_facts_digest().unwrap()),
            "19618be4f525589a4289efa590e6465ca2fe943e3b1fc0a5cfcd3c2ba833f5a5"
        );
        assert_eq!(
            hex(&descriptors[2].source_facts_digest().unwrap()),
            "bc381ebaf80965bc150be40cb35408bbe03b25fa0c168081407a3599cff409c1"
        );
        for source in &descriptors {
            source.validate_source(&[200, 200]).unwrap();
            let mut writer = CanonicalWriter::new();
            writer.list(1);
            writer.text("w");
            source.encoding.encode(&mut writer).unwrap();
            source.encode_payload(&mut writer, true).unwrap();
            source.encode_sidecars(&mut writer, true);
            let physical = writer
                .hash(tenta_core_types::SchemaId::new("model-physical-weight-encoding", 2).unwrap())
                .unwrap();
            assert_eq!(
                hex(&physical),
                "a322909213905a68471a1ba20ecb73f58d86e0b3ec7f9de787e08a4b082d5be0"
            );
        }
    }

    #[test]
    fn fixed32_source_geometry_refuses_false_fixed64_wire_framing() {
        let source = descriptor(vec![chunk((0, 10, 14, 12, 12), 1, 0, 3)]);
        assert_eq!(
            source.validate_source(&[200]),
            Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "wire source width"
            ))
        );
    }
}

#[cfg(test)]
mod source_fact_bit_tests {
    use super::*;

    fn source(artifact: u32, offset: u64) -> SourceTensorDescriptor {
        SourceTensorDescriptor::new(
            "w".into(),
            vec![2, 3],
            TensorDimensionOrder::OutermostFirst,
            SourceEncoding::source_only(
                "fixture".into(),
                "u4-source-only".into(),
                1,
                SourceEndian::Independent,
                SourceUse::SourceOnly,
                SourceStorageGeometry::Bits(4),
            ),
            SourcePayload::BitPacked {
                range: SourceRange {
                    artifact,
                    offset,
                    length: 3,
                },
                element_bits: 4,
                bit_strides: vec![12, 4],
                bit_order: BitOrder::LowFirst,
                boundary: PackedBoundary::WholeBytes,
                final_byte_valid_bits: 8,
                padding: PaddingPolicy::Preserve,
            },
            Vec::new(),
        )
    }

    fn hex(hash: &ContentHash) -> String {
        hash.digest()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    #[test]
    fn independently_frozen_bit_source_transcripts_prove_artifact_relocation_invariance() {
        let original = source(0, 7);
        let relocated = source(1, 99);
        assert_eq!(
            hex(&original.source_facts_digest().unwrap()),
            "e86ff487bae5ab3c7b666dec0555243c7979779ebea55fc84c56c92cc7ba21ab"
        );
        assert_eq!(
            hex(&relocated.source_facts_digest().unwrap()),
            "e73fcefd425f3152b3c09c9484c03d4feb07bafc32d03c7db642c9dd694aae0b"
        );
        for source in [&original, &relocated] {
            source.validate_source(&[200, 200]).unwrap();
            assert_eq!(
                source.source_encoding().value_identity(),
                &SourceValueIdentity::SourceOnly
            );
            let mut writer = CanonicalWriter::new();
            writer.list(1);
            writer.text("w");
            source.encoding.encode(&mut writer).unwrap();
            source.encode_payload(&mut writer, true).unwrap();
            source.encode_sidecars(&mut writer, true);
            let physical = writer
                .hash(tenta_core_types::SchemaId::new("model-physical-weight-encoding", 2).unwrap())
                .unwrap();
            assert_eq!(
                hex(&physical),
                "29dadae439bdb680c560e1a4b32424c3ea084cd5ce631a87836f8c383f4fc579"
            );
        }
    }

    #[test]
    fn frozen_physical_geometry_literals_distinguish_endian_layout_and_sidecar_meaning() {
        let base = source(0, 7);
        let mut endian = base.clone();
        endian.encoding.endian = SourceEndian::Big;
        let mut bit_order = base.clone();
        if let SourcePayload::BitPacked {
            bit_order: order, ..
        } = &mut bit_order.payload
        {
            *order = BitOrder::HighFirst;
        }
        let mut layout = base.clone();
        if let SourcePayload::BitPacked { bit_strides, .. } = &mut layout.payload {
            *bit_strides = vec![4, 8];
        }
        let mut variants = vec![base.clone(), endian, bit_order, layout];
        for (role, axis, size) in [
            (SidecarRole::Scale, 0, 2),
            (SidecarRole::Scale, 1, 2),
            (SidecarRole::Bias, 0, 2),
            (SidecarRole::Scale, 0, 3),
        ] {
            let mut descriptor = base.clone();
            descriptor.sidecars.push(SourceSidecarBinding {
                role,
                tensor_name: "scale".into(),
                group_axis: Some(axis),
                group_size: Some(size),
                binding_semantic: None,
                parameters: None,
            });
            variants.push(descriptor);
        }
        let expected = [
            "29dadae439bdb680c560e1a4b32424c3ea084cd5ce631a87836f8c383f4fc579",
            "f394476bbb4c13d8ad6b07a8a4f996ff79d8739224f57671462073d68eeea705",
            "bdbd0a534fb632ecbe0c1db8db6ad6fdbf72f4fedbaec3c00a1e8022f368f49d",
            "b30b4c84808e219685f84f9fcc82d97d6c9eb5b57aaa6d61ccf48fb84101fe42",
            "c24ae94b1758d2646a00a666bf03dafe4bf17e8a7e585d0c5e0655726f2362a0",
            "ddc93bc97980b08991f5ef23cb908ae5af4cb9976d5ea8086b1389ae3b0b33be",
            "e9599c99bf9e086eaa0b6ea116470a0b232cfa4241f51e0b0e4e02a4d51c3f80",
            "5308804ad01e7551ede7ebcc935c4c8e39f70e60a8c0013322103398f879c601",
        ];
        for (source, expected) in variants.iter().zip(expected) {
            source.validate_source(&[200]).unwrap();
            let mut writer = CanonicalWriter::new();
            writer.list(1);
            writer.text("w");
            source.encoding.encode(&mut writer).unwrap();
            source.encode_payload(&mut writer, true).unwrap();
            source.encode_sidecars(&mut writer, true);
            let physical = writer
                .hash(tenta_core_types::SchemaId::new("model-physical-weight-encoding", 2).unwrap())
                .unwrap();
            assert_eq!(hex(&physical), expected);
        }
    }

    #[test]
    fn literal_source_declaration_transcripts_cover_source_and_payload_fields() {
        let base = source(0, 7);
        let mut variants = vec![base.clone()];
        {
            let mut descriptor = base.clone();
            descriptor.name = "v".into();
            variants.push(descriptor);
        }
        {
            let mut descriptor = base.clone();
            descriptor.dimensions = vec![3, 2];
            variants.push(descriptor);
        }
        {
            let mut descriptor = base.clone();
            descriptor.dimension_order = TensorDimensionOrder::InnermostFirst;
            variants.push(descriptor);
        }
        {
            let mut descriptor = base.clone();
            descriptor.encoding.container = "future".into();
            variants.push(descriptor);
        }
        {
            let mut descriptor = base.clone();
            descriptor.encoding.spelling = "other-u4".into();
            variants.push(descriptor);
        }
        {
            let mut descriptor = base.clone();
            descriptor.encoding.source_schema_profile = 2;
            variants.push(descriptor);
        }
        {
            let mut descriptor = base.clone();
            descriptor.encoding.endian = SourceEndian::Big;
            variants.push(descriptor);
        }
        {
            let mut descriptor = base.clone();
            descriptor.encoding.use_class = SourceUse::Constant;
            variants.push(descriptor);
        }
        {
            let mut descriptor = base.clone();
            descriptor.encoding.geometry = SourceStorageGeometry::Bits(5);
            if let SourcePayload::BitPacked { element_bits, .. } = &mut descriptor.payload {
                *element_bits = 5;
            }
            variants.push(descriptor);
        }
        {
            let mut descriptor = base.clone();
            if let SourcePayload::BitPacked { range, .. } = &mut descriptor.payload {
                range.artifact = 1;
            }
            variants.push(descriptor);
        }
        {
            let mut descriptor = base.clone();
            if let SourcePayload::BitPacked { range, .. } = &mut descriptor.payload {
                range.offset = 99;
            }
            variants.push(descriptor);
        }
        {
            let mut descriptor = base.clone();
            if let SourcePayload::BitPacked { range, .. } = &mut descriptor.payload {
                range.length = 4;
            }
            variants.push(descriptor);
        }
        {
            let mut descriptor = base.clone();
            if let SourcePayload::BitPacked { bit_strides, .. } = &mut descriptor.payload {
                *bit_strides = vec![4, 8];
            }
            variants.push(descriptor);
        }
        {
            let mut descriptor = base.clone();
            if let SourcePayload::BitPacked { bit_order, .. } = &mut descriptor.payload {
                *bit_order = BitOrder::HighFirst;
            }
            variants.push(descriptor);
        }
        {
            let mut descriptor = base.clone();
            if let SourcePayload::BitPacked { boundary, .. } = &mut descriptor.payload {
                *boundary = PackedBoundary::FinalBytePadding;
            }
            variants.push(descriptor);
        }
        {
            let mut descriptor = base.clone();
            if let SourcePayload::BitPacked {
                final_byte_valid_bits,
                ..
            } = &mut descriptor.payload
            {
                *final_byte_valid_bits = 4;
            }
            variants.push(descriptor);
        }
        {
            let mut descriptor = base.clone();
            if let SourcePayload::BitPacked { padding, .. } = &mut descriptor.payload {
                *padding = PaddingPolicy::RequireZero;
            }
            variants.push(descriptor);
        }
        let expected = [
            "e86ff487bae5ab3c7b666dec0555243c7979779ebea55fc84c56c92cc7ba21ab",
            "97cb822252b7ea93eff5d875432da6c28aaa4efa8985fa2ece438c32faaa5481",
            "b29bfcf1cc2f71e2035cd20ecd550545647ef38939a1926332f2859bc106e24c",
            "c2b12ac57676fccfb903cc2793a765f9bdc334756d553a2b29821f404a52b18d",
            "9ec07c3dd032e57b93afa9665ca288dd3e07f0dae264b176b2af540b458095f5",
            "0169a1238aaf939c450d6580a61f9b8e0a79afe5af7280c5f559e4dd3e7bb33b",
            "9d9a779a07c0d369e47cf385d289734dfac1cc3133e70744523b9301de0d9c3e",
            "6c41a49a684b698191db48a4449b798ed8b38bc36275dfce14ac41e31b4ff17e",
            "0df0db20204b4cf62931501893126dda9dcbca72136c171ebd5078f5edaa5471",
            "d663463a3cfa22b01aeb5521c70b4b2770bcd9ccef686360f76d50a9d5be9ab0",
            "f2981c5c4c7270638fb439f59f89592de13613a403f5e6002a8652bc2c9b4b72",
            "2285d1fdd5ff4093a9ce71e6b9a2cd2cfd5898cd7dfbf727c1b2480a254a9ae8",
            "3319a333c14ca227da3d7c4f12d0bc03ba91019cfcd55f73df625d09869db963",
            "0e6d1072a322de57a800bbe71c5fd1b287dfd229cab77dd3f1b3fb8b68775b2e",
            "08290fc6350c95334c6c9a60d005f9f59274b4bb83ea4ad8b70e500c47413f08",
            "08c64b2d4d37750073720303a013faa43ce1d20928d5110df03bf5de78635410",
            "836b3bea3c88b57e5546d696f123a225721a6d5c9b53f3504d2c7992f2f7c234",
            "c563d59219f84506cabf7a9f409387d55a17993db33142a2520eb5285e3c5533",
        ];
        for (descriptor, expected) in variants.iter().zip(expected) {
            assert_eq!(hex(&descriptor.source_facts_digest().unwrap()), expected);
        }
        assert!(variants[9].validate_source(&[200]).is_err());
        assert!(variants[12].validate_source(&[200]).is_err());
        assert!(variants[16].validate_source(&[200]).is_err());
    }

    #[test]
    fn unmatched_block_geometry_remains_a_real_source_refusal() {
        let encoding = SourceEncoding::gguf(QuantizationType::Q4K, 3, GgufByteOrder::Little)
            .expect("declared GGUF source profile");
        let dimensions = vec![8, 16];
        assert_eq!(
            SourcePayload::contiguous(
                &encoding,
                &dimensions,
                TensorDimensionOrder::OutermostFirst,
                SourceRange {
                    artifact: 0,
                    offset: 0,
                    length: 144
                }
            ),
            Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "block source row"
            ))
        );
        let payload = SourcePayload::Blocks {
            range: SourceRange {
                artifact: 0,
                offset: 0,
                length: 144,
            },
            block_elements: 256,
            block_bytes: 144,
            logical_axis: 1,
            row_elements: 16,
            row_bytes: 144,
        };
        let source = SourceTensorDescriptor::new(
            "w".into(),
            dimensions,
            TensorDimensionOrder::OutermostFirst,
            encoding,
            payload,
            Vec::new(),
        );
        assert!(matches!(
            source.validate_source(&[4096]),
            Err(ModelRuntimeRefusal::SourceGeometryInvalid(_))
        ));
    }
}

#[cfg(test)]
mod source_artifact_fact_tests {
    use super::*;

    #[test]
    fn real_npz_member_derivation_literal_preserves_source_ranges_and_refuses_cycles() {
        let archive = SourceArtifactFact {
            ordinal: 0,
            role: 5,
            relative_locator: "archive.npz".into(),
            archive_member: None,
            format: WeightArtifactFormat::Vendor {
                vendor: SemanticName::new("numpy").unwrap(),
                format: SemanticName::new("npz").unwrap(),
                version: 1,
            },
            byte_length: 178,
            declared_hash: None,
            derivation: None,
        };
        let member = SourceArtifactFact {
            ordinal: 1,
            role: 6,
            relative_locator: "decoded/x.npy".into(),
            archive_member: Some("x.npy".into()),
            format: WeightArtifactFormat::Vendor {
                vendor: SemanticName::new("numpy").unwrap(),
                format: SemanticName::new("npy").unwrap(),
                version: 1,
            },
            byte_length: 129,
            declared_hash: None,
            derivation: Some(SourceDerivation {
                inputs: vec![SourceRange {
                    artifact: 0,
                    offset: 35,
                    length: 70,
                }],
                transform: SourceTransformIdentity::SourceOnly {
                    container: "npz".into(),
                    spelling: "deflate".into(),
                    source_schema_profile: 1,
                },
                parameters: None,
                declared_output_hash: None,
            }),
        };
        let digest = source_artifact_facts_digest(&[archive.clone(), member.clone()]).unwrap();
        let hex: String = digest
            .digest()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(
            hex,
            "3674e445aaf40a174c749f993c5b28b8649e3007a0a5d76fb0ad551c0143a6c4"
        );
        let mut cycle = member.clone();
        cycle.derivation.as_mut().unwrap().inputs = vec![SourceRange {
            artifact: 1,
            offset: 0,
            length: 1,
        }];
        assert_eq!(
            source_artifact_facts_digest(&[archive.clone(), cycle]),
            Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "source derivation cycle"
            ))
        );
        let mut escaped = member;
        escaped.derivation.as_mut().unwrap().inputs[0].offset = archive.byte_length;
        assert_eq!(
            source_artifact_facts_digest(&[archive, escaped]),
            Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "source derivation extent"
            ))
        );
    }

    #[test]
    fn independent_artifact_literal_sorts_declarations_without_creating_verified_authority() {
        let first = SourceArtifactFact {
            ordinal: 0,
            role: 0,
            relative_locator: "a.gguf".into(),
            archive_member: None,
            format: WeightArtifactFormat::Gguf,
            byte_length: 20,
            declared_hash: None,
            derivation: None,
        };
        let second = SourceArtifactFact {
            ordinal: 1,
            role: 1,
            relative_locator: "b.safetensors".into(),
            archive_member: None,
            format: WeightArtifactFormat::Safetensors,
            byte_length: 30,
            declared_hash: None,
            derivation: None,
        };
        let digest = source_artifact_facts_digest(&[first.clone(), second.clone()]).unwrap();
        let hex: String = digest
            .digest()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(
            hex,
            "dd5dd5e67e49b9e9aabdde33cb6a4cfb93872b11792c88f7e3b616eca7dc2875"
        );
        assert_eq!(
            digest,
            source_artifact_facts_digest(&[second.clone(), first.clone()]).unwrap()
        );
        let mut changed = second;
        changed.byte_length = 31;
        let digest = source_artifact_facts_digest(&[first.clone(), changed]).unwrap();
        let hex: String = digest
            .digest()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(
            hex,
            "f16d15fa0c92ed83ebf2b8867e0853a7eb3e6a3df72ea4ed99a3d2e23aadf555"
        );
        let mut escaped = first;
        escaped.archive_member = Some("../weights".into());
        assert_eq!(
            source_artifact_facts_digest(&[escaped]),
            Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "artifact source key"
            ))
        );
    }
}

#[cfg(test)]
mod registered_source_profile_tests {
    use super::*;

    fn hex(hash: &ContentHash) -> String {
        hash.digest()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    #[test]
    fn same_width_and_identity_cannot_substitute_the_registered_source_numeric_body() {
        let standard = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
        let id = tenta_quant::standard_alias(&standard, "fp32").unwrap();
        let descriptor = tenta_quant::NumericStorageDescriptor::validate(
            tenta_quant::NumericStorageDescriptorDraft {
                storage_bits: 32,
                signedness: tenta_quant::NumericSignedness::Signed,
                code: tenta_quant::NumericCodeDescriptor::IeeeFloat {
                    exponent_bits: 8,
                    mantissa_bits: 23,
                },
                scale: None,
                zero_point: tenta_quant::ZeroPointMode::Absent,
                block: None,
                exponent: None,
                rounding: tenta_quant::RoundingMode::TowardZero,
                saturation: tenta_quant::SaturationMode::Saturate,
            },
        )
        .unwrap();
        let roles = tenta_quant::NumericRoleSet::new(&[
            tenta_quant::NumericRole::Storage,
            tenta_quant::NumericRole::Compute,
            tenta_quant::NumericRole::Accumulator,
        ])
        .unwrap();
        let entry = tenta_quant::RegisteredSemantic::new(
            id.clone(),
            tenta_quant::SemanticBody::NumericFormat(tenta_quant::NumericFormat::new(
                descriptor, roles,
            )),
        );
        let reference = tenta_quant::RegisteredSemanticRef::of(&entry).unwrap();
        assert_eq!(
            hex(reference.body_hash()),
            "2073a870986bb34b18a08570f5c6a9d1ab1607897be3495917a90a83037a2945"
        );
        let mut alternative = tenta_quant::NumericRegistry::new();
        alternative.register(entry).unwrap();
        let mut encoding = SourceEncoding::gguf(QuantizationType::F32, 3, GgufByteOrder::Little)
            .expect("declared GGUF source profile");
        assert!(
            encoding
                .bind_scalar(
                    &alternative,
                    tenta_quant::ElementType::Float(tenta_quant::FloatType::new(id)),
                    Some(reference)
                )
                .is_err()
        );
        assert_eq!(encoding.value_identity(), &SourceValueIdentity::SourceOnly);
        assert!(encoding.storage.is_none());
    }

    #[test]
    fn actual_registered_f32_preserves_distinct_source_profile_physical_identities() {
        let registry = tenta_quant::NumericRegistry::with_standard_formats().unwrap();
        let id = tenta_quant::standard_alias(&registry, "fp32").unwrap();
        let reference =
            tenta_quant::RegisteredSemanticRef::of(registry.resolve(&id).unwrap()).unwrap();
        let element = tenta_quant::ElementType::Float(tenta_quant::FloatType::new(id));
        assert_eq!(
            hex(reference.body_hash()),
            "281c9c402c68f00793109321648c7b7fcb6c0cd6e8d59aea09f38fd01e733b2f"
        );
        assert_eq!(
            hex(&tenta_quant::element_digest(&element).unwrap()),
            "5ace532a0b131824f2508e702d0a6d49bae34475dec05ed0346fd117d74b0514"
        );
        let expected = [
            "220e10047d59fd281ac0db9e184b543d129670c6814ef0c136460d7bf43679fc",
            "9d35e70c394c8d549c4441459becac988ff20eda0a525c8e0a089305915ae483",
        ];
        for (mut encoding, expected) in [
            SourceEncoding::gguf(QuantizationType::F32, 3, GgufByteOrder::Little)
                .expect("declared GGUF source profile"),
            SourceEncoding::safetensors(SafetensorsDtype::F32),
        ]
        .into_iter()
        .zip(expected)
        {
            encoding
                .bind_scalar(&registry, element.clone(), Some(reference.clone()))
                .unwrap();
            let dimensions = vec![2, 3];
            let payload = SourcePayload::contiguous(
                &encoding,
                &dimensions,
                TensorDimensionOrder::OutermostFirst,
                SourceRange {
                    artifact: 0,
                    offset: 0,
                    length: 24,
                },
            )
            .unwrap();
            let source = SourceTensorDescriptor::new(
                "w".into(),
                dimensions,
                TensorDimensionOrder::OutermostFirst,
                encoding,
                payload,
                Vec::new(),
            );
            source.validate_source(&[24]).unwrap();
            let mut writer = CanonicalWriter::new();
            writer.list(1);
            writer.text("w");
            source.encoding.encode(&mut writer).unwrap();
            source.encode_payload(&mut writer, true).unwrap();
            source.encode_sidecars(&mut writer, true);
            let physical = writer
                .hash(tenta_core_types::SchemaId::new("model-physical-weight-encoding", 2).unwrap())
                .unwrap();
            assert_eq!(hex(&physical), expected);
        }
        let mut unknown = SourceEncoding::source_only(
            "future-format".into(),
            "known-u4".into(),
            42,
            SourceEndian::Independent,
            SourceUse::SourceOnly,
            SourceStorageGeometry::Bits(4),
        );
        assert!(
            unknown
                .bind_scalar(&registry, element, Some(reference))
                .is_err()
        );
        assert_eq!(unknown.value_identity(), &SourceValueIdentity::SourceOnly);
    }
}

#[cfg(test)]
mod variable_source_geometry_tests {
    use super::*;

    fn hex(hash: &ContentHash) -> String {
        hash.digest()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    fn physical(source: &SourceTensorDescriptor) -> ContentHash {
        let mut writer = CanonicalWriter::new();
        writer.list(1);
        writer.text("w");
        source.encoding.encode(&mut writer).unwrap();
        source.encode_payload(&mut writer, true).unwrap();
        source.encode_sidecars(&mut writer, true);
        writer
            .hash(tenta_core_types::SchemaId::new("model-physical-weight-encoding", 2).unwrap())
            .unwrap()
    }

    #[test]
    fn variable_string_items_and_dense_complex_scalars_have_honest_literal_geometry() {
        let strings = SourceTensorDescriptor::new(
            "w".into(),
            vec![2],
            TensorDimensionOrder::OutermostFirst,
            SourceEncoding::source_only(
                "onnx".into(),
                "STRING".into(),
                1,
                SourceEndian::Independent,
                SourceUse::Constant,
                SourceStorageGeometry::ByteStrings,
            ),
            SourcePayload::ByteStrings {
                items: vec![
                    SourceRange {
                        artifact: 0,
                        offset: 2,
                        length: 0,
                    },
                    SourceRange {
                        artifact: 0,
                        offset: 4,
                        length: 1,
                    },
                ],
            },
            Vec::new(),
        );
        strings.validate_source(&[5]).unwrap();
        assert_eq!(
            hex(&strings.source_facts_digest().unwrap()),
            "cac4cc0df70bf4f77d5f64d9816bf0b6a41d75022c9a3fa292fd59c188bd08ae"
        );
        assert_eq!(
            hex(&physical(&strings)),
            "126e02b31175fb5a208951e9770a12a7fd1603419788172de8940089c3a68dc9"
        );
        let complex = SourceTensorDescriptor::new(
            "w".into(),
            Vec::new(),
            TensorDimensionOrder::OutermostFirst,
            SourceEncoding::source_only(
                "onnx".into(),
                "COMPLEX128".into(),
                1,
                SourceEndian::Little,
                SourceUse::Constant,
                SourceStorageGeometry::Bits(128),
            ),
            SourcePayload::Dense {
                range: SourceRange {
                    artifact: 0,
                    offset: 0,
                    length: 16,
                },
                element_bytes: 16,
                traversal: SourceTraversal::C,
            },
            Vec::new(),
        );
        assert_eq!(complex.elements().unwrap(), 1);
        complex.validate_source(&[16]).unwrap();
        assert_eq!(
            complex.encoding.value_identity(),
            &SourceValueIdentity::SourceOnly
        );
        assert_eq!(
            hex(&physical(&complex)),
            "0b1353a3f3c30e28d67251a4d0fc3c7e5fd236d0e8a4b35433680a70457e527b"
        );
        let mut false_width = strings;
        false_width.encoding.geometry = SourceStorageGeometry::Bits(8);
        assert_eq!(
            false_width.validate_source(&[5]),
            Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "byte string source geometry"
            ))
        );
        let mut empty = complex;
        empty.dimensions = vec![0];
        empty.payload = SourcePayload::Empty;
        assert_eq!(empty.elements().unwrap(), 0);
        empty.validate_source(&[0]).unwrap();
    }
}

#[cfg(test)]
mod sparse_source_geometry_tests {
    use super::*;

    fn hex(hash: &ContentHash) -> String {
        hash.digest()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    fn encoding(code: &str, bits: u32, use_class: SourceUse) -> SourceEncoding {
        SourceEncoding::source_only(
            "onnx".into(),
            code.into(),
            1,
            SourceEndian::Little,
            use_class,
            SourceStorageGeometry::Bits(bits),
        )
    }

    #[test]
    fn actual_sparse_source_literals_keep_anonymous_indices_and_distinct_index_layouts() {
        {
            let values = SourceTensorDescriptor::new(
                "w".into(),
                vec![2],
                TensorDimensionOrder::OutermostFirst,
                encoding("FLOAT", 32, SourceUse::Constant),
                SourcePayload::Dense {
                    range: SourceRange {
                        artifact: 0,
                        offset: 11,
                        length: 8,
                    },
                    element_bytes: 4,
                    traversal: SourceTraversal::C,
                },
                Vec::new(),
            );
            let indices = SourceTensorDescriptor::new(
                String::new(),
                vec![2],
                TensorDimensionOrder::OutermostFirst,
                encoding("INT64", 64, SourceUse::Constant),
                SourcePayload::Dense {
                    range: SourceRange {
                        artifact: 0,
                        offset: 27,
                        length: 16,
                    },
                    element_bytes: 8,
                    traversal: SourceTraversal::C,
                },
                Vec::new(),
            );
            let mut source = SourceTensorDescriptor::new(
                "w".into(),
                vec![2, 3],
                TensorDimensionOrder::OutermostFirst,
                encoding("FLOAT", 32, SourceUse::Weight),
                SourcePayload::Sparse {
                    values: Box::new(values),
                    indices: Box::new(indices),
                    index_layout: SparseIndexLayout::Linear,
                },
                Vec::new(),
            );
            source.validate_source(&[47]).unwrap();
            for values_child in [true, false] {
                for target in ["missing", "w"] {
                    let mut nested_reference = source.clone();
                    if let SourcePayload::Sparse {
                        values, indices, ..
                    } = &mut nested_reference.payload
                    {
                        let child = if values_child { values } else { indices };
                        child.sidecars.push(SourceSidecarBinding {
                            role: SidecarRole::Scale,
                            tensor_name: target.into(),
                            group_axis: None,
                            group_size: None,
                            binding_semantic: None,
                            parameters: None,
                        });
                    }
                    assert_eq!(
                        nested_reference.validate_source(&[47]),
                        Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                            "sparse child source kind"
                        ))
                    );
                }
            }
            assert_eq!(
                hex(&source.source_facts_digest().unwrap()),
                "1034735b7551ffd5227fdb7e31410a4830150db646fcc1de2487cfd00365e067"
            );
            let mut writer = CanonicalWriter::new();
            writer.list(1);
            writer.text("w");
            source.encoding.encode(&mut writer).unwrap();
            source.encode_payload(&mut writer, true).unwrap();
            source.encode_sidecars(&mut writer, true);
            let physical = writer
                .hash(tenta_core_types::SchemaId::new("model-physical-weight-encoding", 2).unwrap())
                .unwrap();
            assert_eq!(
                hex(&physical),
                "ebd71a7a79adb7c9c62149e5de7b7351b9941535d82fb122c06debdfb3e5d86c"
            );
            if let SourcePayload::Sparse { indices, .. } = &mut source.payload {
                indices.encoding.geometry = SourceStorageGeometry::Bits(32);
            }
            assert_eq!(
                source.validate_source(&[47]),
                Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "sparse source association"
                ))
            );
        }
        {
            let values = SourceTensorDescriptor::new(
                "w".into(),
                vec![2],
                TensorDimensionOrder::OutermostFirst,
                encoding("FLOAT", 32, SourceUse::Constant),
                SourcePayload::Dense {
                    range: SourceRange {
                        artifact: 0,
                        offset: 11,
                        length: 8,
                    },
                    element_bytes: 4,
                    traversal: SourceTraversal::C,
                },
                Vec::new(),
            );
            let indices = SourceTensorDescriptor::new(
                String::new(),
                vec![2, 2],
                TensorDimensionOrder::OutermostFirst,
                encoding("INT64", 64, SourceUse::Constant),
                SourcePayload::Dense {
                    range: SourceRange {
                        artifact: 0,
                        offset: 29,
                        length: 32,
                    },
                    element_bytes: 8,
                    traversal: SourceTraversal::C,
                },
                Vec::new(),
            );
            let mut source = SourceTensorDescriptor::new(
                "w".into(),
                vec![2, 3],
                TensorDimensionOrder::OutermostFirst,
                encoding("FLOAT", 32, SourceUse::Weight),
                SourcePayload::Sparse {
                    values: Box::new(values),
                    indices: Box::new(indices),
                    index_layout: SparseIndexLayout::Coordinates,
                },
                Vec::new(),
            );
            source.validate_source(&[65]).unwrap();
            assert_eq!(
                hex(&source.source_facts_digest().unwrap()),
                "ca3ee3458913c29eddabebfdc680fab3d43fa7ae9e5c9692bf1ff461795ebea1"
            );
            let mut writer = CanonicalWriter::new();
            writer.list(1);
            writer.text("w");
            source.encoding.encode(&mut writer).unwrap();
            source.encode_payload(&mut writer, true).unwrap();
            source.encode_sidecars(&mut writer, true);
            let physical = writer
                .hash(tenta_core_types::SchemaId::new("model-physical-weight-encoding", 2).unwrap())
                .unwrap();
            assert_eq!(
                hex(&physical),
                "ee7acc7d2178c2522c55d35dd6d7e5008c25d9449d2188d9753aa01f90161a70"
            );
            if let SourcePayload::Sparse { indices, .. } = &mut source.payload {
                indices.encoding.geometry = SourceStorageGeometry::Bits(32);
            }
            assert_eq!(
                source.validate_source(&[65]),
                Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "sparse source association"
                ))
            );
        }
    }
}

#[cfg(test)]
mod source_sidecar_association_tests {
    use super::*;

    fn source() -> GgufWeightSource {
        let bytes = vec![
            71, 71, 85, 70, 3, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0,
            0, 0, 0, 0, 119, 2, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 115, 99, 97, 108, 101, 2, 0, 0, 0,
            2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 64, 0, 0,
            64, 64, 0, 0, 128, 64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 63, 0,
            0, 192, 63,
        ];
        let document_read = {
            let reader = std::io::Cursor::new(&bytes);
            let file_len = bytes.len() as u64;
            let mut original = tenta_model_formats::GgufReadConstruction::holding(
                tenta_model_formats::GgufReadInput::Reader { reader, file_len },
                tenta_model_formats::GgufLimits::default(),
            );
            GgufDocument::read(&mut original, None).expect("literal GGUF source");
            match original.into_ready() {
                tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
                tenta_model_formats::GgufReadOutcome::Interrupted(original) => {
                    panic!("GGUF fixture interrupted: {:?}", original.refusal())
                }
            }
        };
        let document = document_read.document();
        GgufWeightSource::of(document).expect("literal source geometry")
    }

    fn binding(name: &str) -> SourceSidecarBinding {
        SourceSidecarBinding {
            role: SidecarRole::Scale,
            tensor_name: name.into(),
            group_axis: Some(1),
            group_size: Some(2),
            binding_semantic: None,
            parameters: None,
        }
    }

    #[test]
    fn real_source_named_sidecars_require_existing_acyclic_associations() {
        let mut valid = source();
        valid.tensors[0].sidecars.push(binding("scale"));
        assert!(
            crate::weights::load::test_support::registry_body(valid.clone())
                .registry()
                .is_some()
        );
        assert!(matches!(
            valid.tensors[0].encoding.value_identity(),
            SourceValueIdentity::SourceOnly
        ));

        let mut missing = source();
        missing.tensors[0].sidecars.push(binding("missing"));
        assert!(matches!(
            crate::weights::load::test_support::refusal(
                &crate::weights::load::test_support::registry_body(missing)
            ),
            Some(&ModelRuntimeRefusal::SourceGeometryInvalid(
                "missing sidecar source tensor"
            ))
        ));

        let mut cycle = valid.clone();
        cycle.tensors[1].sidecars.push(binding("w"));
        assert!(matches!(
            crate::weights::load::test_support::refusal(
                &crate::weights::load::test_support::registry_body(cycle)
            ),
            Some(&ModelRuntimeRefusal::SourceGeometryInvalid(
                "sidecar source cycle"
            ))
        ));

        let mut incomplete = valid;
        incomplete.tensors[0].sidecars[0].group_size = None;
        assert!(matches!(
            crate::weights::load::test_support::refusal(
                &crate::weights::load::test_support::registry_body(incomplete)
            ),
            Some(&ModelRuntimeRefusal::SourceGeometryInvalid(
                "incomplete sidecar group geometry"
            ))
        ));
    }
}

/// An actual parsed NPY array represented by the original common source declarations.
#[derive(Clone, Debug, PartialEq)]
pub struct NpyWeightSource {
    artifact_hash: ContentHash,
    artifact_len: u64,
    format: WeightArtifactFormat,
    artifacts: Vec<SourceArtifactFact>,
    metadata: ArtifactMetadata,
    tensors: Vec<SourceTensorDescriptor>,
}

fn npy_source_tensor(
    name: String,
    version: (u8, u8),
    dtype: &tenta_model_formats::npy::StoredDtype,
    shape: &[u64],
    fortran_order: bool,
    range: SourceRange,
) -> ModelRuntimeResult<SourceTensorDescriptor> {
    use tenta_model_formats::npy::{ByteOrder, NpyEndian};
    let endian = match dtype.order {
        ByteOrder::Little => SourceEndian::Little,
        ByteOrder::Big => SourceEndian::Big,
        ByteOrder::Independent => SourceEndian::Independent,
        ByteOrder::Native(NpyEndian::Little) => SourceEndian::NativeLittle,
        ByteOrder::Native(NpyEndian::Big) => SourceEndian::NativeBig,
    };
    let bits = dtype
        .item_bytes
        .checked_mul(8)
        .and_then(|bits| u32::try_from(bits).ok())
        .ok_or(ModelRuntimeRefusal::SourceGeometryInvalid("NPY item width"))?;
    let encoding = SourceEncoding::source_only(
        format!("npy/{}.{}", version.0, version.1),
        dtype.spelling.clone(),
        1,
        endian,
        SourceUse::SourceOnly,
        SourceStorageGeometry::Bits(bits),
    );
    let payload = if shape.contains(&0) {
        SourcePayload::Empty
    } else {
        SourcePayload::Dense {
            range,
            element_bytes: dtype.item_bytes,
            traversal: if fortran_order {
                SourceTraversal::Fortran
            } else {
                SourceTraversal::C
            },
        }
    };
    let tensor = SourceTensorDescriptor::new(
        name,
        shape.to_vec(),
        TensorDimensionOrder::OutermostFirst,
        encoding,
        payload,
        Vec::new(),
    );
    Ok(tensor)
}

impl NpyWeightSource {
    /// The containing checkpoint supplies the tensor name; NPY has no weight name field.
    pub fn of(
        document: &tenta_model_formats::npy::NpyDocument<'_>,
        name: String,
    ) -> ModelRuntimeResult<Self> {
        let tensor = npy_source_tensor(
            name,
            document.version(),
            document.dtype(),
            document.shape(),
            document.fortran_order(),
            SourceRange {
                artifact: 0,
                offset: document.payload_offset(),
                length: document.payload().len() as u64,
            },
        )?;
        tensor.validate_source(&[document.file_len()])?;
        let domain = tenta_core_types::SchemaId::new("npy-artifact", 1)
            .map_err(ModelRuntimeRefusal::Core)?;
        let format = WeightArtifactFormat::Vendor {
            vendor: SemanticName::new("numpy").map_err(ModelRuntimeRefusal::Numeric)?,
            format: SemanticName::new("npy").map_err(ModelRuntimeRefusal::Numeric)?,
            version: u32::from(document.version().0),
        };
        let artifact_hash = ContentHash::new(domain, document.sha256());
        let artifacts = single_primary_artifact(&format, document.file_len(), &artifact_hash);
        Ok(Self {
            artifact_hash,
            artifact_len: document.file_len(),
            format,
            artifacts,
            metadata: ArtifactMetadata::new(),
            tensors: vec![tensor],
        })
    }
}

impl WeightArtifactSource for NpyWeightSource {
    fn format(&self) -> &WeightArtifactFormat {
        &self.format
    }
    fn artifact_hash(&self) -> &ContentHash {
        &self.artifact_hash
    }
    fn artifact_len(&self) -> u64 {
        self.artifact_len
    }
    fn source_artifacts(&self) -> &[SourceArtifactFact] {
        &self.artifacts
    }
    fn metadata(&self) -> &ArtifactMetadata {
        &self.metadata
    }
    fn tensors(&self) -> &[SourceTensorDescriptor] {
        &self.tensors
    }
}

#[cfg(test)]
mod npy_source_adapter_tests {
    use super::*;
    use tenta_model_formats::npy::{NpyLimits, read_npy};

    #[test]
    fn actual_npy_big_endian_fortran_array_keeps_absolute_extent_and_source_only_meaning() {
        let bytes = include_bytes!("../tests/fixtures/npy-source/f32-be-fortran.npy");
        let document = read_npy(bytes, NpyLimits::default(), None).expect("literal NPY source");
        let source = NpyWeightSource::of(&document, "weight".into()).expect("actual finite source");
        let tensor = source.tensors().first().expect("one array");
        assert_eq!(tensor.dimensions(), &[2, 3]);
        assert_eq!(
            tensor.dimension_order(),
            TensorDimensionOrder::OutermostFirst
        );
        assert_eq!(tensor.encoding.endian, SourceEndian::Big);
        assert_eq!(tensor.encoding.value, SourceValueIdentity::SourceOnly);
        assert_eq!(
            tensor.payload,
            SourcePayload::Dense {
                range: SourceRange {
                    artifact: 0,
                    offset: 128,
                    length: 24
                },
                element_bytes: 4,
                traversal: SourceTraversal::Fortran
            }
        );
        assert_eq!(document.byte_strides(), vec![4, 8]);
        assert_eq!(source.artifact_len(), 152);
        assert_eq!(
            source.artifact_hash().digest(),
            &[
                76, 187, 74, 75, 108, 166, 2, 223, 84, 78, 165, 95, 161, 106, 87, 4, 104, 54, 236,
                81, 160, 23, 108, 245, 161, 163, 192, 176, 40, 126, 78, 121
            ]
        );
        tensor
            .validate_source(&[152])
            .expect("exact artifact extent");
        assert!(tensor.validate_source(&[151]).is_err());
    }

    #[test]
    fn generic_void_complex_and_empty_arrays_remain_honest_source_geometry() {
        for (bytes, expected_spelling, expected_dimensions) in [
            (
                include_bytes!("../tests/fixtures/npy-source/generic-void.npy").as_slice(),
                "|V2",
                vec![2],
            ),
            (
                include_bytes!("../tests/fixtures/npy-source/complex-scalar.npy").as_slice(),
                "<c8",
                vec![],
            ),
            (
                include_bytes!("../tests/fixtures/npy-source/empty-u64.npy").as_slice(),
                "<u8",
                vec![0, 3],
            ),
        ] {
            let document =
                read_npy(bytes, NpyLimits::default(), None).expect("literal source bytes");
            let source =
                NpyWeightSource::of(&document, "weight".into()).expect("finite source geometry");
            let tensor = source.tensors().first().expect("one source array");
            assert_eq!(tensor.dimensions(), expected_dimensions);
            assert_eq!(tensor.encoding.spelling, expected_spelling);
            assert_eq!(tensor.encoding.value, SourceValueIdentity::SourceOnly);
            assert_eq!(source.artifact_len(), bytes.len() as u64);
        }
    }
}

#[cfg(test)]
mod npy_source_profile_tests {
    use super::*;
    use tenta_model_formats::npy::{Error, NpyEndian, NpyLimits, read_npy};

    #[test]
    fn native_order_requires_producer_proof_and_unicode_is_source_only() {
        let bytes = include_bytes!("../tests/fixtures/npy-source/native-u32.npy");
        assert_eq!(
            read_npy(bytes, NpyLimits::default(), None),
            Err(Error::MissingProducerEndian)
        );
        let document = read_npy(bytes, NpyLimits::default(), Some(NpyEndian::Little))
            .expect("declared producer endian");
        let source = NpyWeightSource::of(&document, "weight".into()).expect("native finite source");
        let tensor = source.tensors().first().expect("one tensor");
        assert_eq!(tensor.encoding.endian, SourceEndian::NativeLittle);
        assert_eq!(tensor.encoding.value, SourceValueIdentity::SourceOnly);
        let unicode = read_npy(
            include_bytes!("../tests/fixtures/npy-source/unicode.npy"),
            NpyLimits::default(),
            None,
        )
        .expect("literal UTF32 source");
        let source = NpyWeightSource::of(&unicode, "weight".into()).expect("fixed Unicode storage");
        let tensor = source.tensors().first().expect("one Unicode array");
        assert_eq!(tensor.encoding.value, SourceValueIdentity::SourceOnly);
        assert_eq!(tensor.encoding.geometry, SourceStorageGeometry::Bits(64));
        assert_eq!(unicode.payload(), &[65, 0, 0, 0, 0, 246, 1, 0]);
    }

    #[test]
    fn source_version_identity_is_distinct_from_declaration_schema_and_zero_width_stays_explicit_debt()
     {
        for (bytes, container, version) in [
            (
                include_bytes!("../tests/fixtures/npy-source/f32-be-fortran.npy").as_slice(),
                "npy/1.0",
                1,
            ),
            (
                include_bytes!("../tests/fixtures/npy-source/f32-version2.npy").as_slice(),
                "npy/2.0",
                2,
            ),
            (
                include_bytes!("../tests/fixtures/npy-source/f32-version3.npy").as_slice(),
                "npy/3.0",
                3,
            ),
        ] {
            let document = read_npy(bytes, NpyLimits::default(), None).expect("actual NPY version");
            let source =
                NpyWeightSource::of(&document, "weight".into()).expect("finite actual source");
            let tensor = source.tensors().first().expect("one array");
            assert_eq!(tensor.encoding.container, container);
            assert_eq!(tensor.encoding.source_schema_profile, 1);
            assert_eq!(
                source.format(),
                &WeightArtifactFormat::Vendor {
                    vendor: SemanticName::new("numpy").expect("vendor"),
                    format: SemanticName::new("npy").expect("format"),
                    version
                }
            );
            assert!(source.format().has_reader());
            let mut body = ModelLoadBody::prepare(
                source,
                ModelLoadPurpose::ArtifactOnly,
                crate::weights::load::test_support::default_budget(),
            );
            ArtifactStage::of(&mut body).expect("original source stage admits reader");
        }
        let zero = read_npy(
            include_bytes!("../tests/fixtures/npy-source/zero-width-string.npy"),
            NpyLimits::default(),
            None,
        )
        .expect("valid zero-width NPY grammar");
        assert!(matches!(
            NpyWeightSource::of(&zero, "weight".into()),
            Err(ModelRuntimeRefusal::SourceGeometryInvalid(_))
        ));
    }
}

#[cfg(test)]
mod npy_reader_selection_tests {
    use super::*;

    #[test]
    fn unknown_vendor_container_and_version_do_not_acquire_reader_authority() {
        for (vendor, format, version) in [
            ("numpy", "npy", 0),
            ("numpy", "npy", 4),
            ("numpy", "unknown", 1),
            ("unknown", "npy", 1),
        ] {
            let format = WeightArtifactFormat::Vendor {
                vendor: SemanticName::new(vendor).expect("literal vendor"),
                format: SemanticName::new(format).expect("literal format"),
                version,
            };
            assert!(!format.has_reader());
            assert!(matches!(
                format.require_reader(),
                Err(ModelRuntimeRefusal::NoReaderForFormat { .. })
            ));
        }
    }
}

/// An immutable NPZ archive's actual NPY members represented as common source declarations.
#[derive(Clone, Debug, PartialEq)]
pub struct NpzWeightSource {
    artifact_hash: ContentHash,
    artifact_len: u64,
    format: WeightArtifactFormat,
    artifacts: Vec<SourceArtifactFact>,
    metadata: ArtifactMetadata,
    tensors: Vec<SourceTensorDescriptor>,
}
impl NpzWeightSource {
    pub fn of(document: &tenta_model_formats::npz::NpzDocument<'_>) -> ModelRuntimeResult<Self> {
        use sha2::Digest;
        let vendor = SemanticName::new("numpy").map_err(ModelRuntimeRefusal::Numeric)?;
        let format = WeightArtifactFormat::Vendor {
            vendor: vendor.clone(),
            format: SemanticName::new("npz").map_err(ModelRuntimeRefusal::Numeric)?,
            version: 1,
        };
        let domain = tenta_core_types::SchemaId::new("npz-artifact", 1)
            .map_err(ModelRuntimeRefusal::Core)?;
        let artifact_hash = ContentHash::new(domain, document.sha256());
        let artifact_len = document.source().len() as u64;
        let mut artifacts = vec![SourceArtifactFact {
            ordinal: 0,
            role: 0,
            relative_locator: "primary".into(),
            archive_member: None,
            format: format.clone(),
            byte_length: artifact_len,
            declared_hash: Some(artifact_hash.clone()),
            derivation: None,
        }];
        let mut tensors = Vec::new();
        let mut lengths = vec![artifact_len];
        for member in document.members() {
            let Some(array) = member.array() else {
                continue;
            };
            let ordinal = u32::try_from(artifacts.len())
                .map_err(|_| ModelRuntimeRefusal::SourceGeometryInvalid("NPZ member ordinal"))?;
            let bytes = member.source_bytes();
            let member_len = bytes.len() as u64;
            let offset = array.payload_offset() as u64;
            let payload_len = member_len.checked_sub(offset).ok_or(
                ModelRuntimeRefusal::SourceGeometryInvalid("NPZ NPY payload extent"),
            )?;
            let member_domain = tenta_core_types::SchemaId::new("npy-artifact", 1)
                .map_err(ModelRuntimeRefusal::Core)?;
            let member_hash = ContentHash::new(member_domain, sha2::Sha256::digest(bytes).into());
            let compressed = member.entry().data_range();
            artifacts.push(SourceArtifactFact {
                ordinal,
                role: 6,
                relative_locator: member.entry().name().to_owned(),
                archive_member: Some(member.entry().name().to_owned()),
                format: WeightArtifactFormat::Vendor {
                    vendor: vendor.clone(),
                    format: SemanticName::new("npy").map_err(ModelRuntimeRefusal::Numeric)?,
                    version: u32::from(array.version().0),
                },
                byte_length: member_len,
                declared_hash: Some(member_hash.clone()),
                derivation: Some(SourceDerivation {
                    inputs: vec![SourceRange {
                        artifact: 0,
                        offset: compressed.start as u64,
                        length: (compressed.end - compressed.start) as u64,
                    }],
                    transform: SourceTransformIdentity::SourceOnly {
                        container: "zip".into(),
                        spelling: if member.is_borrowed() {
                            "stored"
                        } else {
                            "deflate"
                        }
                        .into(),
                        source_schema_profile: 1,
                    },
                    parameters: None,
                    declared_output_hash: Some(member_hash),
                }),
            });
            lengths.push(member_len);
            tensors.push(npy_source_tensor(
                member.entry().key().to_owned(),
                array.version(),
                array.dtype(),
                array.shape(),
                array.fortran_order(),
                SourceRange {
                    artifact: ordinal,
                    offset,
                    length: payload_len,
                },
            )?);
        }
        for tensor in &tensors {
            tensor.validate_source(&lengths)?;
        }
        source_artifact_facts_digest(&artifacts)?;
        Ok(Self {
            artifact_hash,
            artifact_len,
            format,
            artifacts,
            metadata: ArtifactMetadata::new(),
            tensors,
        })
    }
}
impl WeightArtifactSource for NpzWeightSource {
    fn format(&self) -> &WeightArtifactFormat {
        &self.format
    }
    fn artifact_hash(&self) -> &ContentHash {
        &self.artifact_hash
    }
    fn artifact_len(&self) -> u64 {
        self.artifact_len
    }
    fn source_artifacts(&self) -> &[SourceArtifactFact] {
        &self.artifacts
    }
    fn metadata(&self) -> &ArtifactMetadata {
        &self.metadata
    }
    fn tensors(&self) -> &[SourceTensorDescriptor] {
        &self.tensors
    }
}

#[cfg(test)]
mod npz_source_adapter_tests {
    use super::*;
    use tenta_model_formats::npy::NpyLimits;
    use tenta_model_formats::npz::{NpzBudget, NpzLimits, read_npz};

    #[test]
    fn literal_stored_and_deflated_members_keep_actual_archive_derivation_and_npy_geometry() {
        let cases: &[(&[u8], u64, &str)] = &[
            (
                include_bytes!("../tests/fixtures/npz-source/stored.npz"),
                152,
                "stored",
            ),
            (
                include_bytes!("../tests/fixtures/npz-source/deflated.npz"),
                94,
                "deflate",
            ),
        ];
        for (bytes, compressed_length, transform) in cases {
            let document = read_npz(
                bytes,
                &mut NpzBudget::new(NpzLimits::default()).expect("policy"),
                NpyLimits::default(),
                None,
            )
            .expect("independent actual ZIP literal");
            let source = NpzWeightSource::of(&document).expect("honest declared member geometry");
            assert!(source.format().has_reader());
            let registry_owner = crate::weights::load::test_support::registry_body(source);
            let source = registry_owner.source();
            let registry = registry_owner
                .registry()
                .expect("actual original registry seam");
            assert!(registry.tensor("weight").is_some());
            let member = document.members().first().expect("actual member");
            assert_eq!(member.is_borrowed(), *transform == "stored");
            assert_eq!(
                member.entry().data_range(),
                40..40 + *compressed_length as usize
            );
            assert_eq!(
                member.source_bytes(),
                include_bytes!("../tests/fixtures/npy-source/f32-be-fortran.npy")
            );
            if member.is_borrowed() {
                assert_eq!(
                    member.source_bytes().as_ptr(),
                    bytes.get(40..192).expect("actual borrowed range").as_ptr()
                );
            }
            let artifacts = source.source_artifacts();
            assert_eq!(artifacts.len(), 2);
            let expected_artifact_digest = if *transform == "stored" {
                [
                    0x1f, 0xbe, 0x9c, 0x9e, 0xcb, 0xb0, 0x94, 0xc1, 0x02, 0xff, 0x7f, 0x2b, 0x67,
                    0x27, 0x29, 0x01, 0x2c, 0x2f, 0xeb, 0x50, 0x2b, 0x6f, 0xa6, 0x12, 0x12, 0x27,
                    0x8c, 0xe4, 0xaa, 0xea, 0x87, 0x63,
                ]
            } else {
                [
                    0x53, 0xe1, 0x3f, 0x50, 0x3a, 0x6f, 0x73, 0x8b, 0x48, 0x6c, 0x91, 0x55, 0xd2,
                    0xfd, 0xb6, 0xf8, 0xf3, 0xc6, 0x6b, 0x4b, 0x5c, 0x91, 0xfa, 0x13, 0xa9, 0x99,
                    0x67, 0x69, 0xf0, 0xfa, 0xf1, 0x54,
                ]
            };
            assert_eq!(
                *source_artifact_facts_digest(artifacts)
                    .expect("actual declaration transcript")
                    .digest(),
                expected_artifact_digest
            );
            let artifact = artifacts.get(1).expect("actual NPY member artifact");
            assert_eq!(artifact.byte_length, 152);
            assert_eq!(artifact.archive_member.as_deref(), Some("weight.npy"));
            let derivation = artifact
                .derivation
                .as_ref()
                .expect("actual extraction declaration");
            assert_eq!(
                derivation.inputs,
                vec![SourceRange {
                    artifact: 0,
                    offset: 40,
                    length: *compressed_length
                }]
            );
            assert_eq!(
                derivation.transform,
                SourceTransformIdentity::SourceOnly {
                    container: "zip".into(),
                    spelling: (*transform).into(),
                    source_schema_profile: 1
                }
            );
            assert_eq!(derivation.declared_output_hash, artifact.declared_hash);
            let tensor = source.tensors().first().expect("actual declared tensor");
            assert_eq!(tensor.dimensions, vec![2, 3]);
            assert_eq!(tensor.encoding.endian, SourceEndian::Big);
            assert!(matches!(
                tensor.encoding.value,
                SourceValueIdentity::SourceOnly
            ));
            assert_eq!(
                tensor.payload,
                SourcePayload::Dense {
                    range: SourceRange {
                        artifact: 1,
                        offset: 128,
                        length: 24
                    },
                    element_bytes: 4,
                    traversal: SourceTraversal::Fortran
                }
            );
        }
    }

    #[test]
    fn npz_reader_profile_is_bounded_and_does_not_admit_unknown_vendor_or_revision() {
        for (vendor, version) in [("numpy", 0), ("numpy", 2), ("unknown", 1)] {
            let format = WeightArtifactFormat::Vendor {
                vendor: SemanticName::new(vendor).expect("literal vendor"),
                format: SemanticName::new("npz").expect("literal format"),
                version,
            };
            assert!(!format.has_reader());
        }
    }
}

#[cfg(test)]
mod gguf_metadata_transcript_tests {
    use super::*;

    fn hex(hash: &ContentHash) -> String {
        hash.digest()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    #[test]
    fn original_flat_and_nested_array_transcripts_match_independent_literals() {
        let cases = [
            (
                MetadataArray::String(vec![b"ab".as_slice().into(), b"cd".as_slice().into()]),
                1,
                "e811549a9665c4b18ffd3b9c71cc83bbae32ef8f2892f39e49f43cb43bf0d03f",
            ),
            (
                MetadataArray::String(vec![]),
                1,
                "7300e8e79af6aa0831010812208ad60182b84aef3b7ff1f8020365d86c60890c",
            ),
            (
                MetadataArray::Int32(vec![]),
                1,
                "31c4fdd26b3f5731b72dece75dd716ce52ae007fa09dfac11c1e0767459a5d05",
            ),
            (
                MetadataArray::Int8(vec![-1]),
                1,
                "1047fd41c5d7c4eb5bc9003059f462e1c2e84f83c9bfa1a7fd4edc9c459ec238",
            ),
            (
                MetadataArray::String(vec![vec![255, 128].into_boxed_slice()]),
                1,
                "c4806920eb0061722d28c514f48868e6685ac5bd8232d51a3a6ccb06cef35fee",
            ),
            (
                MetadataArray::Float32(vec![
                    f32::from_bits(0x8000_0000),
                    f32::from_bits(0x7f80_0001),
                ]),
                1,
                "03c3e97f01153a37f039ce5d00f234c3e49990a3b20d9bcc5f974c9faa864536",
            ),
            (
                MetadataArray::Float64(vec![
                    f64::from_bits(0x8000_0000_0000_0000),
                    f64::from_bits(0x7ff0_0000_0000_0001),
                ]),
                1,
                "f61d8c6168b5e3d253d8daaffbab853dfae8a33ee2af04ee1de90e15bcb93e21",
            ),
            (
                MetadataArray::Array(vec![]),
                2,
                "4f42be904388901a887a404a4057ded97945509654613437c983664e7b970d83",
            ),
            (
                MetadataArray::Array(vec![
                    MetadataArray::Int8(vec![-1]),
                    MetadataArray::String(vec![vec![255, 128].into_boxed_slice()]),
                ]),
                2,
                "762ff3a0ec74b8bdab394687cdfe237af7a88a9156a7d768f33ed37b76f043bf",
            ),
            (
                MetadataArray::Array(vec![MetadataArray::Array(vec![
                    MetadataArray::Int8(vec![-1]),
                    MetadataArray::String(vec![vec![255, 128].into_boxed_slice()]),
                ])]),
                2,
                "1ea2ca5942d1806ecbfd88c8660c7df91e6f067e03ccaf344ef1b23e32763560",
            ),
            (
                MetadataArray::Array(vec![
                    MetadataArray::String(vec![]),
                    MetadataArray::Int32(vec![]),
                ]),
                2,
                "95fc4e0f45a1a7f71b20c3bdaee8b6c432d580c9b56f1a7ea9716312922bc741",
            ),
        ];
        for (array, version, expected) in cases {
            let hash = gguf_metadata_array_digest(&array, &mut GgufMetadataUsage::new())
                .expect("bounded array");
            assert_eq!(hash.domain().name(), "gguf-metadata-array");
            assert_eq!(hash.domain().version(), version);
            assert_eq!(hex(&hash), expected);
        }
    }

    #[test]
    fn raw_scalar_registry_transcripts_match_independent_literals() {
        let cases = [
            (
                MetadataScalar::Float32Bits(0x3f80_0000),
                "339430f8af63259d599abcbdad08325cd5053f1a94053b159c141a52b16d2743",
            ),
            (
                MetadataScalar::Float32Bits(0x8000_0000),
                "6be61c29345fceffdd473ca4ba7516af462dab6a2c453028968cdc23625e7651",
            ),
            (
                MetadataScalar::Float32Bits(0x7f80_0001),
                "678d7c51c1d3ae05c450eee94f77ce1454efe94e19dd2f894356ce8c38271a7c",
            ),
            (
                MetadataScalar::Float32Bits(0x7f80_0002),
                "8729922826ced884cf43f038664e13e380b789fcdbc4f2c9e22562134127eaef",
            ),
            (
                MetadataScalar::Bytes(vec![255, 0, 128].into_boxed_slice()),
                "9bf569f24f901b3f3b2746ca45e089d725251474501f55a682022dc497c1dc8c",
            ),
            (
                MetadataScalar::Bytes(vec![].into_boxed_slice()),
                "f8b4097ef299ca823d40fc996ddfd2d6630842e0a420ce69795bb92d5f920a98",
            ),
            (
                MetadataScalar::Float(1.0),
                "41b04236e92f590f54fbd41cc21b25c643087e097e07b1bd8a003c8b5e5bb60c",
            ),
            (
                MetadataScalar::Text("valid\0text".into()),
                "fe5f2b2465e4730a0e8fa2e1f14d3d774ad4fc5e2725235b2dd24fcc42a3de4e",
            ),
            (
                MetadataScalar::Float32Bits(0),
                "4590c06db71f5e9d4948d2dc67d5c9abf950340c0d3303ae714206425ec63dde",
            ),
        ];
        for (value, expected) in cases {
            let mut metadata = ArtifactMetadata::new();
            metadata.declare("value", value).expect("one scalar");
            let registry = TensorRegistry {
                format: WeightArtifactFormat::Gguf,
                artifact_hash: ContentHash::new(
                    tenta_core_types::SchemaId::of_source("gguf-artifact").expect("domain"),
                    [0; 32],
                ),
                artifact_len: 0,
                source_artifacts: Vec::new(),
                metadata,
                tensors: BTreeMap::new(),
            };
            let hash = registry.digest().expect("declared-only registry");
            assert_eq!(hash.domain().name(), "weight-artifact-registry");
            assert_eq!(hash.domain().version(), 4);
            assert_eq!(hex(&hash), expected);
            let old = ContentHash::new(
                tenta_core_types::SchemaId::new("weight-artifact-registry", 3).expect("old domain"),
                *hash.digest(),
            );
            assert!(hash.try_equals(&old).is_err());
        }
    }
}

#[cfg(test)]
mod gguf_shared_source_tests {
    use super::*;

    fn read(bytes: &[u8]) -> tenta_model_formats::GgufReadReady<std::io::Cursor<&[u8]>> {
        {
            let reader = std::io::Cursor::new(bytes);
            let file_len = bytes.len() as u64;
            let mut original = tenta_model_formats::GgufReadConstruction::holding(
                tenta_model_formats::GgufReadInput::Reader { reader, file_len },
                tenta_model_formats::GgufLimits::default(),
            );
            GgufDocument::read(&mut original, None).expect("bounded source fixture");
            match original.into_ready() {
                tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
                tenta_model_formats::GgufReadOutcome::Interrupted(original) => {
                    panic!("GGUF fixture interrupted: {:?}", original.refusal())
                }
            }
        }
    }

    #[test]
    fn original_source_path_retains_raw_scalar_array_version_and_endian_facts() {
        for (bytes, order) in [
            (
                include_bytes!("../tests/fixtures/gguf/raw-source-v3le.gguf").as_slice(),
                GgufByteOrder::Little,
            ),
            (
                include_bytes!("../tests/fixtures/gguf/raw-source-v3be.gguf").as_slice(),
                GgufByteOrder::Big,
            ),
        ] {
            let document_read = read(bytes);
            let document = document_read.document();
            let source = GgufWeightSource::of(document).expect("common source path");
            assert_eq!(source.artifact_hash().digest(), &document.digest());
            assert_eq!(
                source.metadata().get("value.f32"),
                Some(&MetadataScalar::Float32Bits(0x7f80_0001))
            );
            assert_eq!(
                source.metadata().get("value.one"),
                Some(&MetadataScalar::Float32Bits(0x3f80_0000))
            );
            assert!(
                matches!(source.metadata().get("value.f64"), Some(MetadataScalar::Float(value)) if value.to_bits() == 0x7ff0_0000_0000_0001)
            );
            assert_eq!(
                source.metadata().get("value.bytes"),
                Some(&MetadataScalar::Bytes(vec![255, 0, 128].into_boxed_slice()))
            );
            assert_eq!(
                source.metadata().get("value.text"),
                Some(&MetadataScalar::Text("valid\0text".into()))
            );
            let MetadataScalar::Array(hash) =
                source.metadata().get("value.array").expect("nested array")
            else {
                panic!("actual array projection")
            };
            assert_eq!(hash.domain().version(), 2);
            assert_eq!(
                hash.digest()
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>(),
                "762ff3a0ec74b8bdab394687cdfe237af7a88a9156a7d768f33ed37b76f043bf"
            );
            let tensor = source.tensors().first().expect("declared tensor");
            assert_eq!(tensor.source_encoding().container(), "gguf/3");
            assert_eq!(
                tensor.source_encoding().endian(),
                if order == GgufByteOrder::Little {
                    SourceEndian::Little
                } else {
                    SourceEndian::Big
                }
            );
            assert_eq!(
                tensor.source_encoding().value_identity(),
                &SourceValueIdentity::SourceOnly
            );
        }
        let document_read = read(include_bytes!(
            "../tests/fixtures/gguf/raw-source-v2le.gguf"
        ));
        let document = document_read.document();
        let source = GgufWeightSource::of(document).expect("v2 source");
        assert_eq!(
            source
                .tensors()
                .first()
                .expect("tensor")
                .source_encoding()
                .container(),
            "gguf/2"
        );
        let Some(MetadataScalar::Array(hash)) = source.metadata().get("value.array") else {
            panic!("actual flat array")
        };
        assert_eq!(hash.domain().version(), 1);
        assert_eq!(
            hash.digest()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>(),
            "e811549a9665c4b18ffd3b9c71cc83bbae32ef8f2892f39e49f43cb43bf0d03f"
        );
    }

    #[test]
    fn intermediate_source_geometry_cannot_become_a_canonical_weight() {
        for bytes in [
            include_bytes!("../tests/fixtures/gguf/intermediate-q8-1.gguf").as_slice(),
            include_bytes!("../tests/fixtures/gguf/intermediate-q8-k.gguf").as_slice(),
        ] {
            let document_read = read(bytes);
            let document = document_read.document();
            assert!(document.validate_weight_use().is_err());
            let source = GgufWeightSource::of(document).expect("intermediate source facts");
            assert_eq!(
                source
                    .tensors()
                    .first()
                    .expect("tensor")
                    .source_encoding()
                    .use_class(),
                SourceUse::Intermediate
            );
            let body = crate::weights::load::test_support::mapping_body(
                source,
                ModelMappingInput::Derive(CanonicalNameScheme::GgufBlockNames),
            );
            assert!(body.registry().is_some(), "declared source registry");
            assert_eq!(
                body.step(ModelLoadStep::Derive),
                ModelLoadPhaseState::Returned,
                "explicit names"
            );
            assert_eq!(
                crate::weights::load::test_support::refusal(&body),
                Some(&ModelRuntimeRefusal::SourceGeometryInvalid(
                    "intermediate source is not a canonical weight"
                ))
            );
        }
    }

    #[test]
    fn one_running_metadata_budget_bounds_values_elements_strings_and_depth() {
        let leaf = MetadataArray::Uint8(vec![1]);
        let mut usage = GgufMetadataUsage {
            values: GGUF_AGGREGATE_METADATA_LIMIT - 3,
            array_elements: 0,
            string_bytes: 0,
        };
        gguf_metadata_array_digest(&leaf, &mut usage).expect("root and one leaf");
        usage
            .charge_values(1)
            .expect("another scalar shares the same budget");
        assert!(gguf_metadata_array_digest(&MetadataArray::Uint8(vec![]), &mut usage).is_err());
        let mut usage = GgufMetadataUsage {
            values: 0,
            array_elements: GGUF_AGGREGATE_METADATA_LIMIT - 1,
            string_bytes: 0,
        };
        gguf_metadata_array_digest(&leaf, &mut usage).expect("last element");
        assert!(gguf_metadata_array_digest(&leaf, &mut usage).is_err());
        let mut usage = GgufMetadataUsage {
            values: 0,
            array_elements: 0,
            string_bytes: 64 * 1024 * 1024 - 3,
        };
        usage.charge_strings(1).expect("metadata key bytes");
        gguf_metadata_array_digest(
            &MetadataArray::String(vec![vec![255, 128].into_boxed_slice()]),
            &mut usage,
        )
        .expect("last string bytes");
        assert!(usage.charge_strings(1).is_err());
        let mut array = MetadataArray::Array(vec![]);
        for _ in 0..63 {
            array = MetadataArray::Array(vec![array]);
        }
        gguf_metadata_array_digest(&array, &mut GgufMetadataUsage::new())
            .expect("depth63 root convention");
        array = MetadataArray::Array(vec![array]);
        assert!(matches!(
            gguf_metadata_array_digest(&array, &mut GgufMetadataUsage::new()),
            Err(ModelRuntimeRefusal::LimitExceeded {
                name: "GGUF metadata array depth",
                value: 64,
                limit: 63
            })
        ));
    }

    #[test]
    fn exact_source_profiles_bind_the_original_numeric_body_without_framing_aliases() {
        let registry = tenta_quant::NumericRegistry::with_standard_formats()
            .expect("original numeric registry");
        let id = tenta_quant::standard_alias(&registry, "fp32").expect("original FP32 identity");
        let reference =
            tenta_quant::RegisteredSemanticRef::of(registry.resolve(&id).expect("actual body"))
                .expect("reference");
        let element = tenta_quant::ElementType::Float(tenta_quant::FloatType::new(id));
        for (version, order) in [
            (2, GgufByteOrder::Little),
            (3, GgufByteOrder::Little),
            (3, GgufByteOrder::Big),
        ] {
            let mut encoding = SourceEncoding::gguf(QuantizationType::F32, version, order)
                .expect("exact source profile");
            encoding
                .bind_scalar(&registry, element.clone(), Some(reference.clone()))
                .expect("same original numeric meaning");
            assert_eq!(
                encoding.value_identity(),
                &SourceValueIdentity::Scalar(element.clone())
            );
            assert_eq!(encoding.storage_reference(), Some(&reference));
        }
        for (version, order) in [
            (1, GgufByteOrder::Little),
            (2, GgufByteOrder::Big),
            (4, GgufByteOrder::Little),
        ] {
            assert!(SourceEncoding::gguf(QuantizationType::F32, version, order).is_err());
        }
        for (container, endian) in [
            ("gguf/2", SourceEndian::Big),
            ("gguf/3", SourceEndian::Independent),
        ] {
            let mut declared = SourceEncoding::source_only(
                container.into(),
                "f32".into(),
                1,
                endian,
                SourceUse::Weight,
                SourceStorageGeometry::Bits(32),
            );
            assert!(
                declared
                    .bind_scalar(&registry, element.clone(), Some(reference.clone()))
                    .is_err()
            );
        }
        let mut obsolete = SourceEncoding::source_only(
            "gguf".into(),
            "f32".into(),
            1,
            SourceEndian::Little,
            SourceUse::Weight,
            SourceStorageGeometry::Bits(32),
        );
        assert!(
            obsolete
                .bind_scalar(&registry, element, Some(reference))
                .is_err()
        );
    }

    #[test]
    fn actual_source_metadata_budget_spans_scalar_and_array_entries() {
        fn document(
            scalar: bool,
            array_count: u64,
        ) -> tenta_model_formats::GgufReadReady<std::io::Cursor<Vec<u8>>> {
            let mut bytes = b"GGUF".to_vec();
            bytes.extend_from_slice(&3_u32.to_le_bytes());
            bytes.extend_from_slice(&0_u64.to_le_bytes());
            bytes.extend_from_slice(&2_u64.to_le_bytes());
            for (key, is_scalar) in [(b"alpha".as_slice(), scalar), (b"beta".as_slice(), false)] {
                bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
                bytes.extend_from_slice(key);
                if is_scalar {
                    bytes.extend_from_slice(&4_u32.to_le_bytes());
                    bytes.extend_from_slice(&1_u32.to_le_bytes());
                } else {
                    bytes.extend_from_slice(&9_u32.to_le_bytes());
                    bytes.extend_from_slice(&0_u32.to_le_bytes());
                    bytes.extend_from_slice(&array_count.to_le_bytes());
                    bytes.resize(bytes.len() + array_count as usize, 127);
                }
            }
            bytes.resize(bytes.len().div_ceil(32) * 32, 0);
            let length = bytes.len() as u64;
            {
                let reader = std::io::Cursor::new(bytes);
                let file_len = length;
                let mut original = tenta_model_formats::GgufReadConstruction::holding(
                    tenta_model_formats::GgufReadInput::Reader { reader, file_len },
                    tenta_model_formats::GgufLimits {
                        array_elements: 4_000_000,
                        aggregate_array_elements: 8_000_000,
                        metadata_values: 8_000_000,
                        ..tenta_model_formats::GgufLimits::default()
                    },
                );
                GgufDocument::read(&mut original, None)
                    .expect("actual source valid under the declared parser limits");
                match original.into_ready() {
                    tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
                    tenta_model_formats::GgufReadOutcome::Interrupted(original) => {
                        panic!("GGUF fixture interrupted: {:?}", original.refusal())
                    }
                }
            }
        }

        // ADR-0012 aggregate-limit amendment (2026-10-03): both running totals are bounded by
        // GGUF_AGGREGATE_METADATA_LIMIT, 4,000,000.
        assert_eq!(GGUF_AGGREGATE_METADATA_LIMIT, 4_000_000);
        let below_limit = document(false, 1_999_998);
        let accepted = GgufWeightSource::of(below_limit.document())
            .expect("two actual arrays within the shared source projection limits");
        assert_eq!(accepted.metadata.len(), 2);
        // One scalar, one array root and 3,999,998 elements: exactly 4,000,000 values.
        let at_limit = document(true, 3_999_998);
        GgufWeightSource::of(at_limit.document()).expect("values at the shared limit");

        let arrays = document(false, 2_000_001);
        assert!(matches!(
            GgufWeightSource::of(arrays.document()),
            Err(ModelRuntimeRefusal::LimitExceeded {
                name: "GGUF metadata array elements",
                value: 4_000_002,
                limit: 4_000_000,
            })
        ));
        let scalar_then_array = document(true, 3_999_999);
        assert!(matches!(
            GgufWeightSource::of(scalar_then_array.document()),
            Err(ModelRuntimeRefusal::LimitExceeded {
                name: "GGUF metadata values",
                value: 4_000_001,
                limit: 4_000_000,
            })
        ));
    }

    /// The three frozen Gemma 4 12B bench files (about 1.3 million metadata array elements each)
    /// pass both the reader and this projection under the shared 4,000,000 default. Reads about
    /// 14 GB; fails when a file is absent.
    #[test]
    #[ignore = "reads the three frozen Gemma 4 12B bench files from <test models>/bench"]
    fn frozen_gemma_4_12b_metadata_projects_under_the_shared_default() {
        for (name, entries) in [
            ("gemma-4-12b-it-Q4_K_M.gguf", 58),
            ("gemma-4-12B-qat-Q4_K_XL.gguf", 48),
            ("mtp-gemma-4-12B-Q4_0.gguf", 44),
        ] {
            let path = std::path::Path::new(tenta_test_models::path("bench")).join(name);
            assert!(
                path.is_file(),
                "{} is absent: this ignored test needs the frozen bench file",
                path.display()
            );
            let mut original = tenta_model_formats::GgufReadConstruction::<std::io::Empty>::holding(
                tenta_model_formats::GgufReadInput::Path { path },
                tenta_model_formats::GgufLimits::default(),
            );
            let read = GgufDocument::read(&mut original, None);
            assert!(read.is_ok(), "{name}: {:?}", original.refusal());
            let tenta_model_formats::GgufReadOutcome::Ready(ready) = original.into_ready() else {
                panic!("{name}: read incomplete");
            };
            let source = GgufWeightSource::of(ready.document())
                .unwrap_or_else(|refusal| panic!("{name}: {refusal:?}"));
            assert_eq!(source.metadata.len(), entries, "{name}");
        }
    }
}

#[cfg(test)]
mod safetensors_current_source_tests {
    use super::{
        ModelRuntimeRefusal, SafetensorsWeightSource, SourcePayload, SourceStorageGeometry,
        SourceValueIdentity, WeightArtifactSource,
    };
    use tenta_model_formats::{SafetensorsDocument, SafetensorsLimits};

    #[test]
    fn legal_empty_source_names_do_not_invent_named_registry_bindings() {
        let header = br#"{"":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header);
        bytes.push(0);
        let document =
            tenta_model_formats::SafetensorsBudget::single_file(SafetensorsLimits::default())
                .and_then(|mut budget| {
                    SafetensorsDocument::read(bytes.as_slice(), bytes.len() as u64, &mut budget)
                })
                .expect("legal source name");
        let source = SafetensorsWeightSource::of(&document).expect("actual byte geometry");
        assert!(matches!(
            crate::weights::load::test_support::refusal(
                &crate::weights::load::test_support::registry_body(source)
            ),
            Some(&ModelRuntimeRefusal::SourceGeometryInvalid(
                "unnamed source binding"
            ))
        ));
    }

    #[test]
    fn current_byte_aligned_dtypes_use_the_original_registry_without_numeric_invention() {
        let cases = [
            (
                include_bytes!(
                    "../../model-formats/tests/fixtures/safetensors-source/f8-e8m0.safetensors"
                )
                .as_slice(),
                8,
                2u64,
                72u64,
            ),
            (
                include_bytes!(
                    "../../model-formats/tests/fixtures/safetensors-source/f8-e4m3fnuz.safetensors"
                )
                .as_slice(),
                8,
                2u64,
                72u64,
            ),
            (
                include_bytes!(
                    "../../model-formats/tests/fixtures/safetensors-source/f8-e5m2fnuz.safetensors"
                )
                .as_slice(),
                8,
                2u64,
                72u64,
            ),
            (
                include_bytes!(
                    "../../model-formats/tests/fixtures/safetensors-source/c64.safetensors"
                )
                .as_slice(),
                64,
                1u64,
                64u64,
            ),
        ];
        for (bytes, bits, elements, offset) in cases {
            let document =
                tenta_model_formats::SafetensorsBudget::single_file(SafetensorsLimits::default())
                    .and_then(|mut budget| {
                        SafetensorsDocument::read(bytes, bytes.len() as u64, &mut budget)
                    })
                    .expect("actual literal source");
            let source = SafetensorsWeightSource::of(&document).expect("byte-aligned geometry");
            let registry_owner = crate::weights::load::test_support::registry_body(source);
            let source = registry_owner.source();
            let registry = registry_owner
                .registry()
                .expect("actual original declaration path");
            assert_eq!(registry.len(), 1);
            let tensor = source.tensors().first().expect("actual tensor");
            assert_eq!(
                tensor.source_encoding().geometry(),
                SourceStorageGeometry::Bits(bits)
            );
            assert_eq!(
                tensor.source_encoding().value_identity(),
                &SourceValueIdentity::SourceOnly
            );
            assert_eq!(tensor.dimensions(), &[elements]);
            match tensor.payload() {
                SourcePayload::Dense {
                    range,
                    element_bytes,
                    ..
                } => {
                    assert_eq!(range.artifact, 0);
                    assert_eq!(range.offset, offset);
                    assert_eq!(range.length, elements * u64::from(bits / 8));
                    assert_eq!(*element_bytes, u64::from(bits / 8));
                }
                other => panic!("literal byte geometry changed: {other:?}"),
            }
        }
    }

    #[test]
    fn unresolved_subbyte_order_is_not_fabricated_as_dense_or_known_bitpacked() {
        for bytes in [
            include_bytes!("../../model-formats/tests/fixtures/safetensors-source/f4.safetensors")
                .as_slice(),
            include_bytes!(
                "../../model-formats/tests/fixtures/safetensors-source/f6-e2m3.safetensors"
            )
            .as_slice(),
            include_bytes!(
                "../../model-formats/tests/fixtures/safetensors-source/f6-e3m2.safetensors"
            )
            .as_slice(),
        ] {
            let document =
                tenta_model_formats::SafetensorsBudget::single_file(SafetensorsLimits::default())
                    .and_then(|mut budget| {
                        SafetensorsDocument::read(bytes, bytes.len() as u64, &mut budget)
                    })
                    .expect("valid aligned packed source grammar");
            assert!(matches!(
                SafetensorsWeightSource::of(&document),
                Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "byte source width"
                ))
            ));
        }
    }
}

/// The original safetensors producer over an immutable explicit indexed set.
#[derive(Clone, Debug, PartialEq)]
pub struct SafetensorsSetWeightSource {
    artifact_hash: ContentHash,
    artifact_len: u64,
    format: WeightArtifactFormat,
    artifacts: Vec<SourceArtifactFact>,
    metadata: ArtifactMetadata,
    tensors: Vec<SourceTensorDescriptor>,
}

impl SafetensorsSetWeightSource {
    pub fn of(set: &tenta_model_formats::SafetensorsSet<'_>) -> ModelRuntimeResult<Self> {
        let mut count = 0u64;
        for member in set.members() {
            count = count
                .checked_add(member.document().tensors().len() as u64)
                .ok_or(ModelRuntimeRefusal::ArithmeticOverflow {
                    site: ModelArithmeticSite::TensorByteLength,
                })?;
        }
        if count > MAX_ARTIFACT_TENSORS {
            return Err(ModelRuntimeRefusal::LimitExceeded {
                name: "artifact tensors",
                value: count,
                limit: MAX_ARTIFACT_TENSORS,
            });
        }
        let mut members: Vec<_> = set.members().iter().collect();
        members.sort_by_key(|member| member.locator());
        let primary = members
            .first()
            .ok_or(ModelRuntimeRefusal::SourceGeometryInvalid(
                "missing primary source artifact",
            ))?;
        let domain = tenta_core_types::SchemaId::new("safetensors-artifact", 1)
            .map_err(ModelRuntimeRefusal::Core)?;
        let artifact_hash = ContentHash::new(domain, primary.document().sha256());
        let artifact_len = primary.document().file_len();
        let mut artifacts = Vec::with_capacity(members.len() + 1);
        let mut tensors = Vec::with_capacity(
            usize::try_from(count)
                .map_err(|_| ModelRuntimeRefusal::SourceGeometryInvalid("tensor count"))?,
        );
        let mut metadata = ArtifactMetadata::new();
        for (ordinal, member) in members.into_iter().enumerate() {
            let ordinal = u32::try_from(ordinal)
                .map_err(|_| ModelRuntimeRefusal::SourceGeometryInvalid("artifact ordinal"))?;
            let mut source = SafetensorsWeightSource::of(member.document())?;
            artifacts.push(SourceArtifactFact {
                ordinal,
                role: 0,
                relative_locator: member.locator().to_owned(),
                archive_member: None,
                format: WeightArtifactFormat::Safetensors,
                byte_length: source.artifact_len,
                declared_hash: Some(source.artifact_hash.clone()),
                derivation: None,
            });
            if ordinal == 0 {
                metadata = std::mem::take(&mut source.metadata);
            }
            for mut descriptor in source.tensors {
                match &mut descriptor.payload {
                    SourcePayload::Dense { range, .. } => range.artifact = ordinal,
                    SourcePayload::Empty => {}
                    _ => {
                        return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                            "safetensors payload",
                        ));
                    }
                }
                tensors.push(descriptor);
            }
        }
        let index_domain = tenta_core_types::SchemaId::new("safetensors-index-artifact", 1)
            .map_err(ModelRuntimeRefusal::Core)?;
        artifacts.push(SourceArtifactFact {
            ordinal: u32::try_from(artifacts.len())
                .map_err(|_| ModelRuntimeRefusal::SourceGeometryInvalid("artifact ordinal"))?,
            role: 1,
            relative_locator: set.index_locator().to_owned(),
            archive_member: None,
            format: WeightArtifactFormat::Vendor {
                vendor: SemanticName::new("huggingface").map_err(ModelRuntimeRefusal::Numeric)?,
                format: SemanticName::new("safetensors-index")
                    .map_err(ModelRuntimeRefusal::Numeric)?,
                version: 2,
            },
            byte_length: set.index_bytes().len() as u64,
            declared_hash: Some(ContentHash::new(index_domain, set.index_sha256())),
            derivation: None,
        });
        source_artifact_facts_digest(&artifacts)?;
        Ok(Self {
            artifact_hash,
            artifact_len,
            format: WeightArtifactFormat::Safetensors,
            artifacts,
            metadata,
            tensors,
        })
    }
}

impl WeightArtifactSource for SafetensorsSetWeightSource {
    fn format(&self) -> &WeightArtifactFormat {
        &self.format
    }
    fn artifact_hash(&self) -> &ContentHash {
        &self.artifact_hash
    }
    fn artifact_len(&self) -> u64 {
        self.artifact_len
    }
    fn source_artifacts(&self) -> &[SourceArtifactFact] {
        &self.artifacts
    }
    fn metadata(&self) -> &ArtifactMetadata {
        &self.metadata
    }
    fn tensors(&self) -> &[SourceTensorDescriptor] {
        &self.tensors
    }
}

#[cfg(test)]
mod safetensors_index_source_tests {
    use super::*;
    use tenta_model_formats::{SafetensorsCollectionLimits, read_indexed_set};

    const A: &[u8] =
        include_bytes!("../../model-formats/tests/fixtures/safetensors-index-source/a.st");
    const B: &[u8] =
        include_bytes!("../../model-formats/tests/fixtures/safetensors-index-source/b.st");
    const TWO: &[u8] = include_bytes!(
        "../../model-formats/tests/fixtures/safetensors-index-source/two.index.json"
    );

    #[test]
    fn indexed_real_primary_and_artifact_identity_match_independent_literals() {
        for (members, expected) in [
            (
                vec![("a.st", A), ("b.st", B)],
                "dd1eecb51780b890d32637c6d4707dbc1a2da807c0c573ec32123d99227b9cdb",
            ),
            (
                vec![("b.st", B), ("a.st", A)],
                "dd1eecb51780b890d32637c6d4707dbc1a2da807c0c573ec32123d99227b9cdb",
            ),
        ] {
            let set = read_indexed_set(
                "model.index.json",
                TWO,
                &members,
                SafetensorsCollectionLimits::default(),
            )
            .expect("literal indexed source");
            let source = SafetensorsSetWeightSource::of(&set)
                .expect("actual byte-aligned source declarations");
            let registry_owner = crate::weights::load::test_support::registry_body(source);
            let source = registry_owner.source();
            let registry = registry_owner.registry().expect("real weights primary");
            assert_eq!(registry.source_artifacts().len(), 3);
            let artifacts = source.source_artifacts();
            let primary = artifacts.first().expect("actual primary");
            assert_eq!(primary.relative_locator, "a.st");
            assert_eq!(primary.role, 0);
            assert_eq!(primary.byte_length, 68);
            assert_eq!(primary.format, WeightArtifactFormat::Safetensors);
            assert_eq!(
                source.artifact_hash(),
                primary
                    .declared_hash
                    .as_ref()
                    .expect("actual artifact hash")
            );
            let digest = source_artifact_facts_digest(artifacts).expect("original transcript");
            let hex: String = digest
                .digest()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect();
            assert_eq!(hex, expected);
            assert_eq!(source.tensors().len(), 2);
            for (ordinal, tensor) in source.tensors().iter().enumerate() {
                assert!(
                    matches!(tensor.payload(), SourcePayload::Dense { range, .. }
                    if range.artifact as usize == ordinal && range.offset == 64 && range.length == 4)
                );
            }
        }
    }

    #[test]
    fn one_actual_member_still_retains_index_and_empty_map_has_no_fake_primary() {
        let set = read_indexed_set(
            "model.index.json",
            include_bytes!(
                "../../model-formats/tests/fixtures/safetensors-index-source/one.index.json"
            ),
            &[("a.st", A)],
            SafetensorsCollectionLimits::default(),
        )
        .expect("single actual member");
        let source = SafetensorsSetWeightSource::of(&set).expect("single actual member source");
        assert_eq!(source.source_artifacts().len(), 2);
        let digest =
            source_artifact_facts_digest(source.source_artifacts()).expect("original transcript");
        let hex: String = digest
            .digest()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(
            hex,
            "25945ff346d52081ea7c376aa4fdb7fffa0156ed2f032bd71b8ad8dcb055f581"
        );
        let empty = read_indexed_set(
            "model.index.json",
            include_bytes!(
                "../../model-formats/tests/fixtures/safetensors-index-source/empty.index.json"
            ),
            &[],
            SafetensorsCollectionLimits::default(),
        )
        .expect("empty source grammar");
        assert!(matches!(
            SafetensorsSetWeightSource::of(&empty),
            Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "missing primary source artifact"
            ))
        ));
    }
    #[test]
    fn index_override_changes_full_identity_and_member_metadata_stays_separate() {
        let base = read_indexed_set(
            "model.index.json",
            TWO,
            &[("a.st", A), ("b.st", B)],
            SafetensorsCollectionLimits::default(),
        )
        .expect("literal base");
        let overridden = read_indexed_set(
            "model.index.json",
            include_bytes!(
                "../../model-formats/tests/fixtures/safetensors-index-source/override.index.json"
            ),
            &[("a.st", A), ("b.st", B)],
            SafetensorsCollectionLimits::default(),
        )
        .expect("literal override");
        let base_source = SafetensorsSetWeightSource::of(&base).expect("base source");
        let override_source = SafetensorsSetWeightSource::of(&overridden).expect("override source");
        let override_source_owner =
            crate::weights::load::test_support::registry_body(override_source);
        override_source_owner
            .registry()
            .expect("override remains valid declarations");
        let override_source = override_source_owner.source();
        assert_eq!(base_source.artifact_hash(), override_source.artifact_hash());
        assert_eq!(base_source.tensors(), override_source.tensors());
        let changed = source_artifact_facts_digest(override_source.source_artifacts())
            .expect("override transcript");
        let hex: String = changed
            .digest()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(
            hex,
            "fe1d154fab15f2d49be70d707838c6c25614a636ad7679c1fbfc9795a736a147"
        );
        assert_ne!(
            source_artifact_facts_digest(base_source.source_artifacts()).expect("base transcript"),
            changed
        );
        let primary_bytes = include_bytes!(
            "../../model-formats/tests/fixtures/safetensors-index-source/a-metadata.st"
        )
        .as_slice();
        let secondary_bytes = include_bytes!(
            "../../model-formats/tests/fixtures/safetensors-index-source/b-metadata.st"
        )
        .as_slice();
        let set = read_indexed_set(
            "model.index.json",
            TWO,
            &[("a.st", primary_bytes), ("b.st", secondary_bytes)],
            SafetensorsCollectionLimits::default(),
        )
        .expect("distinct original member metadata");
        let source = SafetensorsSetWeightSource::of(&set).expect("primary metadata producer");
        let source_owner = crate::weights::load::test_support::registry_body(source);
        source_owner.registry().expect("actual registry source");
        let source = source_owner.source();
        assert_eq!(
            source.metadata().get("origin"),
            Some(&MetadataScalar::Text("primary".into()))
        );
        assert!(source.metadata().get("total_size").is_none());
        assert_eq!(
            set.metadata()
                .and_then(|rows| rows.first())
                .map(|(_, hint)| hint.as_unsigned()),
            Some(Ok(Some(99)))
        );
        let origins: Vec<_> = set
            .members()
            .iter()
            .map(|member| member.document().metadata("origin"))
            .collect();
        assert_eq!(origins, vec![Some("primary"), Some("secondary")]);
    }
}

/// Original ModelProto declarations translated without decoding numerical tensor values.
///
/// It exists only inside the [`OnnxSourceConstruction`] it was converted in, which retains the
/// original document beside it and lends it read-only: there is no take, clone or extraction of
/// this child through that owner (ADR-0012 amendment on model-load stage ownership).
#[derive(Debug, PartialEq)]
pub struct OnnxWeightSource {
    artifact_hash: ContentHash,
    artifact_len: u64,
    format: WeightArtifactFormat,
    artifacts: Vec<SourceArtifactFact>,
    metadata: ArtifactMetadata,
    tensors: Vec<SourceTensorDescriptor>,
}

/// The converter's own counters (charge contract section 9): separate from the reader's
/// `ModelBudget` and from the construction budget of a load, and unchanged by B1.
#[derive(Debug, Default)]
struct OnnxConversionUsage {
    objects: u64,
    text_bytes: u64,
    shape_slots: u64,
    work: u64,
}
impl OnnxConversionUsage {
    fn charge(
        counter: &mut u64,
        count: u64,
        limit: u64,
        kind: &'static str,
    ) -> ModelRuntimeResult<()> {
        let next = counter
            .checked_add(count)
            .ok_or(ModelRuntimeRefusal::ArithmeticOverflow {
                site: ModelArithmeticSite::TensorByteLength,
            })?;
        if next > limit {
            return Err(ModelRuntimeRefusal::SourceGeometryInvalid(kind));
        }
        *counter = next;
        Ok(())
    }
    fn objects(&mut self, count: u64) -> ModelRuntimeResult<()> {
        Self::charge(&mut self.objects, count, 1_000_000, "ONNX adapter objects")
    }
    fn text(&mut self, count: usize) -> ModelRuntimeResult<()> {
        Self::charge(
            &mut self.text_bytes,
            count as u64,
            64 << 20,
            "ONNX adapter text bytes",
        )
    }
    fn work(&mut self, count: u64) -> ModelRuntimeResult<()> {
        Self::charge(&mut self.work, count, 20_000_000, "ONNX adapter work")
    }
    fn shape(&mut self, count: usize) -> ModelRuntimeResult<()> {
        Self::charge(
            &mut self.shape_slots,
            count as u64,
            1_000_000,
            "ONNX adapter shape slots",
        )
    }
}

struct OnnxResourceVisitor<'model, 'source> {
    document: &'model tenta_model_formats::onnx::ModelDocument<'source>,
    resources: &'model mut BTreeMap<&'source str, &'source [u8]>,
    usage: &'model mut OnnxConversionUsage,
}
impl<'source> OnnxResourceVisitor<'_, 'source> {
    fn tensor(
        &mut self,
        tensor: &tenta_model_formats::onnx::TensorDocument<'source>,
    ) -> ModelRuntimeResult<()> {
        self.usage.objects(1)?;
        if let tenta_model_formats::onnx::Payload::External { location, .. } = tensor.payload() {
            if location == self.document.primary_locator() {
                return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "ONNX external self-reference pending",
                ));
            }
            self.usage.work(self.document.artifacts().len() as u64)?;
            let bytes = self
                .document
                .artifacts()
                .iter()
                .find_map(|&(name, bytes)| (name == location).then_some(bytes))
                .ok_or(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "ONNX external association",
                ))?;
            if !self.resources.contains_key(location) {
                if self.resources.len() >= 65_535 {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "ONNX adapter artifact count",
                    ));
                }
                self.usage.objects(1)?;
                self.resources.insert(location, bytes);
            }
        }
        Ok(())
    }
    fn sparse(
        &mut self,
        sparse: &tenta_model_formats::onnx::SparseTensorDocument<'source>,
    ) -> ModelRuntimeResult<()> {
        self.usage.objects(1)?;
        self.tensor(sparse.values())?;
        if let Some(indices) = sparse.indices() {
            self.tensor(indices)?;
        }
        Ok(())
    }
    fn attribute(
        &mut self,
        attribute: &tenta_model_formats::onnx::Attribute<'source>,
        depth: u32,
    ) -> ModelRuntimeResult<()> {
        self.usage.objects(1)?;
        for tensor in attribute.tensors() {
            self.tensor(tensor)?;
        }
        for sparse in attribute.sparse_tensors() {
            self.sparse(sparse)?;
        }
        for graph in attribute.graphs() {
            self.graph(graph, depth + 1)?;
        }
        Ok(())
    }
    fn node(
        &mut self,
        node: &tenta_model_formats::onnx::NodeDocument<'source>,
        depth: u32,
    ) -> ModelRuntimeResult<()> {
        self.usage.objects(1)?;
        for attribute in node.attributes() {
            self.attribute(attribute, depth)?;
        }
        Ok(())
    }
    fn graph(
        &mut self,
        graph: &tenta_model_formats::onnx::GraphDocument<'source>,
        depth: u32,
    ) -> ModelRuntimeResult<()> {
        if depth >= 64 {
            return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "ONNX adapter graph depth",
            ));
        }
        self.usage.objects(1)?;
        for tensor in graph.initializers() {
            self.tensor(tensor)?;
        }
        for sparse in graph.sparse_initializers() {
            self.sparse(sparse)?;
        }
        for node in graph.nodes() {
            self.node(node, depth)?;
        }
        Ok(())
    }
    fn model(&mut self) -> ModelRuntimeResult<()> {
        self.graph(self.document.graph(), 0)?;
        for function in self.document.functions() {
            self.usage.objects(1)?;
            for attribute in function.defaults() {
                self.attribute(attribute, 0)?;
            }
            for node in function.nodes() {
                self.node(node, 0)?;
            }
        }
        Ok(())
    }
}

/// Where the original ONNX converter stands. Each step is recorded before its first fallible
/// operation, so an interrupted conversion says where it stopped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OnnxConversionStep {
    /// `OnnxWeightSource::of` has not run.
    #[default]
    Unstarted,
    /// The top-level tensor count, the format, IR and reader tests and the artifact hash.
    Admission,
    /// The resource visitor over the model graph, its nested graphs and its functions.
    Resources,
    /// The primary artifact fact.
    PrimaryArtifact,
    /// The facts of the retained external resources.
    ExternalArtifacts,
    /// The metadata entries.
    Metadata,
    /// The dense initializer with this index.
    DenseInitializer(usize),
    /// The sparse initializer with this index.
    SparseInitializer(usize),
    /// The artifact lengths.
    ArtifactLengths,
    /// `validate_source` of the tensor with this index.
    Validation(usize),
    /// The facts digest.
    FactsDigest,
    /// The completed source is installed.
    Complete,
}

/// Which part of the current initializer the tensor helper is converting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxTensorPart {
    Dense,
    SparseValues,
    SparseIndices,
}

/// The partial fields of the initializer being converted, held before each next fallible step.
#[derive(Debug, Default)]
pub struct OnnxTensorProgress<'source> {
    part: Option<OnnxTensorPart>,
    name: Option<&'source str>,
    encoding: Option<SourceEncoding>,
    items: Vec<SourceRange>,
    chunks: Vec<WireValueChunk>,
    sparse_encoding: Option<SourceEncoding>,
    sparse_values: Option<SourceTensorDescriptor>,
    sparse_indices: Option<SourceTensorDescriptor>,
}

impl<'source> OnnxTensorProgress<'source> {
    #[must_use]
    pub const fn part(&self) -> Option<OnnxTensorPart> {
        self.part
    }
    /// The source name of the tensor part being converted, a slice of the original bytes.
    #[must_use]
    pub const fn name(&self) -> Option<&'source str> {
        self.name
    }
    #[must_use]
    pub const fn encoding(&self) -> Option<&SourceEncoding> {
        self.encoding.as_ref()
    }
    /// The byte-string ranges collected so far.
    #[must_use]
    pub fn items(&self) -> &[SourceRange] {
        &self.items
    }
    /// The wire chunks collected so far.
    #[must_use]
    pub fn chunks(&self) -> &[WireValueChunk] {
        &self.chunks
    }
    #[must_use]
    pub const fn sparse_encoding(&self) -> Option<&SourceEncoding> {
        self.sparse_encoding.as_ref()
    }
    #[must_use]
    pub const fn sparse_values(&self) -> Option<&SourceTensorDescriptor> {
        self.sparse_values.as_ref()
    }
    #[must_use]
    pub const fn sparse_indices(&self) -> Option<&SourceTensorDescriptor> {
        self.sparse_indices.as_ref()
    }
}

/// The converter's retained destinations: its counters, the resource map, the artifact facts,
/// metadata entries and descriptors issued so far, the current initializer's partial fields, the
/// artifact lengths and the validation progress. The completed source takes the issued values.
#[derive(Debug, Default)]
pub struct OnnxConversionProgress<'source> {
    step: OnnxConversionStep,
    usage: OnnxConversionUsage,
    format: Option<WeightArtifactFormat>,
    artifact_hash: Option<ContentHash>,
    resources: BTreeMap<&'source str, &'source [u8]>,
    artifacts: Vec<SourceArtifactFact>,
    metadata: ArtifactMetadata,
    tensors: Vec<SourceTensorDescriptor>,
    current: OnnxTensorProgress<'source>,
    lengths: Vec<u64>,
    validated: usize,
}

impl<'source> OnnxConversionProgress<'source> {
    #[must_use]
    pub const fn step(&self) -> OnnxConversionStep {
        self.step
    }
    /// The external resources the visitor retained: locator and bytes, both borrowed from the
    /// caller's owners.
    #[must_use]
    pub const fn resources(&self) -> &BTreeMap<&'source str, &'source [u8]> {
        &self.resources
    }
    /// The artifact facts issued so far, until the completed source takes them.
    #[must_use]
    pub fn artifacts(&self) -> &[SourceArtifactFact] {
        &self.artifacts
    }
    /// The metadata declared so far, until the completed source takes it.
    #[must_use]
    pub const fn metadata(&self) -> &ArtifactMetadata {
        &self.metadata
    }
    /// The descriptors issued so far, until the completed source takes them.
    #[must_use]
    pub fn tensors(&self) -> &[SourceTensorDescriptor] {
        &self.tensors
    }
    /// The partial fields of the current initializer.
    #[must_use]
    pub const fn current(&self) -> &OnnxTensorProgress<'source> {
        &self.current
    }
    #[must_use]
    pub fn lengths(&self) -> &[u64] {
        &self.lengths
    }
    /// How many descriptors passed `validate_source`.
    #[must_use]
    pub const fn validated(&self) -> usize {
        self.validated
    }
    /// The converter's own counters `(objects, text bytes, work, shape slots)`, read-only. They
    /// belong to the converter alone (charge contract section 9): no load budget reads, adds or
    /// resets them.
    #[must_use]
    pub const fn conversion_usage(&self) -> (u64, u64, u64, u64) {
        (
            self.usage.objects,
            self.usage.text_bytes,
            self.usage.work,
            self.usage.shape_slots,
        )
    }
}

/// Which slot holds the source construction's first cause. Written once, never cleared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OnnxSourceCause {
    Refusal,
    Panic,
}

/// The retained owner of one ONNX source conversion: the moved original `ModelDocument`, the
/// converter's usage and phase, every partial destination, the completed [`OnnxWeightSource`] and
/// the first typed refusal or raw panic. Neither `Clone` nor `Copy`; its state lives in one
/// allocation, so moving it into a load body keeps every projection's address.
///
/// The document's primary and external bytes stay borrowed from the caller's owners, which must
/// outlive the construction (corpus W02):
///
/// ```compile_fail,E0505
/// use tenta_model_formats::onnx::{ModelBudget, read_model};
/// use tenta_model_runtime::{OnnxSourceConstruction, OnnxWeightSource};
/// fn w02(bytes: Vec<u8>, budget: &mut ModelBudget) {
///     let Ok(document) = read_model(&bytes, "model.onnx", &[], budget) else { return };
///     let mut construction = OnnxSourceConstruction::holding(document);
///     drop(bytes);
///     let _ = OnnxWeightSource::of(&mut construction);
/// }
/// ```
///
/// and the same code compiles when the construction ends first:
///
/// ```
/// use tenta_model_formats::onnx::{ModelBudget, read_model};
/// use tenta_model_runtime::{OnnxSourceConstruction, OnnxWeightSource};
/// fn w02(bytes: Vec<u8>, budget: &mut ModelBudget) {
///     let Ok(document) = read_model(&bytes, "model.onnx", &[], budget) else { return };
///     let mut construction = OnnxSourceConstruction::holding(document);
///     let _ = OnnxWeightSource::of(&mut construction);
///     drop(construction);
///     drop(bytes);
/// }
/// ```
///
/// It is not `Clone` (W05):
///
/// ```compile_fail,E0277
/// fn assert_clone<T: Clone>() {}
/// assert_clone::<tenta_model_runtime::OnnxSourceConstruction<'static>>();
/// ```
pub struct OnnxSourceConstruction<'source> {
    state: Box<OnnxSourceState<'source>>,
}

struct OnnxSourceState<'source> {
    document: tenta_model_formats::onnx::ModelDocument<'source>,
    conversion: load::ModelLoadPhaseState,
    progress: OnnxConversionProgress<'source>,
    completed: Option<OnnxWeightSource>,
    first: Option<OnnxSourceCause>,
    refusal: Option<ModelRuntimeRefusal>,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

impl fmt::Debug for OnnxSourceConstruction<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OnnxSourceConstruction")
            .field("conversion", &self.state.conversion)
            .field("step", &self.state.progress.step)
            .field("completed", &self.state.completed.is_some())
            .field("first", &self.state.first)
            .field("refusal", &self.state.refusal)
            .field("panic", &self.state.panic.is_some())
            .finish_non_exhaustive()
    }
}

impl<'source> OnnxSourceConstruction<'source> {
    /// Moves the successful original document into the construction's one allocation, before any
    /// conversion effect. It does not copy or reparse the document.
    #[must_use]
    pub fn holding(document: tenta_model_formats::onnx::ModelDocument<'source>) -> Self {
        Self {
            state: Box::new(OnnxSourceState {
                document,
                conversion: load::ModelLoadPhaseState::Unentered,
                progress: OnnxConversionProgress::default(),
                completed: None,
                first: None,
                refusal: None,
                panic: None,
            }),
        }
    }

    /// The original document: a direct shared borrow of the retained field.
    #[must_use]
    pub fn document(&self) -> &tenta_model_formats::onnx::ModelDocument<'source> {
        &self.state.document
    }

    /// The converter's first cause, selected by reference.
    #[must_use]
    pub fn cause(&self) -> Option<load::ModelLoadSourceCauseView<'_>> {
        match self.state.first? {
            OnnxSourceCause::Refusal => self
                .state
                .refusal
                .as_ref()
                .map(load::ModelLoadSourceCauseView::Refusal),
            OnnxSourceCause::Panic => self.state.panic.as_deref().map(|payload| {
                load::ModelLoadSourceCauseView::Panic(tenta_graph::RetainedPanicView::new(payload))
            }),
        }
    }

    /// Where the conversion stands: Entered before its first effect, Returned only once the
    /// completed source is installed.
    #[must_use]
    pub const fn conversion(&self) -> load::ModelLoadPhaseState {
        self.state.conversion
    }

    /// The converter's retained partial destinations.
    #[must_use]
    pub const fn progress(&self) -> &OnnxConversionProgress<'source> {
        &self.state.progress
    }

    /// The completed source, read-only, once the conversion returned.
    #[must_use]
    pub const fn completed(&self) -> Option<&OnnxWeightSource> {
        self.state.completed.as_ref()
    }

    /// The conversion: fences, then the original converter inside one effects guard whose closure
    /// only borrows destinations that already exist in the construction.
    fn convert(&mut self) -> Result<(), crate::error::ModelLoadInterrupted> {
        let state = &mut *self.state;
        if state.first.is_some() {
            return Err(crate::error::ModelLoadInterrupted::Source);
        }
        if state.conversion != load::ModelLoadPhaseState::Unentered {
            // A second conversion neither resets the counters nor redoes the work, and the
            // completed child it would have replaced stays where it is.
            state.deposit(ModelRuntimeRefusal::LoadProtocol {
                phase: tenta_graph::ConstructionPhase::Artifact,
                violation: crate::error::LoadProtocolViolation::Reentry,
            });
            return Err(crate::error::ModelLoadInterrupted::Source);
        }
        state.conversion = load::ModelLoadPhaseState::Entered;
        let reply = {
            let OnnxSourceState {
                document,
                progress,
                completed,
                ..
            } = &mut *state;
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                onnx_conversion(document, progress, completed)
            }))
        };
        match reply {
            Ok(Ok(())) => {
                state.conversion = load::ModelLoadPhaseState::Returned;
                Ok(())
            }
            Ok(Err(refusal)) => {
                state.deposit(refusal);
                Err(crate::error::ModelLoadInterrupted::Source)
            }
            Err(payload) => {
                if state.first.is_none() {
                    state.panic = Some(payload);
                    state.first = Some(OnnxSourceCause::Panic);
                }
                Err(crate::error::ModelLoadInterrupted::Source)
            }
        }
    }
}

impl OnnxSourceState<'_> {
    /// Keeps the first typed refusal; a later one is dropped and the first stays.
    fn deposit(&mut self, refusal: ModelRuntimeRefusal) {
        if self.first.is_none() {
            self.refusal = Some(refusal);
            self.first = Some(OnnxSourceCause::Refusal);
        }
    }
}

/// The construction projects its completed source, and only while it holds no cause.
impl load::ModelLoadSource for OnnxSourceConstruction<'_> {
    fn declaration(&self) -> Option<&dyn WeightArtifactSource> {
        if self.state.first.is_some() {
            return None;
        }
        self.state
            .completed
            .as_ref()
            .map(|source| source as &dyn WeightArtifactSource)
    }

    fn source_cause(&self) -> Option<load::ModelLoadSourceCauseView<'_>> {
        self.cause()
    }
}

/// A slot the conversion filled two statements earlier, taken for the completed value.
fn held<T>(slot: &mut Option<T>) -> ModelRuntimeResult<T> {
    slot.take().ok_or(ModelRuntimeRefusal::LoadProtocol {
        phase: tenta_graph::ConstructionPhase::Artifact,
        violation: crate::error::LoadProtocolViolation::StageMismatch,
    })
}

/// The original converter, in its original charge and refusal order, writing every partial value
/// into the retained progress before the next fallible step.
fn onnx_conversion<'source>(
    document: &tenta_model_formats::onnx::ModelDocument<'source>,
    progress: &mut OnnxConversionProgress<'source>,
    completed: &mut Option<OnnxWeightSource>,
) -> ModelRuntimeResult<()> {
    use sha2::Digest;
    let OnnxConversionProgress {
        step,
        usage,
        format: format_slot,
        artifact_hash: hash_slot,
        resources,
        artifacts,
        metadata,
        tensors,
        current,
        lengths,
        validated,
    } = progress;
    *step = OnnxConversionStep::Admission;
    let top_count = document
        .graph()
        .initializers()
        .len()
        .checked_add(document.graph().sparse_initializers().len())
        .ok_or(ModelRuntimeRefusal::ArithmeticOverflow {
            site: ModelArithmeticSite::TensorElementCount,
        })?;
    if top_count as u64 > MAX_ARTIFACT_TENSORS {
        return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
            "ONNX adapter tensor count",
        ));
    }
    let format: &WeightArtifactFormat = format_slot.insert(WeightArtifactFormat::Vendor {
        vendor: SemanticName::new("onnx").map_err(ModelRuntimeRefusal::Numeric)?,
        format: SemanticName::new("protobuf").map_err(ModelRuntimeRefusal::Numeric)?,
        version: u32::try_from(document.ir_version())
            .map_err(|_| ModelRuntimeRefusal::SourceGeometryInvalid("ONNX source IR"))?,
    });
    format.require_reader()?;
    let artifact_hash: &ContentHash = hash_slot.insert(ContentHash::new(
        tenta_core_types::SchemaId::new("onnx-artifact", 1).map_err(ModelRuntimeRefusal::Core)?,
        document.sha256(),
    ));
    *step = OnnxConversionStep::Resources;
    OnnxResourceVisitor {
        document,
        resources: &mut *resources,
        usage: &mut *usage,
    }
    .model()?;
    *step = OnnxConversionStep::PrimaryArtifact;
    usage.objects(1)?;
    usage.text(document.primary_locator().len())?;
    artifacts.push(SourceArtifactFact {
        ordinal: 0,
        role: 0,
        relative_locator: document.primary_locator().to_owned(),
        archive_member: None,
        format: format.clone(),
        byte_length: document.file_len(),
        declared_hash: Some(artifact_hash.clone()),
        derivation: None,
    });
    *step = OnnxConversionStep::ExternalArtifacts;
    for (&location, &bytes) in resources.iter() {
        usage.objects(1)?;
        usage.text(location.len())?;
        let ordinal = u32::try_from(artifacts.len())
            .map_err(|_| ModelRuntimeRefusal::SourceGeometryInvalid("ONNX external ordinal"))?;
        artifacts.push(SourceArtifactFact {
            ordinal,
            role: 7,
            relative_locator: location.to_owned(),
            archive_member: None,
            format: WeightArtifactFormat::Vendor {
                vendor: SemanticName::new("onnx").map_err(ModelRuntimeRefusal::Numeric)?,
                format: SemanticName::new("external-raw").map_err(ModelRuntimeRefusal::Numeric)?,
                version: 1,
            },
            byte_length: bytes.len() as u64,
            declared_hash: Some(ContentHash::new(
                tenta_core_types::SchemaId::new("onnx-external-artifact", 1)
                    .map_err(ModelRuntimeRefusal::Core)?,
                sha2::Sha256::digest(bytes).into(),
            )),
            derivation: None,
        });
    }
    *step = OnnxConversionStep::Metadata;
    for &(key, value) in document.metadata() {
        usage.objects(1)?;
        usage.text(key.len())?;
        usage.text(value.len())?;
        metadata.declare(key, MetadataScalar::Text(value.to_owned()))?;
    }
    for (index, tensor) in document.graph().initializers().iter().enumerate() {
        *step = OnnxConversionStep::DenseInitializer(index);
        *current = OnnxTensorProgress {
            part: Some(OnnxTensorPart::Dense),
            ..OnnxTensorProgress::default()
        };
        usage.objects(1)?;
        let descriptor = onnx_tensor(
            document,
            tensor,
            SourceUse::Weight,
            artifacts,
            usage,
            current,
        )?;
        tensors.push(descriptor);
    }
    for (index, sparse) in document.graph().sparse_initializers().iter().enumerate() {
        use tenta_model_formats::onnx::SparseValidation;
        *step = OnnxConversionStep::SparseInitializer(index);
        *current = OnnxTensorProgress {
            part: Some(OnnxTensorPart::SparseValues),
            name: sparse.values().name(),
            ..OnnxTensorProgress::default()
        };
        let indices = sparse
            .indices()
            .ok_or(ModelRuntimeRefusal::SourceGeometryInvalid(
                "ONNX sparse missing indices pending",
            ))?;
        if sparse.validation() != SparseValidation::SourceProfileChecked {
            return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "ONNX sparse validation pending",
            ));
        }
        usage.objects(3)?;
        usage.text(sparse.values().name().unwrap_or("").len())?;
        usage.shape(sparse.shape().len())?;
        current.sparse_encoding = Some(SourceEncoding::onnx(
            sparse.values().dtype(),
            document.ir_version(),
            SourceUse::Weight,
        )?);
        let values = onnx_tensor(
            document,
            sparse.values(),
            SourceUse::Weight,
            artifacts,
            usage,
            current,
        )?;
        current.sparse_values = Some(values);
        let index_layout = if indices.shape().len() == 1 {
            SparseIndexLayout::Linear
        } else {
            SparseIndexLayout::Coordinates
        };
        current.part = Some(OnnxTensorPart::SparseIndices);
        let indices = onnx_tensor(
            document,
            indices,
            SourceUse::Constant,
            artifacts,
            usage,
            current,
        )?;
        current.sparse_indices = Some(indices);
        let descriptor = SourceTensorDescriptor::new(
            sparse.values().name().unwrap_or("").to_owned(),
            sparse.shape().to_vec(),
            TensorDimensionOrder::OutermostFirst,
            held(&mut current.sparse_encoding)?,
            SourcePayload::Sparse {
                values: Box::new(held(&mut current.sparse_values)?),
                indices: Box::new(held(&mut current.sparse_indices)?),
                index_layout,
            },
            Vec::new(),
        );
        tensors.push(descriptor);
    }
    *current = OnnxTensorProgress::default();
    *step = OnnxConversionStep::ArtifactLengths;
    usage.objects(artifacts.len() as u64)?;
    lengths.extend(artifacts.iter().map(|artifact| artifact.byte_length));
    for (index, tensor) in tensors.iter().enumerate() {
        *step = OnnxConversionStep::Validation(index);
        tensor.validate_source(lengths)?;
        *validated += 1;
    }
    *step = OnnxConversionStep::FactsDigest;
    source_artifact_facts_digest(artifacts)?;
    *completed = Some(OnnxWeightSource {
        artifact_hash: held(hash_slot)?,
        artifact_len: document.file_len(),
        format: held(format_slot)?,
        artifacts: std::mem::take(artifacts),
        metadata: std::mem::take(metadata),
        tensors: std::mem::take(tensors),
    });
    *step = OnnxConversionStep::Complete;
    Ok(())
}

fn onnx_primary_range(
    document: &tenta_model_formats::onnx::ModelDocument<'_>,
    bytes: &[u8],
) -> ModelRuntimeResult<SourceRange> {
    let (offset, length) = document
        .primary_range(bytes)
        .map_err(|_| ModelRuntimeRefusal::SourceGeometryInvalid("ONNX primary source range"))?;
    Ok(SourceRange {
        artifact: 0,
        offset,
        length,
    })
}

/// The original tensor helper. Its name, encoding, byte-string ranges and wire chunks are written
/// into the current initializer's retained progress before each next fallible step.
fn onnx_tensor<'source>(
    document: &tenta_model_formats::onnx::ModelDocument<'source>,
    tensor: &tenta_model_formats::onnx::TensorDocument<'source>,
    use_class: SourceUse,
    artifacts: &[SourceArtifactFact],
    usage: &mut OnnxConversionUsage,
    current: &mut OnnxTensorProgress<'source>,
) -> ModelRuntimeResult<SourceTensorDescriptor> {
    use tenta_model_formats::onnx::{Payload, WireValue};
    let OnnxTensorProgress {
        name,
        encoding: encoding_slot,
        items,
        chunks,
        ..
    } = current;
    *name = tensor.name();
    *encoding_slot = None;
    items.clear();
    chunks.clear();
    if matches!(tensor.payload(), Payload::ExternalUnresolved { .. }) {
        return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
            "ONNX unresolved external payload",
        ));
    }
    usage.text(tensor.name().unwrap_or("").len())?;
    usage.shape(tensor.shape().len())?;
    usage.work(tensor.fields().len() as u64)?;
    let dtype = tensor.dtype();
    usage.text(4 + dtype.name().len())?;
    let encoding: &SourceEncoding = encoding_slot.insert(SourceEncoding::onnx(
        dtype,
        document.ir_version(),
        use_class,
    )?);
    let payload = if tensor.shape().contains(&0) {
        SourcePayload::Empty
    } else {
        match tensor.payload() {
            Payload::Raw(bytes) => onnx_raw_payload(
                encoding,
                dtype,
                tensor.shape(),
                onnx_primary_range(document, bytes)?,
                usage,
            )?,
            Payload::External {
                location,
                offset,
                length,
                ..
            } => {
                let artifact = artifacts
                    .iter()
                    .find(|artifact| artifact.relative_locator == location && artifact.role == 7)
                    .ok_or(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "ONNX external source range",
                    ))?;
                onnx_raw_payload(
                    encoding,
                    dtype,
                    tensor.shape(),
                    SourceRange {
                        artifact: artifact.ordinal,
                        offset,
                        length,
                    },
                    usage,
                )?
            }
            Payload::ExternalUnresolved { .. } => {
                return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "ONNX unresolved external payload",
                ));
            }
            Payload::Typed {
                field_number,
                slots,
            } if dtype.bits().is_none() => {
                if slots > 65_536 {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "ONNX adapter byte string count",
                    ));
                }
                usage.objects(slots)?;
                for field in tensor
                    .fields()
                    .iter()
                    .filter(|field| field.number() == field_number)
                {
                    let WireValue::Bytes(bytes) = field.value() else {
                        return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                            "ONNX string wire value",
                        ));
                    };
                    items.push(onnx_primary_range(document, bytes)?);
                }
                SourcePayload::ByteStrings {
                    items: std::mem::take(items),
                }
            }
            Payload::Typed {
                field_number,
                slots,
            } => {
                usage.work((tensor.fields().len() as u64).checked_mul(2).ok_or(
                    ModelRuntimeRefusal::ArithmeticOverflow {
                        site: ModelArithmeticSite::TensorElementCount,
                    },
                )?)?;
                let chunk_count = tensor
                    .fields()
                    .iter()
                    .filter(|field| field.number() == field_number)
                    .count();
                if chunk_count > 65_536 {
                    return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "ONNX adapter wire chunk count",
                    ));
                }
                usage.objects(chunk_count as u64)?;
                let scalar_encoding = match field_number {
                    4 => WireScalarEncoding::Fixed32,
                    5 => WireScalarEncoding::Int32,
                    7 => WireScalarEncoding::Int64,
                    10 => WireScalarEncoding::Fixed64,
                    11 => WireScalarEncoding::Uint64,
                    _ => {
                        return Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                            "ONNX typed field",
                        ));
                    }
                };
                for (order, field) in tensor
                    .fields()
                    .iter()
                    .enumerate()
                    .filter(|(_, field)| field.number() == field_number)
                {
                    chunks.push(WireValueChunk {
                        encoded_field: onnx_primary_range(document, field.raw())?,
                        value_bytes: onnx_primary_range(document, field.value_raw())?,
                        field_number,
                        wire_type: field.wire_type(),
                        wire_order: order as u64,
                        scalar_encoding,
                        slot_count: field.value_slots().ok_or(
                            ModelRuntimeRefusal::SourceGeometryInvalid("ONNX validated wire slots"),
                        )?,
                    });
                }
                SourcePayload::WireList {
                    chunks: std::mem::take(chunks),
                    slots,
                    components_per_element: dtype.components_per_element(),
                    elements_per_slot: dtype.elements_per_slot(),
                }
            }
        }
    };
    Ok(SourceTensorDescriptor::new(
        tensor.name().unwrap_or("").to_owned(),
        tensor.shape().to_vec(),
        TensorDimensionOrder::OutermostFirst,
        held(encoding_slot)?,
        payload,
        Vec::new(),
    ))
}

fn onnx_raw_payload(
    encoding: &SourceEncoding,
    dtype: tenta_model_formats::onnx::Dtype,
    shape: &[u64],
    range: SourceRange,
    usage: &mut OnnxConversionUsage,
) -> ModelRuntimeResult<SourcePayload> {
    if let SourceStorageGeometry::Bits(bits) = encoding.geometry()
        && bits % 8 != 0
    {
        usage.shape(shape.len())?;
        let total = shape.iter().try_fold(u64::from(bits), |count, extent| {
            count
                .checked_mul(*extent)
                .ok_or(ModelRuntimeRefusal::ArithmeticOverflow {
                    site: ModelArithmeticSite::TensorByteLength,
                })
        })?;
        return Ok(SourcePayload::BitPacked {
            range,
            element_bits: bits,
            bit_strides: source_strides(shape, u64::from(bits), SourceTraversal::C)?,
            bit_order: BitOrder::LowFirst,
            boundary: PackedBoundary::FinalBytePadding,
            final_byte_valid_bits: if total == 0 {
                0
            } else if total % 8 == 0 {
                8
            } else {
                (total % 8) as u32
            },
            padding: if dtype.raw_requires_zero_padding() {
                PaddingPolicy::RequireZero
            } else {
                PaddingPolicy::Preserve
            },
        });
    }
    SourcePayload::contiguous(encoding, shape, TensorDimensionOrder::OutermostFirst, range)
}

impl OnnxWeightSource {
    /// Converts the construction's retained original document in place: the conversion progress,
    /// the completed source and the first typed refusal or raw panic all stay in `original`, and
    /// only a `Copy` marker is returned — `ModelLoadInterrupted::Source` for every stop, whose cause
    /// [`OnnxSourceConstruction::cause`] borrows. A second call is fenced and has no effect.
    pub fn of(
        original: &mut OnnxSourceConstruction<'_>,
    ) -> Result<(), crate::error::ModelLoadInterrupted> {
        original.convert()
    }
}
impl WeightArtifactSource for OnnxWeightSource {
    fn format(&self) -> &WeightArtifactFormat {
        &self.format
    }
    fn artifact_hash(&self) -> &ContentHash {
        &self.artifact_hash
    }
    fn artifact_len(&self) -> u64 {
        self.artifact_len
    }
    fn source_artifacts(&self) -> &[SourceArtifactFact] {
        &self.artifacts
    }
    fn metadata(&self) -> &ArtifactMetadata {
        &self.metadata
    }
    fn tensors(&self) -> &[SourceTensorDescriptor] {
        &self.tensors
    }
}

#[cfg(test)]
mod original_onnx_source_tests {
    use super::*;
    use tenta_model_formats::onnx::{
        DTYPES, ModelBudget, OnnxBudget, OnnxGraphLimits, OnnxLimits, ProtoLimits, read_model,
    };

    fn varint(bytes: &mut Vec<u8>, mut value: u64) {
        while value >= 128 {
            bytes.push((value as u8 & 127) | 128);
            value >>= 7;
        }
        bytes.push(value as u8);
    }
    pub(super) fn scalar(bytes: &mut Vec<u8>, field: u64, value: u64) {
        varint(bytes, field * 8);
        varint(bytes, value);
    }
    pub(super) fn blob(bytes: &mut Vec<u8>, field: u64, value: &[u8]) {
        varint(bytes, field * 8 + 2);
        varint(bytes, value.len() as u64);
        bytes.extend_from_slice(value);
    }
    pub(super) fn entry(bytes: &mut Vec<u8>, field: u64, key: &str, value: &str) {
        let mut message = Vec::new();
        blob(&mut message, 1, key.as_bytes());
        blob(&mut message, 2, value.as_bytes());
        blob(bytes, field, &message);
    }
    pub(super) fn tensor(dtype: u32, shape: &[u64], name: Option<&str>) -> Vec<u8> {
        let mut bytes = Vec::new();
        for &extent in shape {
            scalar(&mut bytes, 1, extent);
        }
        scalar(&mut bytes, 2, u64::from(dtype));
        if let Some(name) = name {
            blob(&mut bytes, 8, name.as_bytes());
        }
        bytes
    }
    pub(super) fn model(graph: &[u8], ir: u64) -> Vec<u8> {
        let mut bytes = Vec::new();
        scalar(&mut bytes, 1, ir);
        blob(&mut bytes, 7, graph);
        if ir >= 3 {
            let mut opset = Vec::new();
            blob(&mut opset, 1, b"");
            scalar(&mut opset, 2, 25);
            blob(&mut bytes, 8, &opset);
        }
        bytes
    }
    pub(super) fn converted(
        document: tenta_model_formats::onnx::ModelDocument<'_>,
    ) -> OnnxSourceConstruction<'_> {
        let mut construction = OnnxSourceConstruction::holding(document);
        let _ = OnnxWeightSource::of(&mut construction);
        construction
    }
    pub(super) fn result_of<'c>(
        construction: &'c OnnxSourceConstruction<'_>,
    ) -> Result<&'c OnnxWeightSource, ModelRuntimeRefusal> {
        match (construction.completed(), construction.cause()) {
            (Some(source), None) => Ok(source),
            (_, Some(load::ModelLoadSourceCauseView::Refusal(refusal))) => Err(refusal.clone()),
            (_, other) => panic!("no completed source and no typed refusal: {other:?}"),
        }
    }
    pub(super) fn refusal_of(
        document: tenta_model_formats::onnx::ModelDocument<'_>,
    ) -> ModelRuntimeRefusal {
        result_of(&converted(document)).unwrap_err()
    }
    pub(super) fn budget() -> ModelBudget {
        ModelBudget::new(
            OnnxBudget::new(OnnxLimits::default(), ProtoLimits::default()).unwrap(),
            OnnxGraphLimits::default(),
        )
    }
    fn external(name: &str, location: &str) -> Vec<u8> {
        let mut bytes = tensor(2, &[2], Some(name));
        scalar(&mut bytes, 14, 1);
        entry(&mut bytes, 13, "location", location);
        entry(&mut bytes, 13, "offset", "1");
        entry(&mut bytes, 13, "length", "2");
        entry(&mut bytes, 13, "checksum", "unverified-declaration");
        bytes
    }

    #[test]
    fn all_original_dtype_codes_have_actual_ir_storage_and_raw_or_string_ranges() {
        for dtype in DTYPES {
            let ir = if matches!(dtype.id(), 27 | 28) {
                14
            } else {
                13
            };
            let mut weight = tensor(dtype.id(), &[5], Some("w"));
            if dtype.bits().is_none() {
                for item in [b"".as_slice(), b"a", b"b", b"c", b"d"] {
                    blob(&mut weight, 6, item);
                }
            } else {
                let length = (5 * dtype.bits().unwrap()).div_ceil(8) as usize;
                let data = if dtype.id() == 9 {
                    vec![0, 1, 1, 0, 1]
                } else {
                    let mut data = vec![255; length];
                    if matches!(dtype.id(), 27 | 28) {
                        *data.last_mut().unwrap() &= 0x3f;
                    }
                    data
                };
                blob(&mut weight, 9, &data);
            }
            let mut graph = Vec::new();
            blob(&mut graph, 5, &weight);
            let bytes = model(&graph, ir);
            let document = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
            let source_owner = converted(document);
            let source = source_owner.completed().unwrap();
            let tensor = &source.tensors()[0];
            assert_eq!(tensor.source_encoding().spelling(), dtype.name());
            assert_eq!(tensor.source_encoding().source_schema_profile(), ir as u32);
            assert!(matches!(
                tensor.source_encoding().value_identity(),
                SourceValueIdentity::SourceOnly
            ));
            match dtype.bits() {
                None => {
                    assert_eq!(tensor.source_encoding().endian(), SourceEndian::Independent);
                    let SourcePayload::ByteStrings { items } = tensor.payload() else {
                        panic!("string source");
                    };
                    assert_eq!(items.len(), 5);
                    assert_eq!(items[0].length, 0);
                }
                Some(bits) if bits < 8 => {
                    let SourcePayload::BitPacked {
                        range,
                        final_byte_valid_bits,
                        padding,
                        ..
                    } = tensor.payload()
                    else {
                        panic!("packed source");
                    };
                    assert_eq!(range.length, (5 * bits).div_ceil(8));
                    assert_eq!(*final_byte_valid_bits, (5 * bits % 8) as u32);
                    assert_eq!(
                        *padding,
                        if matches!(dtype.id(), 27 | 28) {
                            PaddingPolicy::RequireZero
                        } else {
                            PaddingPolicy::Preserve
                        }
                    );
                    assert_eq!(
                        bytes[(range.end().unwrap() - 1) as usize],
                        if matches!(dtype.id(), 27 | 28) {
                            63
                        } else {
                            255
                        }
                    );
                }
                Some(_) => assert!(matches!(
                    tensor.payload(),
                    SourcePayload::Dense {
                        traversal: SourceTraversal::C,
                        ..
                    }
                )),
            }
        }
    }

    #[test]
    fn unpacked_noncanonical_varint_source_preserves_lexeme_and_true_primary_ranges() {
        let mut weight = tensor(6, &[], Some("w"));
        weight.extend([40, 0x81, 0]);
        let mut graph = Vec::new();
        blob(&mut graph, 5, &weight);
        let bytes = model(&graph, 13);
        let document = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
        assert_eq!(
            bytes,
            [
                8, 13, 58, 10, 42, 8, 16, 6, 66, 1, 119, 40, 129, 0, 66, 4, 10, 0, 16, 25
            ]
        );
        assert_eq!(
            document.sha256(),
            [
                123, 210, 231, 145, 222, 36, 49, 239, 79, 78, 2, 154, 167, 95, 98, 26, 209, 54, 29,
                168, 97, 250, 9, 31, 42, 93, 150, 112, 244, 61, 137, 250
            ]
        );
        let source_owner = converted(document);
        let source = source_owner.completed().unwrap();
        assert_eq!(
            source.tensors()[0].source_facts_digest().unwrap().digest(),
            &[
                205, 52, 47, 226, 246, 8, 33, 167, 104, 179, 219, 84, 210, 182, 21, 191, 190, 39,
                146, 1, 86, 86, 144, 19, 168, 54, 122, 186, 86, 132, 5, 117
            ]
        );
        let SourcePayload::WireList { chunks, slots, .. } = source.tensors()[0].payload() else {
            panic!("wire source");
        };
        assert_eq!(*slots, 1);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].wire_type, 0);
        let range = chunks[0].value_bytes;
        assert_eq!(
            &bytes[range.offset as usize..range.end().unwrap() as usize],
            &[0x81, 0]
        );
        assert_eq!(chunks[0].encoded_field.length, 3);
        assert!(source_owner.document().primary_range(&[0x81, 0]).is_err());
    }

    #[test]
    fn external_resources_keep_role_and_locator_with_exact_full_byte_identity() {
        let data = [99, 1, 2, 88];
        let foreign = [55, 1, 2, 44];
        let mut graph = Vec::new();
        blob(&mut graph, 5, &external("w", "data.bin"));
        let bytes = model(&graph, 13);
        let document = read_model(
            &bytes,
            "model.onnx",
            &[("data.bin", &data), ("unused.bin", &foreign)],
            &mut budget(),
        )
        .unwrap();
        assert_eq!(document.artifacts().len(), 2);
        let source_owner = converted(document);
        let source = source_owner.completed().unwrap();
        let artifacts = source.source_artifacts();
        assert_eq!(artifacts.len(), 2);
        assert_eq!(
            (
                artifacts[0].ordinal,
                artifacts[0].role,
                artifacts[0].relative_locator.as_str()
            ),
            (0, 0, "model.onnx")
        );
        assert_eq!(
            (
                artifacts[1].ordinal,
                artifacts[1].role,
                artifacts[1].relative_locator.as_str()
            ),
            (1, 7, "data.bin")
        );
        let expected = ContentHash::new(
            tenta_core_types::SchemaId::new("onnx-external-artifact", 1).unwrap(),
            [
                117, 103, 137, 244, 178, 252, 184, 92, 216, 77, 225, 164, 160, 58, 185, 14, 214,
                51, 118, 149, 159, 98, 152, 141, 32, 201, 56, 193, 246, 114, 118, 53,
            ],
        );
        assert_eq!(artifacts[1].declared_hash.as_ref(), Some(&expected));
        assert!(!artifacts[1].format.has_reader());
        let SourcePayload::Dense { range, .. } = source.tensors()[0].payload() else {
            panic!("external dense source");
        };
        assert_eq!(
            *range,
            SourceRange {
                artifact: 1,
                offset: 1,
                length: 2
            }
        );
        for associations in [
            [("data.bin", data.as_slice()), ("data.bin", data.as_slice())],
            [
                ("data.bin", data.as_slice()),
                ("data.bin", foreign.as_slice()),
            ],
        ] {
            assert_eq!(
                read_model(&bytes, "model.onnx", &associations, &mut budget()).unwrap_err(),
                tenta_model_formats::onnx::OnnxError::InvalidArtifact
            );
        }
        assert_eq!(
            read_model(&bytes, "data.bin", &[("data.bin", &data)], &mut budget()).unwrap_err(),
            tenta_model_formats::onnx::OnnxError::InvalidArtifact
        );
    }

    #[test]
    fn legal_unresolved_external_and_zero_nnz_missing_indices_refuse_at_adapter_boundary() {
        let mut graph = Vec::new();
        blob(&mut graph, 5, &external("w", "model.onnx"));
        let bytes = model(&graph, 13);
        let document = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
        assert!(matches!(
            document.graph().initializers()[0].payload(),
            tenta_model_formats::onnx::Payload::ExternalUnresolved {
                offset: Some(1),
                length: Some(2),
                ..
            }
        ));
        assert_eq!(
            refusal_of(document),
            ModelRuntimeRefusal::SourceGeometryInvalid("ONNX unresolved external payload")
        );
        let values = tensor(1, &[0], Some("w"));
        let mut sparse = Vec::new();
        blob(&mut sparse, 1, &values);
        scalar(&mut sparse, 3, 8);
        let mut graph = Vec::new();
        blob(&mut graph, 15, &sparse);
        let bytes = model(&graph, 13);
        let document = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
        assert!(
            document.graph().sparse_initializers()[0]
                .indices()
                .is_none()
        );
        assert_eq!(
            refusal_of(document),
            ModelRuntimeRefusal::SourceGeometryInvalid("ONNX sparse missing indices pending")
        );
    }

    #[test]
    fn actual_string_sparse_ir13_uses_independent_values_and_unnamed_little_indices() {
        let mut values = tensor(8, &[2], Some("w"));
        blob(&mut values, 6, b"");
        blob(&mut values, 6, b"x");
        let mut indices = tensor(7, &[2], None);
        let mut data = Vec::new();
        data.extend_from_slice(&0i64.to_le_bytes());
        data.extend_from_slice(&3i64.to_le_bytes());
        blob(&mut indices, 9, &data);
        let mut sparse = Vec::new();
        blob(&mut sparse, 1, &values);
        blob(&mut sparse, 2, &indices);
        scalar(&mut sparse, 3, 2);
        scalar(&mut sparse, 3, 3);
        let mut graph = Vec::new();
        blob(&mut graph, 15, &sparse);
        let bytes = model(&graph, 13);
        let document = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
        let source_owner = converted(document);
        let source = source_owner.completed().unwrap();
        let original = &source.tensors()[0];
        let SourcePayload::Sparse {
            values, indices, ..
        } = original.payload()
        else {
            panic!("sparse source");
        };
        assert_eq!(
            original.source_encoding().endian(),
            SourceEndian::Independent
        );
        assert_eq!(values.source_encoding().endian(), SourceEndian::Independent);
        assert_eq!(indices.source_encoding().endian(), SourceEndian::Little);
        assert_eq!(indices.name(), "");
        assert_eq!(indices.source_encoding().source_schema_profile(), 13);
        let ir14_bytes = model(&graph, 14);
        let ir14_document = read_model(&ir14_bytes, "model.onnx", &[], &mut budget()).unwrap();
        let ir14_source_owner = converted(ir14_document);
        let ir14_source = ir14_source_owner.completed().unwrap();
        assert_eq!(
            ir14_source.tensors()[0]
                .source_encoding()
                .source_schema_profile(),
            14
        );
        ir14_source.tensors()[0]
            .validate_source(&[ir14_bytes.len() as u64])
            .unwrap();
        for (parent_profile, child_profile, parent_endian, index_endian) in [
            (13, 1, SourceEndian::Independent, SourceEndian::Little),
            (15, 15, SourceEndian::Independent, SourceEndian::Little),
            (13, 13, SourceEndian::Little, SourceEndian::Little),
            (13, 13, SourceEndian::Independent, SourceEndian::Independent),
        ] {
            let mut changed = original.clone();
            changed.encoding.source_schema_profile = parent_profile;
            changed.encoding.endian = parent_endian;
            if let SourcePayload::Sparse {
                values, indices, ..
            } = &mut changed.payload
            {
                values.encoding.source_schema_profile = parent_profile;
                values.encoding.endian = parent_endian;
                indices.encoding.source_schema_profile = child_profile;
                indices.encoding.endian = index_endian;
            }
            assert!(changed.validate_source(&[bytes.len() as u64]).is_err());
        }
    }
}

#[cfg(test)]
mod original_onnx_aggregate_tests {
    use super::original_onnx_source_tests::{blob, budget, converted, model, result_of, tensor};
    use super::*;
    use tenta_model_formats::onnx::{DTYPES, read_model};

    #[test]
    fn nested_function_graph_resource_is_retained_once_without_becoming_a_weight() {
        let data = [99, 1, 2, 88];
        let mut weight = tensor(2, &[2], Some("nested"));
        super::original_onnx_source_tests::scalar(&mut weight, 14, 1);
        super::original_onnx_source_tests::entry(&mut weight, 13, "location", "a.bin");
        super::original_onnx_source_tests::entry(&mut weight, 13, "offset", "1");
        super::original_onnx_source_tests::entry(&mut weight, 13, "length", "2");
        let mut graph = Vec::new();
        blob(&mut graph, 5, &weight);
        let mut attribute = Vec::new();
        blob(&mut attribute, 1, b"body");
        super::original_onnx_source_tests::scalar(&mut attribute, 20, 5);
        blob(&mut attribute, 6, &graph);
        let mut function = Vec::new();
        blob(&mut function, 1, b"F");
        blob(&mut function, 10, b"local");
        blob(&mut function, 11, &attribute);
        blob(&mut function, 11, &{
            let mut repeated = attribute.clone();
            blob(&mut repeated, 1, b"other-body");
            repeated
        });
        let mut bytes = model(&[], 13);
        blob(&mut bytes, 25, &function);
        let document =
            read_model(&bytes, "model.onnx", &[("a.bin", &data)], &mut budget()).unwrap();
        assert_eq!(
            document.functions()[0].defaults()[0].graphs()[0].scope_validation(),
            tenta_model_formats::onnx::ScopeValidation::Pending
        );
        let source_owner = converted(document);
        let source = source_owner.completed().unwrap();
        assert!(source.tensors().is_empty());
        let artifacts = source.source_artifacts();
        assert_eq!(artifacts.len(), 2);
        assert_eq!(
            (artifacts[1].role, artifacts[1].relative_locator.as_str()),
            (7, "a.bin")
        );
    }

    #[test]
    fn every_typed_dtype_uses_exact_slots_and_scalar_or_zero_geometry() {
        for dtype in DTYPES {
            let ir = if matches!(dtype.id(), 27 | 28) {
                14
            } else {
                13
            };
            let mut weight = tensor(dtype.id(), &[5], Some("w"));
            let slots = (5 * u64::from(dtype.components_per_element()))
                .div_ceil(u64::from(dtype.elements_per_slot()));
            if dtype.bits().is_none() {
                for _ in 0..5 {
                    blob(&mut weight, 6, b"");
                }
            } else {
                let width = match dtype.typed_field() {
                    4 => 4,
                    10 => 8,
                    _ => 1,
                };
                blob(
                    &mut weight,
                    u64::from(dtype.typed_field()),
                    &vec![0; (slots * width) as usize],
                );
            }
            let mut graph = Vec::new();
            blob(&mut graph, 5, &weight);
            let bytes = model(&graph, ir);
            let document = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
            let source_owner = converted(document);
            let source = source_owner.completed().unwrap();
            if dtype.bits().is_some() {
                let SourcePayload::WireList {
                    slots: actual,
                    components_per_element,
                    elements_per_slot,
                    ..
                } = source.tensors()[0].payload()
                else {
                    panic!("typed source");
                };
                assert_eq!(*actual, slots);
                assert_eq!(*components_per_element, dtype.components_per_element());
                assert_eq!(*elements_per_slot, dtype.elements_per_slot());
            }
            for shape in [&[][..], &[3, 0, 999][..]] {
                let mut weight = tensor(dtype.id(), shape, Some("w"));
                if !shape.contains(&0) {
                    if let Some(bits) = dtype.bits() {
                        blob(&mut weight, 9, &vec![0; bits.div_ceil(8) as usize]);
                    } else {
                        blob(&mut weight, 6, b"");
                    }
                }
                let mut graph = Vec::new();
                blob(&mut graph, 5, &weight);
                let bytes = model(&graph, ir);
                let document = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
                let source_owner = converted(document);
                let source = source_owner.completed().unwrap();
                assert_eq!(
                    source.tensors()[0].elements().unwrap(),
                    if shape.is_empty() { 1 } else { 0 }
                );
                assert_eq!(
                    matches!(source.tensors()[0].payload(), SourcePayload::Empty),
                    shape.contains(&0)
                );
            }
        }
    }

    fn wire_graph(weights: usize, slots: usize) -> Vec<u8> {
        let mut graph = Vec::new();
        for ordinal in 0..weights {
            let name = format!("w{ordinal}");
            let mut weight = tensor(6, &[slots as u64], Some(&name));
            for _ in 0..slots {
                weight.extend([40, 0]);
            }
            blob(&mut graph, 5, &weight);
        }
        graph
    }

    #[test]
    fn shared_conversion_object_budget_spans_actual_multiple_wire_tensors() {
        for (weights, slots, accepted) in [(16, 50_000, true), (20, 60_000, false)] {
            let bytes = model(&wire_graph(weights, slots), 13);
            let mut limits = budget();
            limits.tensors.wire.limits.fields = 2_000_000;
            limits.tensors.wire.limits.values = 2_000_000;
            let document = read_model(&bytes, "model.onnx", &[], &mut limits).unwrap();
            let source_owner = converted(document);
            let source = result_of(&source_owner);
            if accepted {
                assert_eq!(source.unwrap().tensors().len(), weights);
            } else {
                assert_eq!(
                    source.unwrap_err(),
                    ModelRuntimeRefusal::SourceGeometryInvalid("ONNX adapter objects")
                );
            }
        }
    }

    #[test]
    fn wire_chunk_limit_is_checked_before_descriptor_backing_growth() {
        for (slots, accepted) in [(65_536, true), (65_537, false)] {
            let bytes = model(&wire_graph(1, slots), 13);
            let document = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
            let source_owner = converted(document);
            let source = result_of(&source_owner);
            if accepted {
                assert!(source.is_ok());
            } else {
                assert_eq!(
                    source.unwrap_err(),
                    ModelRuntimeRefusal::SourceGeometryInvalid("ONNX adapter wire chunk count")
                );
            }
        }
    }
}

#[cfg(test)]
mod registered_scalar_source_tests {
    use super::*;
    use tenta_model_formats::npy::{NpyEndian, NpyLimits, read_npy};
    use tenta_quant::{
        ComplexType, ElementType, FloatType, IntegerType, NumericRegistry, RegisteredSemanticRef,
        ScalarBits, ScalarDecodeBudget, ScalarDecodeLimits, standard_alias,
    };

    #[test]
    fn gguf2_little_documents_bind_and_extract_all_eight_scalar_storage_types() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let mut budget = ScalarDecodeBudget::new(ScalarDecodeLimits {
            elements: 8,
            input_bytes: 31,
        });
        for (wire_type, spelling, alias, payload, expected, sha) in [
            (
                0_u32,
                "f32",
                "fp32",
                &[0x00, 0x00, 0x00, 0x80].as_slice(),
                ScalarBits::Float {
                    bits: 32,
                    raw: 0x80000000,
                },
                [
                    161, 36, 248, 159, 17, 145, 199, 202, 73, 134, 92, 72, 170, 109, 83, 15, 45,
                    251, 24, 162, 19, 235, 189, 59, 28, 142, 22, 186, 69, 8, 253, 88,
                ],
            ),
            (
                1_u32,
                "f16",
                "fp16",
                &[0x00, 0x7c].as_slice(),
                ScalarBits::Float {
                    bits: 16,
                    raw: 0x7c00,
                },
                [
                    243, 36, 161, 7, 72, 113, 6, 216, 247, 61, 241, 231, 174, 98, 58, 27, 251, 55,
                    42, 166, 235, 78, 93, 55, 241, 105, 68, 154, 51, 65, 134, 146,
                ],
            ),
            (
                30_u32,
                "bf16",
                "bf16",
                &[0xc1, 0x7f].as_slice(),
                ScalarBits::Float {
                    bits: 16,
                    raw: 0x7fc1,
                },
                [
                    167, 213, 215, 78, 131, 13, 32, 2, 178, 209, 242, 7, 166, 89, 204, 190, 30,
                    205, 253, 231, 32, 94, 39, 58, 17, 12, 25, 17, 0, 148, 187, 176,
                ],
            ),
            (
                28_u32,
                "f64",
                "fp64",
                &[0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0xf0, 0xff].as_slice(),
                ScalarBits::Float {
                    bits: 64,
                    raw: 0xfff0000000000001,
                },
                [
                    133, 246, 150, 136, 140, 170, 155, 50, 90, 199, 207, 143, 47, 84, 159, 19, 217,
                    246, 19, 19, 160, 162, 71, 54, 73, 147, 83, 108, 38, 50, 50, 145,
                ],
            ),
            (
                24_u32,
                "i8",
                "int8",
                &[0x80].as_slice(),
                ScalarBits::SignedInteger { bits: 8, raw: 0x80 },
                [
                    33, 251, 141, 182, 14, 33, 125, 20, 87, 104, 144, 225, 168, 52, 165, 0, 121,
                    39, 171, 53, 194, 50, 2, 252, 143, 194, 116, 134, 242, 110, 83, 215,
                ],
            ),
            (
                25_u32,
                "i16",
                "int16",
                &[0xdc, 0xfe].as_slice(),
                ScalarBits::SignedInteger {
                    bits: 16,
                    raw: 0xfedc,
                },
                [
                    96, 241, 250, 97, 200, 75, 117, 61, 189, 248, 213, 32, 160, 220, 114, 164, 93,
                    253, 129, 110, 53, 39, 27, 29, 50, 63, 223, 19, 195, 105, 84, 208,
                ],
            ),
            (
                26_u32,
                "i32",
                "int32",
                &[0xef, 0xbe, 0xad, 0xde].as_slice(),
                ScalarBits::SignedInteger {
                    bits: 32,
                    raw: 0xdeadbeef,
                },
                [
                    88, 228, 222, 244, 32, 220, 160, 188, 246, 178, 176, 146, 248, 61, 150, 142, 0,
                    88, 240, 71, 227, 154, 11, 128, 101, 133, 139, 45, 186, 70, 51, 250,
                ],
            ),
            (
                27_u32,
                "i64",
                "int64",
                &[0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80].as_slice(),
                ScalarBits::SignedInteger {
                    bits: 64,
                    raw: 0x8000000000000001,
                },
                [
                    77, 117, 101, 59, 173, 190, 231, 216, 4, 68, 68, 27, 57, 84, 71, 36, 66, 111,
                    43, 202, 24, 249, 0, 241, 218, 104, 208, 239, 183, 136, 158, 108,
                ],
            ),
        ] {
            let mut bytes = b"GGUF".to_vec();
            bytes.extend_from_slice(&2_u32.to_le_bytes());
            bytes.extend_from_slice(&1_u64.to_le_bytes());
            bytes.extend_from_slice(&0_u64.to_le_bytes());
            bytes.extend_from_slice(&1_u64.to_le_bytes());
            bytes.push(b'w');
            bytes.extend_from_slice(&1_u32.to_le_bytes());
            bytes.extend_from_slice(&1_u64.to_le_bytes());
            bytes.extend_from_slice(&wire_type.to_le_bytes());
            bytes.extend_from_slice(&0_u64.to_le_bytes());
            assert_eq!(bytes.len(), 57);
            bytes.resize(64, 0);
            bytes.extend_from_slice(payload);
            let mut construction = tenta_model_formats::GgufReadConstruction::holding(
                tenta_model_formats::GgufReadInput::Reader {
                    reader: std::io::Cursor::new(bytes.as_slice()),
                    file_len: bytes.len() as u64,
                },
                tenta_model_formats::GgufLimits::default(),
            );
            GgufDocument::read(&mut construction, None).expect("actual GGUF2 Little read");
            let ready = match construction.into_ready() {
                tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
                other => panic!("whole source refused: {:?}", other.refusal()),
            };
            let document = ready.document();
            assert_eq!(
                <[u8; 32]>::from(<sha2::Sha256 as sha2::Digest>::digest(&bytes[..])),
                sha
            );
            assert_eq!(document.version(), 2);
            assert_eq!(
                document.byte_order(),
                tenta_model_formats::GgufByteOrder::Little
            );
            assert_eq!(document.data_offset(), 64);
            assert_eq!(document.file_len(), bytes.len() as u64);
            assert_eq!(document.tensors().len(), 1);
            assert_eq!(document.tensors()[0].quantization.ggml_type(), wire_type);
            assert_eq!(document.tensors()[0].dimensions, [1]);
            assert_eq!(document.tensors()[0].byte_len, payload.len() as u64);
            let source = GgufWeightSource::of(document).expect("actual source descriptor");
            let tensor = source.tensors().first().expect("actual scalar tensor");
            let mut encoding = tensor.source_encoding().clone();
            assert_eq!(encoding.container(), "gguf/2");
            assert_eq!(encoding.spelling(), spelling);
            assert_eq!(encoding.source_schema_profile(), 1);
            assert_eq!(encoding.endian(), SourceEndian::Little);
            assert_eq!(encoding.use_class(), SourceUse::Weight);
            assert_eq!(encoding.value_identity(), &SourceValueIdentity::SourceOnly);
            let id = standard_alias(&registry, alias).expect("original registered identity");
            let storage = RegisteredSemanticRef::of(registry.resolve(&id).expect("actual body"))
                .expect("complete reference");
            let element = match expected {
                ScalarBits::Float { .. } => ElementType::Float(FloatType::new(id)),
                ScalarBits::SignedInteger { .. } => ElementType::Integer(IntegerType::new(id)),
                _ => panic!("declared scalar kind"),
            };
            encoding
                .bind_scalar(&registry, element, Some(storage.clone()))
                .expect("actual GGUF2 scalar association");
            assert_eq!(encoding.use_class(), SourceUse::Weight);
            let SourcePayload::Dense {
                range,
                element_bytes,
                traversal,
            } = tensor.payload()
            else {
                panic!("actual scalar byte span");
            };
            assert_eq!(
                (range.offset, range.length, *element_bytes),
                (64, payload.len() as u64, payload.len() as u64)
            );
            assert_eq!(*traversal, SourceTraversal::Fortran);
            assert_eq!(
                &bytes[range.offset as usize..range.end().unwrap() as usize],
                *payload
            );
            let decoded = encoding
                .decode_scalar(&registry, &bytes, range.offset, &mut budget)
                .expect("lossless same-source scalar extraction");
            assert_eq!(decoded.bits(), expected);
            assert_eq!(decoded.storage(), Some(&storage));
        }
        assert_eq!((budget.elements(), budget.input_bytes()), (8, 31));
    }

    #[test]
    fn original_npy_documents_bind_and_decode_their_actual_payload() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let cases = [
            (
                include_bytes!("../tests/fixtures/npy-source/f32-be-fortran.npy").as_slice(),
                None,
                "fp32",
                0,
                ScalarBits::Float {
                    bits: 32,
                    raw: 0x3f800000,
                },
            ),
            (
                include_bytes!("../tests/fixtures/npy-source/complex-scalar.npy").as_slice(),
                None,
                "fp32",
                1,
                ScalarBits::Complex32 {
                    real: 0x3f800000,
                    imaginary: 0xc0000000,
                },
            ),
            (
                include_bytes!("../tests/fixtures/npy-source/native-u32.npy").as_slice(),
                Some(NpyEndian::Little),
                "uint32",
                2,
                ScalarBits::UnsignedInteger {
                    bits: 32,
                    raw: 0x12345678,
                },
            ),
        ];
        let mut budget = ScalarDecodeBudget::new(ScalarDecodeLimits {
            elements: 3,
            input_bytes: 16,
        });
        for (bytes, endian, alias, kind, expected) in cases {
            let document =
                read_npy(bytes, NpyLimits::default(), endian).expect("original literal document");
            let source =
                NpyWeightSource::of(&document, "weight".into()).expect("actual source geometry");
            let tensor = source.tensors().first().expect("actual tensor");
            assert_eq!(tensor.encoding.value, SourceValueIdentity::SourceOnly);
            let id = standard_alias(&registry, alias).expect("registered identity");
            let reference = RegisteredSemanticRef::of(registry.resolve(&id).expect("actual body"))
                .expect("body reference");
            if kind < 2 {
                let wrong_element = if kind == 0 {
                    ElementType::Complex(ComplexType::new(id.clone()))
                } else {
                    ElementType::Float(FloatType::new(id.clone()))
                };
                let mut wrong_encoding = tensor.encoding.clone();
                assert!(matches!(
                    wrong_encoding.bind_scalar(&registry, wrong_element, Some(reference.clone())),
                    Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "source numeric kind"
                    ))
                ));
                assert_eq!(wrong_encoding, tensor.encoding);
            }
            let element = match kind {
                0 => ElementType::Float(FloatType::new(id)),
                1 => ElementType::Complex(ComplexType::new(id)),
                _ => ElementType::Integer(IntegerType::new(id)),
            };
            let mut encoding = tensor.encoding.clone();
            encoding
                .bind_scalar(&registry, element, Some(reference))
                .expect("explicit source binding");
            assert_eq!(encoding.use_class, tensor.encoding.use_class);
            let value = encoding
                .decode_scalar(&registry, document.payload(), 0, &mut budget)
                .expect("literal storage extraction");
            assert_eq!(value.bits(), expected);
        }
        assert_eq!((budget.elements(), budget.input_bytes()), (3, 16));
    }
    #[test]
    fn actual_safetensors_dtype_producer_binds_all_fourteen_scalar_storage_types() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        for (dtype, alias, kind) in [
            (SafetensorsDtype::Bool, None, 0),
            (SafetensorsDtype::I8, Some("int8"), 1),
            (SafetensorsDtype::I16, Some("int16"), 1),
            (SafetensorsDtype::I32, Some("int32"), 1),
            (SafetensorsDtype::I64, Some("int64"), 1),
            (SafetensorsDtype::U8, Some("uint8"), 1),
            (SafetensorsDtype::U16, Some("uint16"), 1),
            (SafetensorsDtype::U32, Some("uint32"), 1),
            (SafetensorsDtype::U64, Some("uint64"), 1),
            (SafetensorsDtype::F16, Some("fp16"), 2),
            (SafetensorsDtype::Bf16, Some("bf16"), 2),
            (SafetensorsDtype::F32, Some("fp32"), 2),
            (SafetensorsDtype::F64, Some("fp64"), 2),
            (SafetensorsDtype::C64, Some("fp32"), 3),
        ] {
            let mut encoding = SourceEncoding::safetensors(dtype);
            let (element, reference) = match alias {
                None => (ElementType::Boolean, None),
                Some(name) => {
                    let id = standard_alias(&registry, name).expect("standard identity");
                    let reference =
                        RegisteredSemanticRef::of(registry.resolve(&id).expect("registered body"))
                            .expect("actual body hash");
                    let element = match kind {
                        1 => ElementType::Integer(IntegerType::new(id)),
                        2 => ElementType::Float(FloatType::new(id)),
                        _ => ElementType::Complex(ComplexType::new(id)),
                    };
                    (element, Some(reference))
                }
            };
            encoding
                .bind_scalar(&registry, element.clone(), reference.clone())
                .expect("original source association");
            assert_eq!(encoding.value, SourceValueIdentity::Scalar(element));
            assert_eq!(encoding.storage, reference);
            assert_eq!(
                encoding.geometry,
                SourceStorageGeometry::Bits(dtype.bit_width())
            );
            assert_eq!(encoding.use_class, SourceUse::Weight);
        }
    }

    #[test]
    fn unsupported_source_profiles_and_wrong_endian_keep_source_only_identity() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let id = standard_alias(&registry, "fp32").expect("standard float identity");
        let reference = RegisteredSemanticRef::of(registry.resolve(&id).expect("actual body"))
            .expect("body reference");
        for (container, spelling, profile, endian, bits) in [
            ("safetensors", "F32", 1, SourceEndian::Big, 32),
            ("safetensors", "F4", 1, SourceEndian::Little, 4),
            ("npy/3.0", "|V2", 1, SourceEndian::Independent, 16),
            ("npy/3.0", "<f4", 2, SourceEndian::Little, 32),
            ("gguf/2", "f32", 1, SourceEndian::Big, 32),
        ] {
            let mut encoding = SourceEncoding::source_only(
                container.into(),
                spelling.into(),
                profile,
                endian,
                SourceUse::Weight,
                SourceStorageGeometry::Bits(bits),
            );
            let original = encoding.clone();
            assert!(matches!(
                encoding.bind_scalar(
                    &registry,
                    ElementType::Float(FloatType::new(id.clone())),
                    Some(reference.clone())
                ),
                Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "unresolved source numeric mapping"
                ))
            ));
            assert_eq!(encoding, original);
            let mut budget = ScalarDecodeBudget::new(ScalarDecodeLimits {
                elements: 1,
                input_bytes: 8,
            });
            assert!(matches!(
                encoding.decode_scalar(&registry, &[0; 8], 0, &mut budget),
                Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "unresolved scalar value"
                ))
            ));
            assert_eq!((budget.elements(), budget.input_bytes()), (0, 0));
        }
    }
}

#[cfg(test)]
mod registered_block_source_tests {
    use super::*;
    #[test]
    fn actual_gguf_sources_bind_the_exact_registered_block_and_decode_literal_bits() {
        let registry =
            tenta_quant::NumericRegistry::with_standard_formats().expect("standard registry");
        let mut budget = tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks: 3,
            input_bytes: 74,
            output_elements: 96,
        });
        for (bytes, alias, expected) in [
            (
                include_bytes!("../tests/fixtures/registered-block/q4-0.gguf").as_slice(),
                "gguf-q4-0",
                [
                    0xc1800000_u32,
                    0xc1600000_u32,
                    0xc1400000_u32,
                    0xc1200000_u32,
                    0xc1000000_u32,
                    0xc0c00000_u32,
                    0xc0800000_u32,
                    0xc0000000_u32,
                    0x00000000_u32,
                    0x40000000_u32,
                    0x40800000_u32,
                    0x40c00000_u32,
                    0x41000000_u32,
                    0x41200000_u32,
                    0x41400000_u32,
                    0x41600000_u32,
                    0x41600000_u32,
                    0x41400000_u32,
                    0x41200000_u32,
                    0x41000000_u32,
                    0x40c00000_u32,
                    0x40800000_u32,
                    0x40000000_u32,
                    0x00000000_u32,
                    0xc0000000_u32,
                    0xc0800000_u32,
                    0xc0c00000_u32,
                    0xc1000000_u32,
                    0xc1200000_u32,
                    0xc1400000_u32,
                    0xc1600000_u32,
                    0xc1800000_u32,
                ],
            ),
            (
                include_bytes!("../tests/fixtures/registered-block/q5-0.gguf").as_slice(),
                "gguf-q5-0",
                [
                    0xc1000000_u32,
                    0xc0f00000_u32,
                    0xc0e00000_u32,
                    0xc0d00000_u32,
                    0xc0c00000_u32,
                    0xc0b00000_u32,
                    0xc0a00000_u32,
                    0xc0900000_u32,
                    0xc0800000_u32,
                    0xc0600000_u32,
                    0xc0400000_u32,
                    0xc0200000_u32,
                    0xc0000000_u32,
                    0xbfc00000_u32,
                    0xbf800000_u32,
                    0xbf000000_u32,
                    0x00000000_u32,
                    0x3f000000_u32,
                    0x3f800000_u32,
                    0x3fc00000_u32,
                    0x40000000_u32,
                    0x40200000_u32,
                    0x40400000_u32,
                    0x40600000_u32,
                    0x40800000_u32,
                    0x40900000_u32,
                    0x40a00000_u32,
                    0x40b00000_u32,
                    0x40c00000_u32,
                    0x40d00000_u32,
                    0x40e00000_u32,
                    0x40f00000_u32,
                ],
            ),
            (
                include_bytes!("../tests/fixtures/registered-block/q8-0.gguf").as_slice(),
                "gguf-q8-0",
                [
                    0xc3800000_u32,
                    0xc0000000_u32,
                    0x00000000_u32,
                    0x40000000_u32,
                    0x437e0000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                    0x00000000_u32,
                ],
            ),
        ] {
            let document_read = {
                let reader = std::io::Cursor::new(bytes);
                let file_len = bytes.len() as u64;
                let mut original = tenta_model_formats::GgufReadConstruction::holding(
                    tenta_model_formats::GgufReadInput::Reader { reader, file_len },
                    tenta_model_formats::GgufLimits::default(),
                );
                GgufDocument::read(&mut original, None).expect("literal GGUF");
                match original.into_ready() {
                    tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
                    tenta_model_formats::GgufReadOutcome::Interrupted(original) => {
                        panic!("GGUF fixture interrupted: {:?}", original.refusal())
                    }
                }
            };
            let document = document_read.document();
            assert_eq!(document.data_offset(), 64);
            let source = GgufWeightSource::of(document).expect("actual source");
            assert_eq!(source.artifact_hash().digest(), &document.digest());
            let tensor = source.tensors().first().expect("one actual tensor");
            assert_eq!(tensor.name(), "w");
            assert_eq!(tensor.dimensions(), &[32]);
            let mut encoding = tensor.source_encoding().clone();
            assert_eq!(encoding.use_class(), SourceUse::Weight);
            assert_eq!(encoding.value_identity(), &SourceValueIdentity::SourceOnly);
            let mut untouched = [0xdead_beef; 32];
            let before = (
                budget.blocks(),
                budget.input_bytes(),
                budget.output_elements(),
            );
            assert!(matches!(
                encoding.decode_block(&registry, bytes, 64, &mut untouched, &mut budget),
                Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "unresolved block value"
                ))
            ));
            assert_eq!(untouched, [0xdead_beef; 32]);
            assert_eq!(
                (
                    budget.blocks(),
                    budget.input_bytes(),
                    budget.output_elements()
                ),
                before
            );
            let wrong_alias = if alias == "gguf-q8-0" {
                "gguf-q4-0"
            } else {
                "gguf-q8-0"
            };
            let wrong_id =
                tenta_quant::standard_alias(&registry, wrong_alias).expect("other block ID");
            let wrong = tenta_quant::RegisteredSemanticRef::of(
                registry.resolve(&wrong_id).expect("other registered body"),
            )
            .expect("other body reference");
            let original = encoding.clone();
            assert!(matches!(
                encoding.bind_encoded_storage(&registry, wrong),
                Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "block source identity"
                ))
            ));
            assert_eq!(encoding, original);
            let id = tenta_quant::standard_alias(&registry, alias).expect("block ID");
            let reference = tenta_quant::RegisteredSemanticRef::of(
                registry.resolve(&id).expect("registered body"),
            )
            .expect("body reference");
            encoding
                .bind_encoded_storage(&registry, reference.clone())
                .expect("exact source binding");
            assert_eq!(encoding.use_class(), original.use_class());
            assert_eq!(encoding.use_class(), SourceUse::Weight);
            assert_eq!(
                encoding.value_identity(),
                &SourceValueIdentity::EncodedStorage(reference.clone())
            );
            let mut output = [0xdead_beef; 32];
            let decoded = encoding
                .decode_block(
                    &registry,
                    bytes,
                    document.data_offset(),
                    &mut output,
                    &mut budget,
                )
                .expect("literal block bits");
            assert_eq!(decoded.storage(), &reference);
            assert_eq!(decoded.bits(), &expected);
        }
        assert_eq!(
            (
                budget.blocks(),
                budget.input_bytes(),
                budget.output_elements()
            ),
            (3, 74, 96)
        );
    }
    #[test]
    fn actual_source_profiles_geometry_and_changed_same_id_body_refuse_atomically() {
        let registry =
            tenta_quant::NumericRegistry::with_standard_formats().expect("standard registry");
        let bytes = include_bytes!("../tests/fixtures/registered-block/q4-0.gguf");
        let document_read = {
            let reader = std::io::Cursor::new(bytes.as_slice());
            let file_len = bytes.len() as u64;
            let mut original = tenta_model_formats::GgufReadConstruction::holding(
                tenta_model_formats::GgufReadInput::Reader { reader, file_len },
                tenta_model_formats::GgufLimits::default(),
            );
            GgufDocument::read(&mut original, None).expect("actual document");
            match original.into_ready() {
                tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
                tenta_model_formats::GgufReadOutcome::Interrupted(original) => {
                    panic!("GGUF fixture interrupted: {:?}", original.refusal())
                }
            }
        };
        let document = document_read.document();
        let source = GgufWeightSource::of(document).expect("actual source");
        let original = source
            .tensors()
            .first()
            .expect("tensor")
            .source_encoding()
            .clone();
        let id = tenta_quant::standard_alias(&registry, "gguf-q4-0").expect("block ID");
        let reference =
            tenta_quant::RegisteredSemanticRef::of(registry.resolve(&id).expect("body"))
                .expect("reference");
        for case in 0..4 {
            let mut encoding = original.clone();
            let reason = match case {
                0 => {
                    encoding.container = "gguf/4".into();
                    "unresolved block source profile"
                }
                1 => {
                    encoding.source_schema_profile = 2;
                    "unresolved block source profile"
                }
                2 => {
                    encoding.endian = SourceEndian::Big;
                    "unresolved block source profile"
                }
                _ => {
                    encoding.geometry = SourceStorageGeometry::Blocks {
                        elements: 32,
                        bytes: 19,
                    };
                    "block source geometry"
                }
            };
            let before = encoding.clone();
            assert!(
                matches!(encoding.bind_encoded_storage(&registry, reference.clone()), Err(ModelRuntimeRefusal::SourceGeometryInvalid(actual)) if actual == reason)
            );
            assert_eq!(encoding, before);
        }
        let body = registry
            .resolve_block_storage(&reference)
            .expect("original block body");
        let tenta_quant::BlockCodes::Integer {
            bits,
            transform,
            bit_positions,
        } = body.codes()
        else {
            panic!("integer block body")
        };
        let mut map = bit_positions.clone();
        map.first_mut().expect("first row").reverse();
        let changed = tenta_quant::BlockStorageSemantics::validate(
            tenta_quant::BlockStorageDraft {
                block_elements: body.block_elements(),
                block_bytes: body.block_bytes(),
                wire_order: body.wire_order(),
                codes: tenta_quant::BlockCodes::Integer {
                    bits: *bits,
                    transform: *transform,
                    bit_positions: map,
                },
                scale_field: body.scale_field().clone(),
                scale: body.scale().clone(),
                output: body.output().clone(),
                reconstruction: tenta_quant::BlockReconstruction::ExactF16IntegerProduct,
                roles: body.roles().clone(),
            },
            &registry,
            tenta_quant::BlockProfileLimits::default(),
        )
        .expect("genuinely different valid map");
        let changed =
            tenta_quant::RegisteredSemanticRef::of(&tenta_quant::RegisteredSemantic::new(
                id.clone(),
                tenta_quant::SemanticBody::BlockStorage(changed),
            ))
            .expect("changed full body reference");
        let mut encoding = original.clone();
        assert!(
            matches!(encoding.bind_encoded_storage(&registry, changed), Err(ModelRuntimeRefusal::Numeric(tenta_quant::NumericError::SemanticBodyConflict { id: refused })) if refused.as_ref() == &id)
        );
        assert_eq!(encoding, original);
    }
    #[test]
    fn actual_big_endian_gguf_source_remains_unbound_to_little_block_arithmetic() {
        let registry =
            tenta_quant::NumericRegistry::with_standard_formats().expect("standard registry");
        let bytes = include_bytes!("../tests/fixtures/registered-block/q4-0-big.gguf");
        let document_read = {
            let reader = std::io::Cursor::new(bytes.as_slice());
            let file_len = bytes.len() as u64;
            let mut original = tenta_model_formats::GgufReadConstruction::holding(
                tenta_model_formats::GgufReadInput::Reader { reader, file_len },
                tenta_model_formats::GgufLimits::default(),
            );
            GgufDocument::read(&mut original, None).expect("actual Big document");
            match original.into_ready() {
                tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
                tenta_model_formats::GgufReadOutcome::Interrupted(original) => {
                    panic!("GGUF fixture interrupted: {:?}", original.refusal())
                }
            }
        };
        let document = document_read.document();
        assert_eq!(
            document.byte_order(),
            tenta_model_formats::GgufByteOrder::Big
        );
        let source = GgufWeightSource::of(document).expect("actual Big source");
        let mut encoding = source
            .tensors()
            .first()
            .expect("actual Big tensor")
            .source_encoding()
            .clone();
        assert_eq!(encoding.use_class(), SourceUse::Weight);
        assert_eq!(encoding.value_identity(), &SourceValueIdentity::SourceOnly);
        let id = tenta_quant::standard_alias(&registry, "gguf-q4-0").expect("block ID");
        let reference =
            tenta_quant::RegisteredSemanticRef::of(registry.resolve(&id).expect("body"))
                .expect("reference");
        let before = encoding.clone();
        assert!(matches!(
            encoding.bind_encoded_storage(&registry, reference),
            Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "unresolved block source profile"
            ))
        ));
        assert_eq!(encoding, before);
    }

    #[test]
    fn actual_affine_gguf_sources_share_budget_and_preserve_exact_bound_identity() {
        let registry =
            tenta_quant::NumericRegistry::with_standard_formats().expect("standard registry");
        let mut budget = tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks: 2,
            input_bytes: 44,
            output_elements: 64,
        });
        for (bytes, alias, expected) in [
            (
                include_bytes!("../tests/fixtures/registered-block-affine/q4-1.gguf").as_slice(),
                "gguf-q4-1",
                [
                    0xbf000000_u32,
                    0x3f800000_u32,
                    0x40200000_u32,
                    0x40800000_u32,
                    0x40b00000_u32,
                    0x40e00000_u32,
                    0x41080000_u32,
                    0x41200000_u32,
                    0x41380000_u32,
                    0x41500000_u32,
                    0x41680000_u32,
                    0x41800000_u32,
                    0x418c0000_u32,
                    0x41980000_u32,
                    0x41a40000_u32,
                    0x41b00000_u32,
                    0x41b00000_u32,
                    0x41a40000_u32,
                    0x41980000_u32,
                    0x418c0000_u32,
                    0x41800000_u32,
                    0x41680000_u32,
                    0x41500000_u32,
                    0x41380000_u32,
                    0x41200000_u32,
                    0x41080000_u32,
                    0x40e00000_u32,
                    0x40b00000_u32,
                    0x40800000_u32,
                    0x40200000_u32,
                    0x3f800000_u32,
                    0xbf000000_u32,
                ],
            ),
            (
                include_bytes!("../tests/fixtures/registered-block-affine/q5-1.gguf").as_slice(),
                "gguf-q5-1",
                [
                    0xbf000000_u32,
                    0x3f800000_u32,
                    0x40200000_u32,
                    0x40800000_u32,
                    0x40b00000_u32,
                    0x40e00000_u32,
                    0x41080000_u32,
                    0x41200000_u32,
                    0x41380000_u32,
                    0x41500000_u32,
                    0x41680000_u32,
                    0x41800000_u32,
                    0x418c0000_u32,
                    0x41980000_u32,
                    0x41a40000_u32,
                    0x41b00000_u32,
                    0x41bc0000_u32,
                    0x41c80000_u32,
                    0x41d40000_u32,
                    0x41e00000_u32,
                    0x41ec0000_u32,
                    0x41f80000_u32,
                    0x42020000_u32,
                    0x42080000_u32,
                    0x420e0000_u32,
                    0x42140000_u32,
                    0x421a0000_u32,
                    0x42200000_u32,
                    0x42260000_u32,
                    0x422c0000_u32,
                    0x42320000_u32,
                    0x42380000_u32,
                ],
            ),
        ] {
            let document_read = {
                let reader = std::io::Cursor::new(bytes);
                let file_len = bytes.len() as u64;
                let mut original = tenta_model_formats::GgufReadConstruction::holding(
                    tenta_model_formats::GgufReadInput::Reader { reader, file_len },
                    tenta_model_formats::GgufLimits::default(),
                );
                GgufDocument::read(&mut original, None).expect("literal affine GGUF");
                match original.into_ready() {
                    tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
                    tenta_model_formats::GgufReadOutcome::Interrupted(original) => {
                        panic!("GGUF fixture interrupted: {:?}", original.refusal())
                    }
                }
            };
            let document = document_read.document();
            let source = GgufWeightSource::of(document).expect("actual affine source");
            assert_eq!(source.artifact_hash().digest(), &document.digest());
            let mut encoding = source
                .tensors()
                .first()
                .expect("w tensor")
                .source_encoding()
                .clone();
            assert_eq!(encoding.use_class(), SourceUse::Weight);
            assert_eq!(encoding.value_identity(), &SourceValueIdentity::SourceOnly);
            let id = tenta_quant::standard_alias(&registry, alias).expect("actual affine ID");
            let storage =
                tenta_quant::RegisteredSemanticRef::of(registry.resolve(&id).expect("body"))
                    .expect("actual reference");
            encoding
                .bind_encoded_storage(&registry, storage.clone())
                .expect("exact affine binding");
            assert_eq!(encoding.use_class(), SourceUse::Weight);
            assert_eq!(
                encoding.value_identity(),
                &SourceValueIdentity::EncodedStorage(storage)
            );
            let mut output = [0xdead_beef; 32];
            encoding
                .decode_block(&registry, bytes, 64, &mut output, &mut budget)
                .expect("affine bits");
            assert_eq!(output, expected);
            let before = (
                budget.blocks(),
                budget.input_bytes(),
                budget.output_elements(),
            );
            let mut sentinel = [0xdead_beef; 32];
            assert!(matches!(
                encoding.decode_block(&registry, bytes, u64::MAX, &mut sentinel, &mut budget),
                Err(ModelRuntimeRefusal::Numeric(
                    tenta_quant::NumericError::BlockDecode(
                        tenta_quant::BlockDecodeDefect::RangeOverflow
                    )
                ))
            ));
            assert_eq!(sentinel, [0xdead_beef; 32]);
            assert_eq!(
                (
                    budget.blocks(),
                    budget.input_bytes(),
                    budget.output_elements()
                ),
                before
            );
        }
        assert_eq!(
            (
                budget.blocks(),
                budget.input_bytes(),
                budget.output_elements()
            ),
            (2, 44, 64)
        );
    }

    #[test]
    fn actual_affine_profile_and_same_id_changed_body_binding_refuse_atomically() {
        let registry =
            tenta_quant::NumericRegistry::with_standard_formats().expect("standard registry");
        let bytes =
            include_bytes!("../tests/fixtures/registered-block-affine/q4-1.gguf").as_slice();
        let document_read = {
            let reader = std::io::Cursor::new(bytes);
            let file_len = bytes.len() as u64;
            let mut original = tenta_model_formats::GgufReadConstruction::holding(
                tenta_model_formats::GgufReadInput::Reader { reader, file_len },
                tenta_model_formats::GgufLimits::default(),
            );
            GgufDocument::read(&mut original, None).expect("literal affine GGUF");
            match original.into_ready() {
                tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
                tenta_model_formats::GgufReadOutcome::Interrupted(original) => {
                    panic!("GGUF fixture interrupted: {:?}", original.refusal())
                }
            }
        };
        let document = document_read.document();
        let source = GgufWeightSource::of(document).expect("actual affine source");
        let original = source
            .tensors()
            .first()
            .expect("w")
            .source_encoding()
            .clone();
        let id = tenta_quant::standard_alias(&registry, "gguf-q4-1").expect("affine ID");
        let storage = tenta_quant::RegisteredSemanticRef::of(registry.resolve(&id).expect("body"))
            .expect("ref");
        for (container, profile, endian) in [
            ("gguf/4", 1, SourceEndian::Little),
            ("gguf/3", 2, SourceEndian::Little),
            ("gguf/3", 1, SourceEndian::Big),
        ] {
            let mut encoding = original.clone();
            encoding.container = container.to_owned();
            encoding.source_schema_profile = profile;
            encoding.endian = endian;
            let before = encoding.clone();
            assert!(matches!(
                encoding.bind_encoded_storage(&registry, storage.clone()),
                Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "unresolved block source profile"
                ))
            ));
            assert_eq!(encoding, before);
        }
        let mut wrong_geometry = original.clone();
        wrong_geometry.geometry = SourceStorageGeometry::Blocks {
            elements: 32,
            bytes: 21,
        };
        let before = wrong_geometry.clone();
        assert!(matches!(
            wrong_geometry.bind_encoded_storage(&registry, storage.clone()),
            Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "block source geometry"
            ))
        ));
        assert_eq!(wrong_geometry, before);
        let body = registry
            .resolve_block_storage(&storage)
            .expect("affine body");
        let tenta_quant::BlockCodes::Integer {
            bits,
            transform,
            bit_positions,
        } = body.codes()
        else {
            panic!("integer block body")
        };
        let mut map = bit_positions.clone();
        map.first_mut().expect("first row").reverse();
        let changed = tenta_quant::BlockStorageSemantics::validate(
            tenta_quant::BlockStorageDraft {
                block_elements: body.block_elements(),
                block_bytes: body.block_bytes(),
                wire_order: body.wire_order(),
                codes: tenta_quant::BlockCodes::Integer {
                    bits: *bits,
                    transform: *transform,
                    bit_positions: map,
                },
                scale_field: body.scale_field().clone(),
                scale: body.scale().clone(),
                output: body.output().clone(),
                reconstruction: tenta_quant::BlockReconstruction::ExactF16IntegerProductPlusF16 {
                    offset: 2,
                    addend: body.scale().clone(),
                },
                roles: body.roles().clone(),
            },
            &registry,
            tenta_quant::BlockProfileLimits::default(),
        )
        .expect("valid changed affine map");
        let changed =
            tenta_quant::RegisteredSemanticRef::of(&tenta_quant::RegisteredSemantic::new(
                id.clone(),
                tenta_quant::SemanticBody::BlockStorage(changed),
            ))
            .expect("same ID changed body");
        let mut encoding = original.clone();
        assert!(matches!(encoding.bind_encoded_storage(&registry,changed),
            Err(ModelRuntimeRefusal::Numeric(tenta_quant::NumericError::SemanticBodyConflict{ id:ref actual }))
                if actual.as_ref()==&id));
        assert_eq!(encoding, original);
    }
    #[test]
    fn actual_mapped_gguf_sources_bind_and_decode_all_independent_rows() {
        let registry = tenta_quant::NumericRegistry::with_standard_formats().expect("registry");
        let mut usage = tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks: 3,
            input_bytes: 530,
            output_elements: 768,
        });
        for (bytes, alias, expected) in [
            (
                include_bytes!("../tests/fixtures/registered-block-mapped/q4-k.gguf").as_slice(),
                "gguf-q4-k",
                include_bytes!(
                    "../../quant/tests/fixtures/registered-block-mapped/q4-k.expected-f32le"
                )
                .as_slice(),
            ),
            (
                include_bytes!("../tests/fixtures/registered-block-mapped/q5-k.gguf").as_slice(),
                "gguf-q5-k",
                include_bytes!(
                    "../../quant/tests/fixtures/registered-block-mapped/q5-k.expected-f32le"
                )
                .as_slice(),
            ),
            (
                include_bytes!("../tests/fixtures/registered-block-mapped/q6-k.gguf").as_slice(),
                "gguf-q6-k",
                include_bytes!(
                    "../../quant/tests/fixtures/registered-block-mapped/q6-k.expected-f32le"
                )
                .as_slice(),
            ),
        ] {
            let document_read = {
                let reader = std::io::Cursor::new(bytes);
                let file_len = bytes.len() as u64;
                let mut original = tenta_model_formats::GgufReadConstruction::holding(
                    tenta_model_formats::GgufReadInput::Reader { reader, file_len },
                    tenta_model_formats::GgufLimits::default(),
                );
                GgufDocument::read(&mut original, None).expect("actual mapped GGUF");
                match original.into_ready() {
                    tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
                    tenta_model_formats::GgufReadOutcome::Interrupted(original) => {
                        panic!("GGUF fixture interrupted: {:?}", original.refusal())
                    }
                }
            };
            let document = document_read.document();
            let source = GgufWeightSource::of(document).expect("source");
            assert_eq!(source.artifact_hash().digest(), &document.digest());
            let mut encoding = source
                .tensors()
                .first()
                .expect("w")
                .source_encoding()
                .clone();
            assert_eq!(encoding.use_class(), SourceUse::Weight);
            assert_eq!(encoding.value_identity(), &SourceValueIdentity::SourceOnly);
            let id = tenta_quant::standard_alias(&registry, alias).expect("mapped ID");
            let storage =
                tenta_quant::RegisteredSemanticRef::of(registry.resolve(&id).expect("body"))
                    .expect("full ref");
            encoding
                .bind_encoded_storage(&registry, storage.clone())
                .expect("exact source association");
            assert_eq!(encoding.use_class(), SourceUse::Weight);
            assert_eq!(
                encoding.value_identity(),
                &SourceValueIdentity::EncodedStorage(storage)
            );
            let mut output = [0xdead_beef; 256];
            encoding
                .decode_block(&registry, bytes, 64, &mut output, &mut usage)
                .expect("actual mapped values");
            let expected: Vec<u32> = expected
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .collect();
            assert_eq!(output.as_slice(), expected);
        }
        assert_eq!(
            (usage.blocks(), usage.input_bytes(), usage.output_elements()),
            (3, 530, 768)
        );
    }
    #[test]
    fn actual_mapped_profile_body_geometry_and_ranges_refuse_atomically() {
        let registry = tenta_quant::NumericRegistry::with_standard_formats().expect("registry");
        let bytes =
            include_bytes!("../tests/fixtures/registered-block-mapped/q4-k.gguf").as_slice();
        let document_read = {
            let reader = std::io::Cursor::new(bytes);
            let file_len = bytes.len() as u64;
            let mut original = tenta_model_formats::GgufReadConstruction::holding(
                tenta_model_formats::GgufReadInput::Reader { reader, file_len },
                tenta_model_formats::GgufLimits::default(),
            );
            GgufDocument::read(&mut original, None).expect("mapped document");
            match original.into_ready() {
                tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
                tenta_model_formats::GgufReadOutcome::Interrupted(original) => {
                    panic!("GGUF fixture interrupted: {:?}", original.refusal())
                }
            }
        };
        let document = document_read.document();
        let source = GgufWeightSource::of(document).expect("source");
        let original = source
            .tensors()
            .first()
            .expect("w")
            .source_encoding()
            .clone();
        let id = tenta_quant::standard_alias(&registry, "gguf-q4-k").expect("ID");
        let storage = tenta_quant::RegisteredSemanticRef::of(registry.resolve(&id).expect("body"))
            .expect("ref");
        let big_bytes =
            include_bytes!("../tests/fixtures/registered-block-mapped/q4-k-be.gguf").as_slice();
        let big_document_read = {
            let reader = std::io::Cursor::new(big_bytes);
            let file_len = big_bytes.len() as u64;
            let mut original = tenta_model_formats::GgufReadConstruction::holding(
                tenta_model_formats::GgufReadInput::Reader { reader, file_len },
                tenta_model_formats::GgufLimits::default(),
            );
            GgufDocument::read(&mut original, None).expect("actual big-endian mapped container");
            match original.into_ready() {
                tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
                tenta_model_formats::GgufReadOutcome::Interrupted(original) => {
                    panic!("GGUF fixture interrupted: {:?}", original.refusal())
                }
            }
        };
        let big_document = big_document_read.document();
        assert_eq!(
            big_document.byte_order(),
            tenta_model_formats::GgufByteOrder::Big
        );
        let big_source = GgufWeightSource::of(big_document).expect("big-endian source facts");
        let mut big_encoding = big_source
            .tensors()
            .first()
            .expect("w")
            .source_encoding()
            .clone();
        assert_eq!(big_encoding.endian, SourceEndian::Big);
        let before = big_encoding.clone();
        assert!(matches!(
            big_encoding.bind_encoded_storage(&registry, storage.clone()),
            Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "unresolved block source profile"
            ))
        ));
        assert_eq!(big_encoding, before);
        for (container, profile, endian) in [
            ("gguf/4", 1, SourceEndian::Little),
            ("foreign", 1, SourceEndian::Little),
            ("gguf/3", 2, SourceEndian::Little),
            ("gguf/3", 1, SourceEndian::Big),
        ] {
            let mut candidate = original.clone();
            candidate.container = container.to_owned();
            candidate.source_schema_profile = profile;
            candidate.endian = endian;
            let before = candidate.clone();
            assert!(matches!(
                candidate.bind_encoded_storage(&registry, storage.clone()),
                Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "unresolved block source profile"
                ))
            ));
            assert_eq!(candidate, before);
        }
        let mut wrong_geometry = original.clone();
        wrong_geometry.geometry = SourceStorageGeometry::Blocks {
            elements: 128,
            bytes: 144,
        };
        let before = wrong_geometry.clone();
        assert!(matches!(
            wrong_geometry.bind_encoded_storage(&registry, storage.clone()),
            Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                "block source geometry"
            ))
        ));
        assert_eq!(wrong_geometry, before);
        let body = registry
            .resolve_block_storage(&storage)
            .expect("typed body");
        let mut reconstruction = body.reconstruction().clone();
        let tenta_quant::BlockReconstruction::ExactF16MappedIntegerProductMinusF16Mapped {
            multipliers,
            ..
        } = &mut reconstruction
        else {
            panic!("actual mapped body")
        };
        let first = multipliers.output_parameters.get_mut(0).expect("row0");
        *first = 1;
        let changed = tenta_quant::BlockStorageSemantics::validate(
            tenta_quant::BlockStorageDraft {
                block_elements: body.block_elements(),
                block_bytes: body.block_bytes(),
                wire_order: body.wire_order(),
                codes: body.codes().clone(),
                scale_field: body.scale_field().clone(),
                scale: body.scale().clone(),
                output: body.output().clone(),
                reconstruction,
                roles: body.roles().clone(),
            },
            &registry,
            tenta_quant::BlockProfileLimits::default(),
        )
        .expect("valid distinct mapped row association");
        let changed_entry = tenta_quant::RegisteredSemantic::new(
            storage.id().clone(),
            tenta_quant::SemanticBody::BlockStorage(changed),
        );
        let changed_ref = tenta_quant::RegisteredSemanticRef::of(&changed_entry)
            .expect("actual changed body ref");
        let mut encoding = original.clone();
        assert!(matches!(
            encoding.bind_encoded_storage(&registry, changed_ref),
            Err(ModelRuntimeRefusal::Numeric(
                tenta_quant::NumericError::SemanticBodyConflict { .. }
            ))
        ));
        assert_eq!(encoding, original);
        encoding
            .bind_encoded_storage(&registry, storage)
            .expect("actual valid binding");
        for (offset, input, expected) in [
            (
                u64::MAX,
                bytes,
                tenta_quant::BlockDecodeDefect::RangeOverflow,
            ),
            (
                64,
                bytes
                    .get(..bytes.len() - 1)
                    .expect("actual truncated input"),
                tenta_quant::BlockDecodeDefect::RangeOutOfBounds,
            ),
        ] {
            let mut usage = tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
                blocks: 1,
                input_bytes: 144,
                output_elements: 256,
            });
            let mut sentinel = [0xdead_beef; 256];
            assert!(
                matches!(encoding.decode_block(&registry, input, offset, &mut sentinel, &mut usage), Err(ModelRuntimeRefusal::Numeric(tenta_quant::NumericError::BlockDecode(actual))) if actual == expected)
            );
            assert_eq!(sentinel, [0xdead_beef; 256]);
            assert_eq!(
                (usage.blocks(), usage.input_bytes(), usage.output_elements()),
                (0, 0, 0)
            );
        }
    }

    #[test]
    fn actual_q2_q3_sources_bind_exact_bodies_and_decode_all_literal_rows() {
        let registry = tenta_quant::NumericRegistry::with_standard_formats().expect("registry");
        let mut usage = tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks: 2,
            input_bytes: 194,
            output_elements: 512,
        });
        for (alias, bytes, expected) in [
            (
                "gguf-q2-k",
                include_bytes!("../tests/fixtures/registered-block-mapped/q2-k.gguf").as_slice(),
                include_bytes!(
                    "../../quant/tests/fixtures/registered-block-mapped/q2-k.expected-f32le"
                )
                .as_slice(),
            ),
            (
                "gguf-q3-k",
                include_bytes!("../tests/fixtures/registered-block-mapped/q3-k.gguf").as_slice(),
                include_bytes!(
                    "../../quant/tests/fixtures/registered-block-mapped/q3-k.expected-f32le"
                )
                .as_slice(),
            ),
        ] {
            let document_read = {
                let reader = std::io::Cursor::new(bytes);
                let file_len = bytes.len() as u64;
                let mut original = tenta_model_formats::GgufReadConstruction::holding(
                    tenta_model_formats::GgufReadInput::Reader { reader, file_len },
                    tenta_model_formats::GgufLimits::default(),
                );
                GgufDocument::read(&mut original, None).expect("actual mapped GGUF");
                match original.into_ready() {
                    tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
                    tenta_model_formats::GgufReadOutcome::Interrupted(original) => {
                        panic!("GGUF fixture interrupted: {:?}", original.refusal())
                    }
                }
            };
            let document = document_read.document();
            let source = GgufWeightSource::of(document).expect("source");
            assert_eq!(source.artifact_hash().digest(), &document.digest());
            let original = source
                .tensors()
                .first()
                .expect("w")
                .source_encoding()
                .clone();
            assert_eq!(original.use_class(), SourceUse::Weight);
            assert_eq!(original.value_identity(), &SourceValueIdentity::SourceOnly);
            let id = tenta_quant::standard_alias(&registry, alias).expect("ID");
            let storage =
                tenta_quant::RegisteredSemanticRef::of(registry.resolve(&id).expect("entry"))
                    .expect("ref");
            let mut encoding = original.clone();
            encoding
                .bind_encoded_storage(&registry, storage.clone())
                .expect("exact binding");
            assert_eq!(encoding.use_class(), original.use_class());
            assert_eq!(
                encoding.value_identity(),
                &SourceValueIdentity::EncodedStorage(storage.clone())
            );
            let mut output = [0xdead_beef; 256];
            let decoded = encoding
                .decode_block(&registry, bytes, 64, &mut output, &mut usage)
                .expect("source values");
            let words: Vec<u32> = expected
                .as_chunks::<4>()
                .0
                .iter()
                .map(|x| u32::from_le_bytes(*x))
                .collect();
            assert_eq!(decoded.bits(), words);
            for (profile, endian) in [(2, SourceEndian::Little), (1, SourceEndian::Big)] {
                let mut refused = original.clone();
                refused.source_schema_profile = profile;
                refused.endian = endian;
                let before = refused.clone();
                assert!(matches!(
                    refused.bind_encoded_storage(&registry, storage.clone()),
                    Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "unresolved block source profile"
                    ))
                ));
                assert_eq!(refused, before);
            }
            let other = tenta_quant::standard_alias(
                &registry,
                if alias == "gguf-q2-k" {
                    "gguf-q3-k"
                } else {
                    "gguf-q2-k"
                },
            )
            .expect("other ID");
            let other = tenta_quant::RegisteredSemanticRef::of(
                registry.resolve(&other).expect("other entry"),
            )
            .expect("other ref");
            let mut refused = original.clone();
            assert!(matches!(
                refused.bind_encoded_storage(&registry, other),
                Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "block source identity"
                ))
            ));
            assert_eq!(refused, original);
            let mut refused = original.clone();
            refused.geometry = SourceStorageGeometry::Blocks {
                elements: 128,
                bytes: 84,
            };
            let before = refused.clone();
            assert!(matches!(
                refused.bind_encoded_storage(&registry, storage),
                Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "block source geometry"
                ))
            ));
            assert_eq!(refused, before);
        }
        assert_eq!(
            (usage.blocks(), usage.input_bytes(), usage.output_elements()),
            (2, 194, 512)
        );
    }
    #[test]
    fn actual_iq4_sources_bind_exact_literal_bodies_without_authority_promotion() {
        let registry = tenta_quant::NumericRegistry::with_standard_formats().expect("registry");
        let mut usage = tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks: 4,
            input_bytes: 308,
            output_elements: 576,
        });
        for (alias, bytes, expected) in [
            (
                "gguf-iq4-nl",
                include_bytes!("../tests/fixtures/registered-literal/iq4-nl-v2-little.gguf")
                    .as_slice(),
                include_bytes!(
                    "../../quant/tests/fixtures/registered-literal/iq4-nl-3e00.expected-f32le"
                )
                .as_slice(),
            ),
            (
                "gguf-iq4-nl",
                include_bytes!("../tests/fixtures/registered-literal/iq4-nl-v3-little.gguf")
                    .as_slice(),
                include_bytes!(
                    "../../quant/tests/fixtures/registered-literal/iq4-nl-3e00.expected-f32le"
                )
                .as_slice(),
            ),
            (
                "gguf-iq4-xs",
                include_bytes!("../tests/fixtures/registered-literal/iq4-xs-v2-little.gguf")
                    .as_slice(),
                include_bytes!(
                    "../../quant/tests/fixtures/registered-literal/iq4-xs-3e00.expected-f32le"
                )
                .as_slice(),
            ),
            (
                "gguf-iq4-xs",
                include_bytes!("../tests/fixtures/registered-literal/iq4-xs-v3-little.gguf")
                    .as_slice(),
                include_bytes!(
                    "../../quant/tests/fixtures/registered-literal/iq4-xs-3e00.expected-f32le"
                )
                .as_slice(),
            ),
        ] {
            let mut original_read = tenta_model_formats::GgufReadConstruction::holding(
                tenta_model_formats::GgufReadInput::Reader {
                    reader: std::io::Cursor::new(bytes),
                    file_len: bytes.len() as u64,
                },
                tenta_model_formats::GgufLimits::default(),
            );
            GgufDocument::read(&mut original_read, None).expect("literal GGUF");
            let read = match original_read.into_ready() {
                tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
                tenta_model_formats::GgufReadOutcome::Interrupted(original) => {
                    panic!("literal source refused: {:?}", original.refusal())
                }
            };
            let source = GgufWeightSource::of(read.document()).expect("source");
            let original = source
                .tensors()
                .first()
                .expect("tensor")
                .source_encoding()
                .clone();
            assert_eq!(original.use_class(), SourceUse::Weight);
            assert_eq!(original.value_identity(), &SourceValueIdentity::SourceOnly);
            let id = tenta_quant::standard_alias(&registry, alias).expect("ID");
            let reference =
                tenta_quant::RegisteredSemanticRef::of(registry.resolve(&id).expect("body"))
                    .expect("reference");
            let mut encoding = original.clone();
            encoding
                .bind_encoded_storage(&registry, reference.clone())
                .expect("exact binding");
            assert_eq!(encoding.use_class(), original.use_class());
            assert_eq!(
                encoding.value_identity(),
                &SourceValueIdentity::EncodedStorage(reference.clone())
            );
            let mut output = vec![0xdead_beef; expected.len() / 4];
            let decoded = encoding
                .decode_block(&registry, bytes, 64, &mut output, &mut usage)
                .expect("literal values");
            let words: Vec<u32> = expected
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .collect();
            assert_eq!(decoded.bits(), words);
            for (version, profile, endian) in [
                ("gguf/4", 1, SourceEndian::Little),
                ("gguf/3", 2, SourceEndian::Little),
                ("gguf/3", 1, SourceEndian::Big),
            ] {
                let mut refused = original.clone();
                refused.container = version.to_owned();
                refused.source_schema_profile = profile;
                refused.endian = endian;
                let before = refused.clone();
                assert!(matches!(
                    refused.bind_encoded_storage(&registry, reference.clone()),
                    Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "unresolved block source profile"
                    ))
                ));
                assert_eq!(refused, before);
            }
            let mut refused = original.clone();
            refused.geometry = SourceStorageGeometry::Blocks {
                elements: 1,
                bytes: 1,
            };
            let before = refused.clone();
            assert!(matches!(
                refused.bind_encoded_storage(&registry, reference.clone()),
                Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "block source geometry"
                ))
            ));
            assert_eq!(refused, before);
            let body = registry.resolve_block_storage(&reference).expect("block");
            let tenta_quant::BlockCodes::Integer {
                bits,
                transform,
                bit_positions,
            } = body.codes()
            else {
                panic!("integer block body")
            };
            let mut rows = bit_positions.clone();
            rows.swap(0, 1);
            let changed = tenta_quant::BlockStorageSemantics::validate(
                tenta_quant::BlockStorageDraft {
                    block_elements: body.block_elements(),
                    block_bytes: body.block_bytes(),
                    wire_order: body.wire_order(),
                    codes: tenta_quant::BlockCodes::Integer {
                        bits: *bits,
                        transform: *transform,
                        bit_positions: rows,
                    },
                    scale_field: body.scale_field().clone(),
                    scale: body.scale().clone(),
                    output: body.output().clone(),
                    reconstruction: body.reconstruction().clone(),
                    roles: body.roles().clone(),
                },
                &registry,
                tenta_quant::BlockProfileLimits::default(),
            )
            .expect("changed valid layout");
            let changed = tenta_quant::RegisteredSemantic::new(
                id,
                tenta_quant::SemanticBody::BlockStorage(changed),
            );
            let changed =
                tenta_quant::RegisteredSemanticRef::of(&changed).expect("changed reference");
            let mut refused = original.clone();
            assert!(matches!(
                refused.bind_encoded_storage(&registry, changed),
                Err(ModelRuntimeRefusal::Numeric(
                    tenta_quant::NumericError::SemanticBodyConflict { .. }
                ))
            ));
            assert_eq!(refused, original);
        }
        assert_eq!(
            (usage.blocks(), usage.input_bytes(), usage.output_elements()),
            (4, 308, 576)
        );
        for (alias, bytes) in [
            (
                "gguf-iq4-nl",
                include_bytes!("../tests/fixtures/registered-literal/iq4-nl-v3-big.gguf")
                    .as_slice(),
            ),
            (
                "gguf-iq4-xs",
                include_bytes!("../tests/fixtures/registered-literal/iq4-xs-v3-big.gguf")
                    .as_slice(),
            ),
        ] {
            let mut original = tenta_model_formats::GgufReadConstruction::holding(
                tenta_model_formats::GgufReadInput::Reader {
                    reader: std::io::Cursor::new(bytes),
                    file_len: bytes.len() as u64,
                },
                tenta_model_formats::GgufLimits::default(),
            );
            GgufDocument::read(&mut original, None).expect("actual BE container");
            let read = match original.into_ready() {
                tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
                tenta_model_formats::GgufReadOutcome::Interrupted(original) => {
                    panic!("BE refused: {:?}", original.refusal())
                }
            };
            let source = GgufWeightSource::of(read.document()).expect("BE source");
            let encoding = source.tensors().first().expect("tensor").source_encoding();
            assert_eq!(encoding.endian(), SourceEndian::Big);
            assert_eq!(encoding.value_identity(), &SourceValueIdentity::SourceOnly);
            let before = encoding.clone();
            let mut refused = before.clone();
            let reference = tenta_quant::RegisteredSemanticRef::of(
                registry
                    .resolve(&tenta_quant::standard_alias(&registry, alias).expect("ID"))
                    .expect("entry"),
            )
            .expect("reference");
            assert!(matches!(
                refused.bind_encoded_storage(&registry, reference),
                Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                    "unresolved block source profile"
                ))
            ));
            assert_eq!(refused, before);
        }
    }
}

#[cfg(test)]
mod indexed_grid_source_tests {
    use super::*;
    #[test]
    fn all_seven_real_containers_bind_only_exact_little_storage_bodies() {
        let registry = tenta_quant::NumericRegistry::with_standard_formats().expect("registry");
        for (name, little, version, ggml_type, expected_sha256, bytes) in [
            (
                "gguf-iq2-xxs",
                true,
                2,
                16,
                [
                    106, 200, 159, 251, 214, 222, 51, 244, 207, 198, 237, 23, 187, 201, 165, 11,
                    150, 89, 249, 202, 50, 135, 181, 230, 31, 0, 245, 244, 104, 220, 183, 18,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq2-xxs-v2-le.gguf").as_slice(),
            ),
            (
                "gguf-iq2-xxs",
                true,
                3,
                16,
                [
                    17, 149, 54, 31, 47, 88, 234, 31, 29, 87, 57, 190, 136, 212, 223, 153, 246,
                    189, 1, 221, 81, 122, 236, 207, 34, 103, 251, 73, 80, 221, 243, 118,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq2-xxs-v3-le.gguf").as_slice(),
            ),
            (
                "gguf-iq2-xxs",
                false,
                3,
                16,
                [
                    26, 122, 140, 152, 156, 249, 171, 86, 47, 13, 44, 38, 192, 187, 131, 136, 86,
                    28, 236, 53, 53, 43, 111, 211, 18, 179, 96, 58, 132, 174, 31, 74,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq2-xxs-v3-be.gguf").as_slice(),
            ),
            (
                "gguf-iq2-xs",
                true,
                2,
                17,
                [
                    245, 86, 147, 151, 97, 142, 78, 49, 139, 156, 0, 253, 225, 2, 147, 142, 163,
                    76, 117, 20, 147, 127, 73, 90, 45, 131, 157, 15, 192, 197, 129, 148,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq2-xs-v2-le.gguf").as_slice(),
            ),
            (
                "gguf-iq2-xs",
                true,
                3,
                17,
                [
                    165, 63, 223, 208, 9, 15, 99, 234, 19, 130, 124, 142, 218, 110, 44, 42, 147,
                    219, 26, 234, 53, 114, 227, 8, 211, 110, 242, 225, 59, 40, 156, 162,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq2-xs-v3-le.gguf").as_slice(),
            ),
            (
                "gguf-iq2-xs",
                false,
                3,
                17,
                [
                    133, 5, 50, 184, 247, 230, 232, 51, 51, 200, 118, 181, 201, 143, 236, 198, 141,
                    249, 22, 249, 47, 0, 170, 14, 62, 95, 144, 62, 212, 163, 108, 161,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq2-xs-v3-be.gguf").as_slice(),
            ),
            (
                "gguf-iq2-s",
                true,
                2,
                22,
                [
                    3, 91, 100, 210, 239, 87, 147, 55, 184, 112, 25, 221, 63, 81, 72, 75, 24, 209,
                    224, 56, 189, 138, 123, 141, 235, 183, 54, 46, 106, 207, 121, 178,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq2-s-v2-le.gguf").as_slice(),
            ),
            (
                "gguf-iq2-s",
                true,
                3,
                22,
                [
                    72, 136, 50, 18, 134, 154, 248, 38, 77, 52, 193, 63, 70, 252, 188, 127, 206,
                    139, 127, 143, 252, 147, 25, 80, 136, 209, 54, 238, 251, 142, 93, 141,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq2-s-v3-le.gguf").as_slice(),
            ),
            (
                "gguf-iq2-s",
                false,
                3,
                22,
                [
                    7, 40, 65, 129, 234, 107, 133, 47, 208, 70, 61, 228, 237, 187, 203, 34, 34,
                    239, 180, 192, 40, 154, 207, 240, 230, 75, 235, 174, 104, 38, 130, 15,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq2-s-v3-be.gguf").as_slice(),
            ),
            (
                "gguf-iq3-xxs",
                true,
                2,
                18,
                [
                    126, 206, 24, 100, 238, 110, 63, 204, 106, 54, 156, 197, 191, 109, 177, 56, 12,
                    167, 194, 64, 229, 255, 39, 244, 80, 18, 43, 143, 176, 166, 220, 202,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq3-xxs-v2-le.gguf").as_slice(),
            ),
            (
                "gguf-iq3-xxs",
                true,
                3,
                18,
                [
                    14, 61, 39, 240, 10, 88, 7, 148, 191, 180, 126, 147, 117, 123, 22, 180, 207,
                    253, 189, 158, 246, 145, 123, 194, 228, 101, 9, 26, 77, 110, 195, 179,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq3-xxs-v3-le.gguf").as_slice(),
            ),
            (
                "gguf-iq3-xxs",
                false,
                3,
                18,
                [
                    70, 22, 110, 57, 153, 70, 207, 175, 201, 241, 228, 32, 212, 121, 80, 101, 30,
                    170, 214, 153, 216, 66, 176, 159, 196, 58, 143, 187, 218, 115, 78, 120,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq3-xxs-v3-be.gguf").as_slice(),
            ),
            (
                "gguf-iq3-s",
                true,
                2,
                21,
                [
                    70, 76, 95, 195, 32, 5, 135, 46, 146, 187, 31, 250, 177, 253, 255, 113, 184,
                    57, 154, 137, 39, 92, 107, 245, 145, 186, 85, 245, 180, 153, 144, 117,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq3-s-v2-le.gguf").as_slice(),
            ),
            (
                "gguf-iq3-s",
                true,
                3,
                21,
                [
                    178, 146, 3, 225, 100, 155, 38, 21, 227, 165, 117, 203, 255, 106, 140, 208,
                    229, 247, 29, 175, 115, 183, 145, 130, 167, 176, 16, 121, 34, 42, 11, 220,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq3-s-v3-le.gguf").as_slice(),
            ),
            (
                "gguf-iq3-s",
                false,
                3,
                21,
                [
                    154, 58, 138, 87, 20, 21, 8, 76, 232, 71, 199, 159, 148, 162, 20, 160, 87, 247,
                    71, 125, 179, 206, 35, 35, 48, 255, 120, 64, 44, 57, 106, 205,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq3-s-v3-be.gguf").as_slice(),
            ),
            (
                "gguf-iq1-s",
                true,
                2,
                19,
                [
                    47, 162, 185, 99, 243, 127, 78, 23, 125, 194, 121, 53, 216, 219, 171, 106, 116,
                    116, 129, 183, 54, 93, 99, 104, 255, 28, 181, 22, 77, 86, 185, 207,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq1-s-v2-le.gguf").as_slice(),
            ),
            (
                "gguf-iq1-s",
                true,
                3,
                19,
                [
                    153, 0, 187, 235, 78, 24, 115, 186, 56, 125, 25, 147, 96, 244, 88, 63, 95, 190,
                    204, 228, 40, 2, 33, 93, 132, 244, 177, 45, 216, 102, 85, 127,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq1-s-v3-le.gguf").as_slice(),
            ),
            (
                "gguf-iq1-s",
                false,
                3,
                19,
                [
                    145, 119, 100, 31, 241, 221, 75, 254, 117, 169, 226, 226, 213, 25, 10, 116,
                    246, 46, 97, 13, 142, 67, 247, 251, 86, 242, 107, 250, 245, 9, 225, 83,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq1-s-v3-be.gguf").as_slice(),
            ),
            (
                "gguf-iq1-m",
                true,
                2,
                29,
                [
                    40, 93, 221, 27, 37, 20, 166, 95, 65, 18, 241, 105, 185, 78, 37, 93, 136, 64,
                    2, 111, 24, 230, 232, 156, 64, 93, 2, 194, 168, 34, 171, 184,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq1-m-v2-le.gguf").as_slice(),
            ),
            (
                "gguf-iq1-m",
                true,
                3,
                29,
                [
                    75, 68, 142, 63, 203, 54, 138, 23, 96, 11, 231, 33, 148, 120, 134, 132, 67,
                    201, 78, 12, 175, 48, 64, 92, 92, 62, 0, 27, 176, 129, 254, 245,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq1-m-v3-le.gguf").as_slice(),
            ),
            (
                "gguf-iq1-m",
                false,
                3,
                29,
                [
                    9, 130, 166, 211, 169, 197, 138, 83, 34, 178, 58, 150, 52, 59, 235, 225, 96,
                    72, 189, 120, 113, 35, 155, 136, 151, 49, 176, 238, 211, 239, 97, 205,
                ],
                include_bytes!("../tests/fixtures/indexed-grid/iq1-m-v3-be.gguf").as_slice(),
            ),
        ] {
            let mut original = tenta_model_formats::GgufReadConstruction::holding(
                tenta_model_formats::GgufReadInput::Reader {
                    reader: std::io::Cursor::new(bytes),
                    file_len: bytes.len() as u64,
                },
                tenta_model_formats::GgufLimits::default(),
            );
            let reply = GgufDocument::read(&mut original, None);
            assert!(
                reply.is_ok(),
                "physical GGUF {name}: {reply:?}; original refusal: {:?}",
                original.refusal()
            );
            let read = match original.into_ready() {
                tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
                tenta_model_formats::GgufReadOutcome::Interrupted(original) => {
                    panic!("physical read refused: {:?}", original.refusal())
                }
            };
            let document = read.document();
            assert_eq!(
                <[u8; 32]>::from(<sha2::Sha256 as sha2::Digest>::digest(bytes)),
                expected_sha256
            );
            assert_eq!(document.version(), version);
            assert_eq!(
                document.byte_order(),
                if little {
                    tenta_model_formats::GgufByteOrder::Little
                } else {
                    tenta_model_formats::GgufByteOrder::Big
                }
            );
            assert_eq!(document.file_len(), bytes.len() as u64);
            assert_eq!(document.data_offset(), 64);
            let declared = document.tensors().first().expect("declared tensor");
            assert_eq!(declared.quantization.ggml_type(), ggml_type);
            assert_eq!(declared.dimensions, vec![256]);
            assert_eq!(declared.relative_offset, 0);
            assert_eq!(declared.byte_len, bytes.len() as u64 - 64);
            let source = GgufWeightSource::of(read.document()).expect("source facts");
            let mut encoding = source
                .tensors()
                .first()
                .expect("tensor")
                .source_encoding()
                .clone();
            let before = encoding.clone();
            assert_eq!(before.use_class(), SourceUse::Weight);
            assert_eq!(before.value_identity(), &SourceValueIdentity::SourceOnly);
            let id = tenta_quant::standard_alias(&registry, name).expect("block identity");
            let reference =
                tenta_quant::RegisteredSemanticRef::of(registry.resolve(&id).expect("block body"))
                    .expect("full reference");
            if little {
                for (container, profile) in [("gguf/4", 1), ("gguf/3", 2)] {
                    let mut refused = before.clone();
                    refused.container = container.to_owned();
                    refused.source_schema_profile = profile;
                    let unchanged = refused.clone();
                    assert!(matches!(
                        refused.bind_encoded_storage(&registry, reference.clone()),
                        Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                            "unresolved block source profile"
                        ))
                    ));
                    assert_eq!(refused, unchanged);
                }
                let mut refused = before.clone();
                refused.geometry = SourceStorageGeometry::Blocks {
                    elements: 256,
                    bytes: declared.byte_len + 1,
                };
                let unchanged = refused.clone();
                assert!(matches!(
                    refused.bind_encoded_storage(&registry, reference.clone()),
                    Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "block source geometry"
                    ))
                ));
                assert_eq!(refused, unchanged);
                let body = registry
                    .resolve_block_storage(&reference)
                    .expect("actual grid body");
                let mut codes = body.codes().clone();
                let tenta_quant::BlockCodes::Grid {
                    index_bit_positions,
                    ..
                } = &mut codes
                else {
                    panic!("grid body")
                };
                index_bit_positions
                    .first_mut()
                    .expect("index field")
                    .reverse();
                let changed = tenta_quant::BlockStorageSemantics::validate(
                    tenta_quant::BlockStorageDraft {
                        block_elements: body.block_elements(),
                        block_bytes: body.block_bytes(),
                        wire_order: body.wire_order(),
                        codes,
                        scale_field: body.scale_field().clone(),
                        scale: body.scale().clone(),
                        output: body.output().clone(),
                        reconstruction: body.reconstruction().clone(),
                        roles: body.roles().clone(),
                    },
                    &registry,
                    tenta_quant::BlockProfileLimits::default(),
                )
                .expect("same geometry changed map");
                let entry = tenta_quant::RegisteredSemantic::new(
                    reference.id().clone(),
                    tenta_quant::SemanticBody::BlockStorage(changed),
                );
                let changed = tenta_quant::RegisteredSemanticRef::of(&entry)
                    .expect("different body reference");
                assert_ne!(changed.body_hash(), reference.body_hash());
                let mut refused = before.clone();
                assert!(
                    matches!(refused.bind_encoded_storage(&registry,changed),Err(ModelRuntimeRefusal::Numeric(tenta_quant::NumericError::SemanticBodyConflict {id})) if id.as_ref()==reference.id())
                );
                assert_eq!(refused, before);
                encoding
                    .bind_encoded_storage(&registry, reference.clone())
                    .expect("exact physical binding");
                assert_eq!(encoding.use_class(), before.use_class());
                assert_eq!(
                    encoding.value_identity(),
                    &SourceValueIdentity::EncodedStorage(reference)
                );
            } else {
                assert!(matches!(
                    encoding.bind_encoded_storage(&registry, reference),
                    Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "unresolved block source profile"
                    ))
                ));
                assert_eq!(encoding, before);
            }
        }
    }
}

#[cfg(test)]
mod q1_q2_tq2_source_tests {
    use super::*;

    #[test]
    fn actual_q1_q2_tq2_container_facts_and_exact_storage_binding_are_preserved() {
        let registry = tenta_quant::NumericRegistry::with_standard_formats().expect("registry");
        let mut usage = tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks: 6,
            input_bytes: 204,
            output_elements: 896,
        });
        for (
            name,
            version,
            little,
            ggml_type,
            elements,
            block_bytes,
            expected_hash,
            bytes,
            expected,
        ) in [
            (
                "gguf-q1-0",
                2,
                true,
                41,
                128_usize,
                18_usize,
                [
                    0xca, 0xad, 0x54, 0x3d, 0x78, 0xf4, 0x1c, 0x21, 0xd5, 0xe2, 0x46, 0x25, 0x52,
                    0x3f, 0xb4, 0x0c, 0x4f, 0xcb, 0x63, 0x47, 0xc9, 0x4e, 0x96, 0x53, 0x67, 0x22,
                    0x69, 0x97, 0x7c, 0x25, 0x5f, 0x96,
                ],
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/q1-0-v2-le.gguf").as_slice(),
                include_bytes!("../../quant/tests/fixtures/registered-q1-q2-tq2/q1-0.f32le")
                    .as_slice(),
            ),
            (
                "gguf-q1-0",
                3,
                true,
                41,
                128_usize,
                18_usize,
                [
                    0x99, 0xbd, 0xf8, 0xcb, 0x9e, 0xb0, 0xf5, 0x03, 0x03, 0xef, 0xf4, 0x86, 0x82,
                    0x87, 0x93, 0xdb, 0x52, 0x9d, 0x6f, 0x9d, 0xb2, 0x24, 0x07, 0x1f, 0xcd, 0xa1,
                    0xb1, 0x53, 0x80, 0x85, 0x4f, 0x5a,
                ],
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/q1-0-v3-le.gguf").as_slice(),
                include_bytes!("../../quant/tests/fixtures/registered-q1-q2-tq2/q1-0.f32le")
                    .as_slice(),
            ),
            (
                "gguf-q1-0",
                3,
                false,
                41,
                128_usize,
                18_usize,
                [
                    0xf3, 0x21, 0x82, 0x0a, 0x4e, 0x15, 0x9b, 0x6b, 0x61, 0x89, 0xa6, 0xca, 0xf5,
                    0x00, 0x65, 0x23, 0x89, 0x9c, 0x41, 0x6f, 0x05, 0xc3, 0x01, 0x16, 0xd3, 0x58,
                    0xda, 0x38, 0xac, 0xb3, 0x3e, 0x16,
                ],
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/q1-0-v3-be.gguf").as_slice(),
                include_bytes!("../../quant/tests/fixtures/registered-q1-q2-tq2/q1-0.f32le")
                    .as_slice(),
            ),
            (
                "gguf-q2-0",
                2,
                true,
                42,
                64_usize,
                18_usize,
                [
                    0x08, 0xd2, 0x1c, 0x1c, 0xac, 0x20, 0xf3, 0x2e, 0x13, 0xc5, 0xc6, 0x26, 0x17,
                    0x90, 0x6b, 0x40, 0x38, 0x18, 0xe0, 0xd6, 0x31, 0x6f, 0xe3, 0x7b, 0x99, 0x46,
                    0x90, 0x74, 0xdc, 0x02, 0x16, 0x25,
                ],
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/q2-0-v2-le.gguf").as_slice(),
                include_bytes!("../../quant/tests/fixtures/registered-q1-q2-tq2/q2-0.f32le")
                    .as_slice(),
            ),
            (
                "gguf-q2-0",
                3,
                true,
                42,
                64_usize,
                18_usize,
                [
                    0x49, 0xe8, 0x44, 0xe5, 0xb0, 0x83, 0x9a, 0xee, 0xcc, 0xed, 0x44, 0xa2, 0x4e,
                    0x8e, 0x5b, 0x10, 0x00, 0xc1, 0xe4, 0xcb, 0x37, 0x52, 0x53, 0xf5, 0xf1, 0xee,
                    0x86, 0xe7, 0x56, 0x13, 0xdf, 0xf7,
                ],
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/q2-0-v3-le.gguf").as_slice(),
                include_bytes!("../../quant/tests/fixtures/registered-q1-q2-tq2/q2-0.f32le")
                    .as_slice(),
            ),
            (
                "gguf-q2-0",
                3,
                false,
                42,
                64_usize,
                18_usize,
                [
                    0xae, 0xb6, 0x93, 0xa7, 0x74, 0xb6, 0x61, 0xac, 0xea, 0x28, 0xb6, 0x6d, 0xcb,
                    0xea, 0xd0, 0x1d, 0xac, 0x5c, 0x6e, 0x8e, 0x80, 0x39, 0xf5, 0x2b, 0x3e, 0xc7,
                    0x60, 0xa3, 0x4e, 0x03, 0x44, 0x8a,
                ],
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/q2-0-v3-be.gguf").as_slice(),
                include_bytes!("../../quant/tests/fixtures/registered-q1-q2-tq2/q2-0.f32le")
                    .as_slice(),
            ),
            (
                "gguf-tq2-0",
                2,
                true,
                35,
                256_usize,
                66_usize,
                [
                    0x80, 0xac, 0xa0, 0xc3, 0xd7, 0xe3, 0x66, 0x65, 0x96, 0x35, 0x11, 0xca, 0xeb,
                    0x0c, 0x62, 0x3d, 0xa0, 0xe6, 0x35, 0x5d, 0xaf, 0x25, 0xc6, 0x09, 0x41, 0x71,
                    0x2f, 0xf1, 0xea, 0x73, 0x54, 0x15,
                ],
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/tq2-0-v2-le.gguf")
                    .as_slice(),
                include_bytes!("../../quant/tests/fixtures/registered-q1-q2-tq2/tq2-0.f32le")
                    .as_slice(),
            ),
            (
                "gguf-tq2-0",
                3,
                true,
                35,
                256_usize,
                66_usize,
                [
                    0xcf, 0x4a, 0xca, 0x62, 0xc9, 0xaa, 0x29, 0x25, 0x57, 0x16, 0x1e, 0x0a, 0x5d,
                    0x3e, 0x89, 0x54, 0xda, 0x91, 0x30, 0x03, 0xf6, 0xd6, 0x74, 0x89, 0x40, 0x94,
                    0x71, 0xe6, 0x51, 0x07, 0x31, 0x21,
                ],
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/tq2-0-v3-le.gguf")
                    .as_slice(),
                include_bytes!("../../quant/tests/fixtures/registered-q1-q2-tq2/tq2-0.f32le")
                    .as_slice(),
            ),
            (
                "gguf-tq2-0",
                3,
                false,
                35,
                256_usize,
                66_usize,
                [
                    0x7e, 0x08, 0x4e, 0xc0, 0xdf, 0x22, 0x07, 0xde, 0x03, 0xdc, 0xa9, 0xfe, 0x53,
                    0x41, 0x7b, 0x3b, 0xa5, 0x47, 0x70, 0x8d, 0xf8, 0xde, 0x55, 0xb7, 0x9e, 0xd8,
                    0x49, 0xf8, 0x2a, 0x10, 0x59, 0xa5,
                ],
                include_bytes!("../tests/fixtures/registered-q1-q2-tq2/tq2-0-v3-be.gguf")
                    .as_slice(),
                include_bytes!("../../quant/tests/fixtures/registered-q1-q2-tq2/tq2-0.f32le")
                    .as_slice(),
            ),
        ] {
            assert_eq!(&bytes[..4], b"GGUF");
            let mut original = tenta_model_formats::GgufReadConstruction::holding(
                tenta_model_formats::GgufReadInput::Reader {
                    reader: std::io::Cursor::new(bytes),
                    file_len: bytes.len() as u64,
                },
                tenta_model_formats::GgufLimits::default(),
            );
            GgufDocument::read(&mut original, None).expect("actual physical GGUF grammar");
            let read = match original.into_ready() {
                tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
                tenta_model_formats::GgufReadOutcome::Interrupted(original) => {
                    panic!("physical GGUF refusal: {:?}", original.refusal())
                }
            };
            let document = read.document();
            assert_eq!(
                <[u8; 32]>::from(<sha2::Sha256 as sha2::Digest>::digest(bytes)),
                expected_hash
            );
            assert_eq!(document.version(), version);
            assert_eq!(
                document.byte_order(),
                if little {
                    tenta_model_formats::GgufByteOrder::Little
                } else {
                    tenta_model_formats::GgufByteOrder::Big
                }
            );
            assert_eq!(document.file_len(), bytes.len() as u64);
            assert_eq!(document.data_offset(), 64);
            let declared = document
                .tensors()
                .first()
                .expect("declared physical tensor");
            assert_eq!(declared.quantization.ggml_type(), ggml_type);
            assert_eq!(declared.dimensions, vec![elements as u64]);
            assert_eq!(declared.relative_offset, 0);
            assert_eq!(declared.byte_len, block_bytes as u64);
            let source = GgufWeightSource::of(document).expect("source facts");
            assert_eq!(source.artifact_hash().digest(), &document.digest());
            let tensor = source.tensors().first().expect("actual source tensor");
            assert_eq!(tensor.dimensions(), &[elements as u64]);
            assert_eq!(
                tensor.payload(),
                &SourcePayload::Blocks {
                    range: SourceRange {
                        artifact: 0,
                        offset: 64,
                        length: block_bytes as u64
                    },
                    block_elements: elements as u64,
                    block_bytes: block_bytes as u64,
                    logical_axis: 0,
                    row_elements: elements as u64,
                    row_bytes: block_bytes as u64,
                }
            );
            let mut encoding = tensor.source_encoding().clone();
            let before = encoding.clone();
            assert_eq!(
                encoding.container(),
                if version == 2 { "gguf/2" } else { "gguf/3" }
            );
            assert_eq!(encoding.source_schema_profile(), 1);
            assert_eq!(encoding.use_class(), SourceUse::Weight);
            assert_eq!(encoding.value_identity(), &SourceValueIdentity::SourceOnly);
            assert_eq!(
                encoding.geometry(),
                SourceStorageGeometry::Blocks {
                    elements: elements as u64,
                    bytes: block_bytes as u64
                }
            );
            let id = tenta_quant::standard_alias(&registry, name).expect("original body identity");
            let storage = tenta_quant::RegisteredSemanticRef::of(
                registry.resolve(&id).expect("original producer body"),
            )
            .expect("full storage reference");
            let mut untouched = vec![0xdead_beef; elements];
            let before_budget = usage;
            if little {
                let mut wrong_profile = encoding.clone();
                wrong_profile.source_schema_profile = 2;
                let prior = wrong_profile.clone();
                assert!(matches!(
                    wrong_profile.bind_encoded_storage(&registry, storage.clone()),
                    Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "unresolved block source profile"
                    ))
                ));
                assert_eq!(wrong_profile, prior);
                let mut wrong_geometry = encoding.clone();
                wrong_geometry.geometry = SourceStorageGeometry::Blocks {
                    elements: elements as u64 + 1,
                    bytes: block_bytes as u64,
                };
                let prior = wrong_geometry.clone();
                assert!(matches!(
                    wrong_geometry.bind_encoded_storage(&registry, storage.clone()),
                    Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "block source geometry"
                    ))
                ));
                assert_eq!(wrong_geometry, prior);
                let fp16_id =
                    tenta_quant::standard_alias(&registry, "fp16").expect("other identity");
                let fp16 = tenta_quant::RegisteredSemanticRef::of(
                    registry.resolve(&fp16_id).expect("other real body"),
                )
                .expect("other full reference");
                let mut wrong_identity = encoding.clone();
                assert!(matches!(
                    wrong_identity.bind_encoded_storage(&registry, fp16),
                    Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "block source identity"
                    ))
                ));
                assert_eq!(wrong_identity, before);
                encoding
                    .bind_encoded_storage(&registry, storage.clone())
                    .expect("exact source binding");
                assert_eq!(encoding.use_class(), before.use_class());
                assert_eq!(
                    encoding.value_identity(),
                    &SourceValueIdentity::EncodedStorage(storage)
                );
                encoding
                    .decode_block(&registry, bytes, 64, &mut untouched, &mut usage)
                    .expect("actual physical source payload");
                for (actual, expected) in untouched
                    .iter()
                    .zip(expected[..elements * 4].as_chunks::<4>().0.iter())
                {
                    assert_eq!(*actual, u32::from_le_bytes(*expected), "{name}");
                }
            } else {
                assert!(matches!(
                    encoding.bind_encoded_storage(&registry, storage),
                    Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "unresolved block source profile"
                    ))
                ));
                assert_eq!(encoding, before);
                assert!(matches!(
                    encoding.decode_block(&registry, bytes, 64, &mut untouched, &mut usage),
                    Err(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "unresolved block value"
                    ))
                ));
                assert_eq!(usage, before_budget);
                assert!(untouched.iter().all(|word| *word == 0xdead_beef));
            }
        }
        assert_eq!(
            (usage.blocks(), usage.input_bytes(), usage.output_elements()),
            (6, 204, 896)
        );
    }
}

#[cfg(test)]
mod constant_tq1_source_tests {
    use super::*;
    #[test]
    fn real_nonuniform_tq1_sources_preserve_facts_full_body_and_atomic_binding() {
        let registry = tenta_quant::NumericRegistry::with_standard_formats().expect("registry");
        let id = tenta_quant::standard_alias(&registry, "gguf-tq1-0").expect("identity");
        let storage = tenta_quant::RegisteredSemanticRef::of(registry.resolve(&id).expect("body"))
            .expect("fullref");
        type SourceCase = (u32, bool, [u8; 32], &'static [u8], &'static [u8]);
        let cases:&[SourceCase]=&[
            (2, true, [227,23,129,110,141,30,185,60,234,39,137,15,117,235,204,191,155,99,94,31,112,41,135,100,18,6,185,82,41,114,46,138], include_bytes!("../tests/fixtures/constant-tq1/containers/tq1-v2-little.gguf").as_slice(), include_bytes!("../../quant/tests/fixtures/constant-tq1/physical/tq1-byte-255.f32le").as_slice()),
            (3, true, [39,81,219,183,160,29,180,102,244,56,153,211,233,184,141,33,221,177,249,83,129,152,79,252,178,122,222,63,178,94,61,89], include_bytes!("../tests/fixtures/constant-tq1/containers/tq1-v3-little.gguf").as_slice(), include_bytes!("../../quant/tests/fixtures/constant-tq1/physical/tq1-byte-255.f32le").as_slice()),
            (3, false, [93,197,143,149,114,189,141,132,175,57,8,80,227,93,161,70,120,165,110,233,238,237,180,31,158,15,187,207,141,229,100,214], include_bytes!("../tests/fixtures/constant-tq1/containers/tq1-v3-big.gguf").as_slice(), include_bytes!("../../quant/tests/fixtures/constant-tq1/physical/tq1-byte-255.f32le").as_slice()),
            (2, true, [97,210,101,59,144,83,99,140,134,96,47,163,146,172,238,16,10,37,67,51,20,58,32,28,246,157,198,82,220,239,129,110], include_bytes!("../tests/fixtures/constant-tq1/nonuniform-containers/ramp-v2-little.gguf").as_slice(), include_bytes!("../../quant/tests/fixtures/constant-tq1/nonuniform/ramp.f32le").as_slice()),
            (3, true, [126,200,206,118,31,151,151,26,192,123,255,161,20,246,2,32,148,90,123,60,149,196,211,152,78,164,197,169,166,11,255,100], include_bytes!("../tests/fixtures/constant-tq1/nonuniform-containers/ramp-v3-little.gguf").as_slice(), include_bytes!("../../quant/tests/fixtures/constant-tq1/nonuniform/ramp.f32le").as_slice()),
            (3, false, [114,30,178,102,237,57,87,26,113,79,80,85,94,79,254,40,210,139,239,240,70,24,24,97,97,179,188,120,213,88,193,161], include_bytes!("../tests/fixtures/constant-tq1/nonuniform-containers/ramp-v3-big.gguf").as_slice(), include_bytes!("../../quant/tests/fixtures/constant-tq1/nonuniform/ramp.f32le").as_slice()),
            (2, true, [218,177,105,49,69,194,67,46,212,190,13,15,121,168,214,20,90,133,213,176,128,45,48,207,237,39,110,194,121,193,215,163], include_bytes!("../tests/fixtures/constant-tq1/nonuniform-containers/pseudopattern-v2-little.gguf").as_slice(), include_bytes!("../../quant/tests/fixtures/constant-tq1/nonuniform/pseudopattern.f32le").as_slice()),
            (3, true, [126,78,116,130,25,56,245,117,206,158,7,45,168,171,174,142,181,86,220,23,175,17,86,221,171,164,50,167,101,140,249,133], include_bytes!("../tests/fixtures/constant-tq1/nonuniform-containers/pseudopattern-v3-little.gguf").as_slice(), include_bytes!("../../quant/tests/fixtures/constant-tq1/nonuniform/pseudopattern.f32le").as_slice()),
            (3, false, [110,55,236,177,24,155,210,43,69,223,118,199,177,160,219,188,218,232,37,244,52,49,89,100,109,237,183,240,201,190,118,0], include_bytes!("../tests/fixtures/constant-tq1/nonuniform-containers/pseudopattern-v3-big.gguf").as_slice(), include_bytes!("../../quant/tests/fixtures/constant-tq1/nonuniform/pseudopattern.f32le").as_slice()),
        ];
        let mut usage = tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks: 6,
            input_bytes: 6 * 54,
            output_elements: 6 * 256,
        });
        for (version, little, sha, bytes, expected) in cases {
            let mut original = tenta_model_formats::GgufReadConstruction::holding(
                tenta_model_formats::GgufReadInput::Reader {
                    reader: std::io::Cursor::new(*bytes),
                    file_len: bytes.len() as u64,
                },
                tenta_model_formats::GgufLimits::default(),
            );
            let reply = GgufDocument::read(&mut original, None);
            assert!(
                reply.is_ok(),
                "original source refusal: {:?}",
                original.refusal()
            );
            let read = match original.into_ready() {
                tenta_model_formats::GgufReadOutcome::Ready(value) => value,
                other => panic!("original outcome refusal: {:?}", other.refusal()),
            };
            let document = read.document();
            assert_eq!(
                <[u8; 32]>::from(<sha2::Sha256 as sha2::Digest>::digest(&bytes[..])),
                *sha
            );
            assert_eq!(document.version(), *version);
            assert_eq!(document.file_len(), bytes.len() as u64);
            assert_eq!(document.data_offset(), 64);
            assert_eq!(
                document.byte_order(),
                if *little {
                    tenta_model_formats::GgufByteOrder::Little
                } else {
                    tenta_model_formats::GgufByteOrder::Big
                }
            );
            let declared = &document.tensors()[0];
            assert_eq!(declared.quantization.ggml_type(), 34);
            assert_eq!(declared.dimensions, vec![256]);
            assert_eq!(declared.byte_len, 54);
            let source = GgufWeightSource::of(document).expect("source facts");
            let mut encoding = source.tensors()[0].source_encoding().clone();
            let before = encoding.clone();
            assert_eq!(encoding.use_class(), SourceUse::Weight);
            assert_eq!(encoding.value_identity(), &SourceValueIdentity::SourceOnly);
            if !*little {
                assert!(
                    encoding
                        .bind_encoded_storage(&registry, storage.clone())
                        .is_err()
                );
                assert_eq!(encoding, before);
                continue;
            }
            for profile in [0, 2] {
                let mut bad = before.clone();
                bad.source_schema_profile = profile;
                let unchanged = bad.clone();
                assert!(
                    bad.bind_encoded_storage(&registry, storage.clone())
                        .is_err()
                );
                assert_eq!(bad, unchanged);
            }
            let mut bad = before.clone();
            bad.geometry = SourceStorageGeometry::Blocks {
                elements: 256,
                bytes: 55,
            };
            let unchanged = bad.clone();
            assert!(
                bad.bind_encoded_storage(&registry, storage.clone())
                    .is_err()
            );
            assert_eq!(bad, unchanged);
            let wrong = tenta_quant::RegisteredSemanticRef::of(
                registry
                    .resolve(
                        &tenta_quant::standard_alias(&registry, "gguf-iq2-xxs").expect("wrongid"),
                    )
                    .expect("wrong body"),
            )
            .expect("wrongref");
            let mut bad = before.clone();
            assert!(bad.bind_encoded_storage(&registry, wrong).is_err());
            assert_eq!(bad, before);
            let originalbody = registry.resolve_block_storage(&storage).expect("body");
            let mut reconstruction = originalbody.reconstruction().clone();
            let tenta_quant::BlockReconstruction::ExactF16Grid { multiplier, .. } =
                &mut reconstruction
            else {
                panic!("grid body")
            };
            *multiplier = tenta_quant::BlockGridMultiplier::Constant { value: 0 };
            let changed = tenta_quant::BlockStorageSemantics::validate(
                tenta_quant::BlockStorageDraft {
                    block_elements: originalbody.block_elements(),
                    block_bytes: originalbody.block_bytes(),
                    wire_order: originalbody.wire_order(),
                    codes: originalbody.codes().clone(),
                    scale_field: originalbody.scale_field().clone(),
                    scale: originalbody.scale().clone(),
                    output: originalbody.output().clone(),
                    reconstruction,
                    roles: originalbody.roles().clone(),
                },
                &registry,
                tenta_quant::BlockProfileLimits::default(),
            )
            .expect("valid changed body");
            let changed = tenta_quant::RegisteredSemantic::new(
                storage.id().clone(),
                tenta_quant::SemanticBody::BlockStorage(changed),
            );
            let changed =
                tenta_quant::RegisteredSemanticRef::of(&changed).expect("actual changed fullref");
            let mut bad = before.clone();
            assert!(bad.bind_encoded_storage(&registry, changed).is_err());
            assert_eq!(bad, before);
            encoding
                .bind_encoded_storage(&registry, storage.clone())
                .expect("exact source");
            assert_eq!(encoding.use_class(), before.use_class());
            assert_eq!(
                encoding.value_identity(),
                &SourceValueIdentity::EncodedStorage(storage.clone())
            );
            let mut out = [0; 256];
            encoding
                .decode_block(&registry, bytes, 64, &mut out, &mut usage)
                .expect("actual payload");
            for (actual, word) in out.iter().zip(expected.as_chunks::<4>().0.iter()) {
                assert_eq!(*actual, u32::from_le_bytes(*word));
            }
        }
        assert_eq!(usage.blocks(), 6);
        assert_eq!(usage.input_bytes(), 324);
        assert_eq!(usage.output_elements(), 1536);
    }
}

#[cfg(test)]
mod f32_lookup_source_tests {
    use super::*;
    #[test]
    fn eight_real_lookup_sources_preserve_all_facts_and_bind_only_exact_little_endian_bodies() {
        let registry = tenta_quant::NumericRegistry::with_standard_formats().expect("registry");
        type Case = (
            &'static str,
            u32,
            bool,
            u32,
            u64,
            u64,
            [u8; 32],
            &'static [u8],
            &'static [u8],
        );
        let cases: &[Case] = &[
            (
                "gguf-mxfp4",
                2,
                true,
                39,
                32,
                17,
                [
                    90, 232, 249, 209, 21, 10, 249, 211, 108, 74, 246, 108, 37, 77, 0, 29, 1, 143,
                    60, 213, 92, 30, 208, 58, 202, 39, 177, 183, 68, 179, 7, 160,
                ],
                include_bytes!("../tests/fixtures/f32-lookup/containers/mxfp4-v2-le.gguf")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/containers/mxfp4.f32le").as_slice(),
            ),
            (
                "gguf-mxfp4",
                3,
                true,
                39,
                32,
                17,
                [
                    163, 47, 226, 47, 32, 255, 186, 211, 230, 113, 28, 74, 99, 134, 181, 229, 243,
                    87, 15, 124, 11, 200, 98, 181, 5, 174, 254, 94, 12, 7, 216, 9,
                ],
                include_bytes!("../tests/fixtures/f32-lookup/containers/mxfp4-v3-le.gguf")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/containers/mxfp4.f32le").as_slice(),
            ),
            (
                "gguf-mxfp4",
                2,
                false,
                39,
                32,
                17,
                [
                    189, 131, 94, 47, 68, 81, 253, 212, 114, 10, 123, 234, 224, 17, 33, 38, 133,
                    51, 84, 213, 115, 178, 121, 21, 188, 181, 145, 209, 71, 195, 106, 241,
                ],
                include_bytes!("../tests/fixtures/f32-lookup/containers/mxfp4-v2-be.gguf")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/containers/mxfp4.f32le").as_slice(),
            ),
            (
                "gguf-mxfp4",
                3,
                false,
                39,
                32,
                17,
                [
                    107, 51, 40, 109, 58, 1, 235, 231, 129, 83, 116, 86, 61, 18, 228, 153, 153, 6,
                    14, 3, 236, 164, 147, 13, 192, 205, 86, 162, 126, 11, 72, 80,
                ],
                include_bytes!("../tests/fixtures/f32-lookup/containers/mxfp4-v3-be.gguf")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/containers/mxfp4.f32le").as_slice(),
            ),
            (
                "gguf-nvfp4",
                2,
                true,
                40,
                64,
                36,
                [
                    58, 150, 253, 149, 126, 62, 39, 14, 11, 115, 7, 225, 134, 69, 142, 161, 58,
                    175, 81, 107, 175, 98, 155, 206, 52, 147, 162, 231, 102, 90, 96, 101,
                ],
                include_bytes!("../tests/fixtures/f32-lookup/containers/nvfp4-v2-le.gguf")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/containers/nvfp4.f32le").as_slice(),
            ),
            (
                "gguf-nvfp4",
                3,
                true,
                40,
                64,
                36,
                [
                    109, 64, 187, 150, 72, 50, 138, 112, 206, 199, 137, 78, 51, 97, 112, 189, 233,
                    66, 251, 194, 86, 73, 84, 206, 209, 27, 182, 129, 26, 49, 211, 248,
                ],
                include_bytes!("../tests/fixtures/f32-lookup/containers/nvfp4-v3-le.gguf")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/containers/nvfp4.f32le").as_slice(),
            ),
            (
                "gguf-nvfp4",
                2,
                false,
                40,
                64,
                36,
                [
                    18, 252, 32, 77, 132, 252, 118, 227, 68, 219, 209, 37, 253, 100, 135, 223, 136,
                    127, 234, 21, 170, 148, 194, 134, 119, 73, 237, 210, 12, 153, 43, 158,
                ],
                include_bytes!("../tests/fixtures/f32-lookup/containers/nvfp4-v2-be.gguf")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/containers/nvfp4.f32le").as_slice(),
            ),
            (
                "gguf-nvfp4",
                3,
                false,
                40,
                64,
                36,
                [
                    40, 249, 49, 15, 176, 184, 188, 142, 158, 60, 87, 156, 11, 230, 195, 114, 99,
                    139, 25, 165, 196, 83, 42, 207, 112, 209, 219, 244, 122, 165, 179, 249,
                ],
                include_bytes!("../tests/fixtures/f32-lookup/containers/nvfp4-v3-be.gguf")
                    .as_slice(),
                include_bytes!("../tests/fixtures/f32-lookup/containers/nvfp4.f32le").as_slice(),
            ),
        ];
        let mut usage = tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks: 4,
            input_bytes: 106,
            output_elements: 192,
        });
        for (name, version, little, wire_type, elements, length, sha, bytes, expected) in cases {
            let storage = tenta_quant::RegisteredSemanticRef::of(
                registry
                    .resolve(&tenta_quant::standard_alias(&registry, name).expect("ID"))
                    .expect("body"),
            )
            .expect("fullref");
            let mut construction = tenta_model_formats::GgufReadConstruction::holding(
                tenta_model_formats::GgufReadInput::Reader {
                    reader: std::io::Cursor::new(*bytes),
                    file_len: bytes.len() as u64,
                },
                tenta_model_formats::GgufLimits::default(),
            );
            let before_usage = (usage.blocks(), usage.input_bytes(), usage.output_elements());
            let reply = GgufDocument::read(&mut construction, None);
            if *version == 2 && !little {
                assert_eq!(&bytes[..4], b"GGUF");
                assert_eq!(&bytes[4..8], &[0, 0, 0, 2]);
                assert!(reply.is_err());
                assert!(!construction.is_complete());
                let raw = match construction.refusal() {
                    Some(tenta_model_formats::GgufRefusalView::Format(cause)) => cause,
                    other => panic!("version2 Big refusal: {other:?}"),
                };
                assert!(matches!(
                    raw,
                    tenta_model_formats::GgufError::UnsupportedVersionByteOrder(2)
                ));
                let first = std::ptr::from_ref(raw);
                assert!(GgufDocument::read(&mut construction, None).is_err());
                let raw = match construction.refusal() {
                    Some(tenta_model_formats::GgufRefusalView::Format(cause)) => cause,
                    other => panic!("retained version2 Big refusal: {other:?}"),
                };
                assert_eq!(std::ptr::from_ref(raw), first);
                assert_eq!(
                    (usage.blocks(), usage.input_bytes(), usage.output_elements()),
                    before_usage
                );
                let outcome = construction.into_ready();
                assert!(matches!(
                    outcome.refusal(),
                    Some(tenta_model_formats::GgufRefusalView::Format(
                        tenta_model_formats::GgufError::UnsupportedVersionByteOrder(2)
                    ))
                ));
                continue;
            }
            assert!(
                reply.is_ok(),
                "actual source refusal: {:?}",
                construction.refusal()
            );
            let ready = match construction.into_ready() {
                tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
                other => panic!("source refusal: {:?}", other.refusal()),
            };
            let document = ready.document();
            assert_eq!(&bytes[..4], b"GGUF");
            assert_eq!(
                <[u8; 32]>::from(<sha2::Sha256 as sha2::Digest>::digest(&bytes[..])),
                *sha
            );
            assert_eq!(document.version(), *version);
            assert_eq!(document.data_offset(), 64);
            assert_eq!(document.file_len(), bytes.len() as u64);
            assert_eq!(
                document.byte_order(),
                if *little {
                    tenta_model_formats::GgufByteOrder::Little
                } else {
                    tenta_model_formats::GgufByteOrder::Big
                }
            );
            assert_eq!(document.tensors()[0].quantization.ggml_type(), *wire_type);
            assert_eq!(document.tensors()[0].dimensions, vec![*elements]);
            assert_eq!(document.tensors()[0].byte_len, *length);
            let source = GgufWeightSource::of(document).expect("source facts");
            let mut encoding = source.tensors()[0].source_encoding().clone();
            let before = encoding.clone();
            assert_eq!(encoding.use_class(), SourceUse::Weight);
            assert_eq!(encoding.value_identity(), &SourceValueIdentity::SourceOnly);
            if !little {
                assert_eq!(
                    encoding.bind_encoded_storage(&registry, storage).err(),
                    Some(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "unresolved block source profile"
                    ))
                );
                assert_eq!(encoding, before);
                continue;
            }
            for profile in [0, 2] {
                let mut bad = before.clone();
                bad.source_schema_profile = profile;
                let unchanged = bad.clone();
                assert_eq!(
                    bad.bind_encoded_storage(&registry, storage.clone()).err(),
                    Some(ModelRuntimeRefusal::SourceGeometryInvalid(
                        "unresolved block source profile"
                    ))
                );
                assert_eq!(bad, unchanged);
            }
            let mut bad = before.clone();
            bad.geometry = SourceStorageGeometry::Blocks {
                elements: *elements,
                bytes: length + 1,
            };
            let unchanged = bad.clone();
            assert!(
                bad.bind_encoded_storage(&registry, storage.clone())
                    .is_err()
            );
            assert_eq!(bad, unchanged);
            let body = registry.resolve_block_storage(&storage).expect("body");
            let mut scale_field = body.scale_field().clone();
            let tenta_quant::BlockScaleField::LookupF32 {
                forbidden_indices, ..
            } = &mut scale_field
            else {
                panic!("scale lookup")
            };
            forbidden_indices[0] ^= 1;
            let changed = tenta_quant::BlockStorageSemantics::validate(
                tenta_quant::BlockStorageDraft {
                    block_elements: body.block_elements(),
                    block_bytes: body.block_bytes(),
                    codes: body.codes().clone(),
                    scale_field,
                    scale: body.scale().clone(),
                    output: body.output().clone(),
                    reconstruction: body.reconstruction().clone(),
                    wire_order: body.wire_order(),
                    roles: body.roles().clone(),
                },
                &registry,
                tenta_quant::BlockProfileLimits::default(),
            )
            .expect("valid different bitmap body");
            let changed = tenta_quant::RegisteredSemantic::new(
                storage.id().clone(),
                tenta_quant::SemanticBody::BlockStorage(changed),
            );
            let changed =
                tenta_quant::RegisteredSemanticRef::of(&changed).expect("real changed fullref");
            let mut bad = before.clone();
            assert_eq!(
                bad.bind_encoded_storage(&registry, changed).err(),
                Some(ModelRuntimeRefusal::Numeric(
                    tenta_quant::NumericError::SemanticBodyConflict {
                        id: Box::new(storage.id().clone())
                    }
                ))
            );
            assert_eq!(bad, before);
            encoding
                .bind_encoded_storage(&registry, storage.clone())
                .expect("exact source");
            assert_eq!(encoding.use_class(), before.use_class());
            assert_eq!(
                encoding.value_identity(),
                &SourceValueIdentity::EncodedStorage(storage)
            );
            let mut output = vec![0xdead_beef; *elements as usize];
            encoding
                .decode_block(&registry, bytes, 64, &mut output, &mut usage)
                .expect("actual parsed payload");
            for (actual, word) in output.iter().zip(expected.as_chunks::<4>().0.iter()) {
                assert_eq!(*actual, u32::from_le_bytes(*word));
            }
        }
        assert_eq!(
            (usage.blocks(), usage.input_bytes(), usage.output_elements()),
            (4, 106, 192)
        );
    }
}

#[cfg(test)]
mod complete_empty_geometry_tests {
    use super::*;
    #[test]
    fn common_source_zero_volume_precedes_checked_nonempty_multiplication() {
        for order in [
            TensorDimensionOrder::OutermostFirst,
            TensorDimensionOrder::InnermostFirst,
        ] {
            for dimensions in [
                vec![],
                vec![0, u64::MAX],
                vec![u64::MAX, 2, 0],
                vec![u64::MAX, 2, 1, 0],
                vec![u64::MAX, 2],
            ] {
                for encoding in [
                    SourceEncoding::gguf(
                        tenta_model_formats::QuantizationType::F32,
                        3,
                        tenta_model_formats::GgufByteOrder::Little,
                    )
                    .expect("GGUF source"),
                    SourceEncoding::safetensors(SafetensorsDtype::F32),
                    SourceEncoding::onnx(
                        tenta_model_formats::onnx::dtype_from_name("FLOAT")
                            .expect("original ONNX dtype"),
                        13,
                        SourceUse::Constant,
                    )
                    .expect("ONNX source"),
                ] {
                    let range = SourceRange {
                        artifact: 0,
                        offset: 0,
                        length: if dimensions.is_empty() { 4 } else { 0 },
                    };
                    let payload = SourcePayload::contiguous(&encoding, &dimensions, order, range)
                        .expect("source payload");
                    let source = SourceTensorDescriptor::new(
                        "w".into(),
                        dimensions.clone(),
                        order,
                        encoding,
                        payload,
                        Vec::new(),
                    );
                    if dimensions.contains(&0) {
                        assert_eq!(source.elements().expect("zero volume"), 0);
                        assert!(matches!(source.payload(), SourcePayload::Empty));
                    } else if dimensions.is_empty() {
                        assert_eq!(source.elements().expect("scalar"), 1);
                    } else {
                        assert!(matches!(
                            source.elements(),
                            Err(ModelRuntimeRefusal::ArithmeticOverflow {
                                site: ModelArithmeticSite::TensorElementCount
                            })
                        ));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod complete_empty_gguf_source_tests {
    use super::*;
    use tenta_model_formats::{GgufLimits, GgufReadConstruction, GgufReadInput};
    #[test]
    fn frozen_literals_map_from_same_owned_document_to_source_geometry() {
        let table =
            include_str!("../../model-formats/tests/fixtures/gguf-complete-empty/expectations.tsv");
        let registry =
            tenta_quant::NumericRegistry::with_standard_formats().expect("original registry");
        let mut budget = tenta_quant::ScalarDecodeBudget::new(tenta_quant::ScalarDecodeLimits {
            elements: 24,
            input_bytes: 93,
        });
        for line in table.lines() {
            let fields: Vec<_> = line.split('\t').collect();
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../model-formats/tests/fixtures/gguf-complete-empty")
                .join(fields[0]);
            let bytes = std::fs::read(path).expect("frozen source bytes");
            let mut original = GgufReadConstruction::holding(
                GgufReadInput::Reader {
                    file_len: bytes.len() as u64,
                    reader: std::io::Cursor::new(bytes.clone()),
                },
                GgufLimits::default(),
            );
            GgufDocument::read(&mut original, None).expect("literal accepted");
            let document = original.document().expect("same retained document");
            let source = GgufWeightSource::of(document).expect("original source conversion");
            let tensor = &source.tensors()[0];
            let empty = fields[4] == "0";
            assert_eq!(
                tensor.elements().expect("exact source geometry"),
                if empty { 0 } else { 1 }
            );
            assert_eq!(
                tensor.dimension_order(),
                TensorDimensionOrder::InnermostFirst
            );
            assert_eq!(tensor.dimensions(), document.tensors()[0].dimensions);
            assert_eq!(matches!(tensor.payload(), SourcePayload::Empty), empty);
            assert_eq!(
                tensor.source_encoding().use_class(),
                if matches!(document.tensors()[0].quantization.ggml_type(), 9 | 15) {
                    SourceUse::Intermediate
                } else {
                    SourceUse::Weight
                }
            );
            if !empty {
                let kind = document.tensors()[0].quantization.ggml_type();
                let (alias, is_float) = match kind {
                    0 => ("fp32", true),
                    1 => ("fp16", true),
                    24 => ("int8", false),
                    25 => ("int16", false),
                    26 => ("int32", false),
                    27 => ("int64", false),
                    28 => ("fp64", true),
                    30 => ("bf16", true),
                    _ => panic!("literal scalar kind"),
                };
                let id =
                    tenta_quant::standard_alias(&registry, alias).expect("same original identity");
                let reference = tenta_quant::RegisteredSemanticRef::of(
                    registry.resolve(&id).expect("complete body"),
                )
                .expect("full original reference");
                let element = if is_float {
                    tenta_quant::ElementType::Float(tenta_quant::FloatType::new(id))
                } else {
                    tenta_quant::ElementType::Integer(tenta_quant::IntegerType::new(id))
                };
                let mut encoding = tensor.source_encoding().clone();
                encoding
                    .bind_scalar(&registry, element, Some(reference.clone()))
                    .expect("exact scalar association");
                let extracted = encoding
                    .decode_scalar(&registry, &bytes, document.data_offset(), &mut budget)
                    .expect("same-document scalar extraction");
                assert_eq!(extracted.storage(), Some(&reference));
                let length = document.tensors()[0].byte_len;
                let body = &bytes
                    [document.data_offset() as usize..(document.data_offset() + length) as usize];
                let raw = if document.byte_order() == tenta_model_formats::GgufByteOrder::Little {
                    body.iter()
                        .enumerate()
                        .fold(0u64, |n, (i, b)| n | (u64::from(*b) << (8 * i)))
                } else {
                    body.iter().fold(0u64, |n, b| (n << 8) | u64::from(*b))
                };
                assert_eq!(
                    extracted.bits(),
                    if is_float {
                        tenta_quant::ScalarBits::Float {
                            bits: (length * 8) as u8,
                            raw,
                        }
                    } else {
                        tenta_quant::ScalarBits::SignedInteger {
                            bits: (length * 8) as u8,
                            raw,
                        }
                    }
                );
                assert!(
                    matches!(tensor.payload(),SourcePayload::Dense {range,..} if range.offset==document.data_offset() && range.length==document.tensors()[0].byte_len)
                );
            }
        }
        assert_eq!((budget.elements(), budget.input_bytes()), (24, 93));
    }
}

#[cfg(test)]
mod original_onnx_ir14_source_tests {
    use super::original_onnx_source_tests::{
        blob, budget, converted, entry, model, refusal_of, scalar, tensor,
    };
    use super::*;
    use tenta_model_formats::onnx::{dtype_from_name, read_model};

    #[test]
    fn ir14_raw_six_bit_source_matches_independent_geometry_and_transcript_literals() {
        for (id, expected) in [
            (
                27,
                [
                    4, 97, 0, 136, 208, 160, 82, 255, 139, 158, 125, 15, 86, 73, 123, 57, 136, 218,
                    124, 48, 102, 46, 65, 34, 215, 12, 78, 234, 86, 182, 170, 77,
                ],
            ),
            (
                28,
                [
                    113, 52, 169, 129, 52, 35, 41, 72, 23, 107, 129, 154, 64, 235, 33, 144, 153,
                    127, 141, 244, 62, 239, 65, 166, 175, 168, 110, 134, 224, 61, 208, 248,
                ],
            ),
        ] {
            let mut weight = tensor(id, &[2, 3], Some("w"));
            blob(&mut weight, 9, &[0x81, 0x30, 0x10, 0x3f, 0x00]);
            let mut graph = Vec::new();
            blob(&mut graph, 5, &weight);
            let bytes = model(&graph, 14);
            let document = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
            let source_owner = converted(document);
            let source = source_owner.completed().unwrap();
            let descriptor = &source.tensors()[0];
            assert_eq!(descriptor.source_encoding().source_schema_profile(), 14);
            assert_eq!(
                descriptor.source_encoding().geometry(),
                SourceStorageGeometry::Bits(6)
            );
            assert_eq!(descriptor.source_encoding().endian(), SourceEndian::Little);
            assert_eq!(
                descriptor.source_encoding().value_identity(),
                &SourceValueIdentity::SourceOnly
            );
            assert_eq!(
                descriptor.payload(),
                &SourcePayload::BitPacked {
                    range: SourceRange {
                        artifact: 0,
                        offset: 17,
                        length: 5
                    },
                    element_bits: 6,
                    bit_strides: vec![18, 6],
                    bit_order: BitOrder::LowFirst,
                    boundary: PackedBoundary::FinalBytePadding,
                    final_byte_valid_bits: 4,
                    padding: PaddingPolicy::RequireZero,
                }
            );
            descriptor.validate_source(&[bytes.len() as u64]).unwrap();
            let hash = descriptor.source_facts_digest().unwrap();
            assert_eq!(hash.domain().name(), "source-tensor-description");
            assert_eq!(hash.domain().version(), 1);
            assert_eq!(hash.digest(), &expected);
            let mut different = descriptor.clone();
            let SourcePayload::BitPacked { padding, .. } = &mut different.payload else {
                panic!("packed source");
            };
            *padding = PaddingPolicy::Preserve;
            assert_ne!(different.source_facts_digest().unwrap(), hash);
        }
    }

    #[test]
    fn ir14_external_padding_and_unresolved_source_boundaries_are_actual_facts() {
        for id in [27, 28] {
            let mut weight = tensor(id, &[3], Some("w"));
            scalar(&mut weight, 14, 1);
            entry(&mut weight, 13, "location", "w.bin");
            entry(&mut weight, 13, "offset", "1");
            entry(&mut weight, 13, "length", "3");
            let mut graph = Vec::new();
            blob(&mut graph, 5, &weight);
            let bytes = model(&graph, 14);
            let raw = [0xfe, 0x81, 0x30, 0x00, 0xfd];
            let document =
                read_model(&bytes, "model.onnx", &[("w.bin", &raw)], &mut budget()).unwrap();
            let source_owner = converted(document);
            let source = source_owner.completed().unwrap();
            let SourcePayload::BitPacked {
                range,
                padding,
                final_byte_valid_bits,
                ..
            } = source.tensors()[0].payload()
            else {
                panic!("packed external");
            };
            assert_eq!(
                *range,
                SourceRange {
                    artifact: 1,
                    offset: 1,
                    length: 3
                }
            );
            assert_eq!(*padding, PaddingPolicy::RequireZero);
            assert_eq!(*final_byte_valid_bits, 2);
            assert_eq!(source.source_artifacts()[1].role, 7);
            source.tensors()[0]
                .validate_source(&[bytes.len() as u64, raw.len() as u64])
                .unwrap();
            let unresolved = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
            assert_eq!(
                refusal_of(unresolved),
                ModelRuntimeRefusal::SourceGeometryInvalid("ONNX unresolved external payload")
            );
        }
    }

    #[test]
    fn ir14_typed_six_bit_slots_preserve_wire_source_and_old_ir_association_refuses() {
        for name in ["FLOAT6E2M3", "FLOAT6E3M2"] {
            let dtype = dtype_from_name(name).unwrap();
            assert_eq!(
                SourceEncoding::onnx(dtype, 13, SourceUse::Weight).unwrap_err(),
                ModelRuntimeRefusal::SourceGeometryInvalid("ONNX source IR")
            );
            let mut weight = tensor(dtype.id(), &[5], Some("w"));
            blob(&mut weight, 5, &[0, 1, 31, 32, 63]);
            let mut graph = Vec::new();
            blob(&mut graph, 5, &weight);
            let bytes = model(&graph, 14);
            let document = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
            let source_owner = converted(document);
            let source = source_owner.completed().unwrap();
            let SourcePayload::WireList {
                chunks,
                slots,
                components_per_element,
                elements_per_slot,
            } = source.tensors()[0].payload()
            else {
                panic!("typed source");
            };
            assert_eq!(
                (*slots, *components_per_element, *elements_per_slot),
                (5, 1, 1)
            );
            assert_eq!(chunks.len(), 1);
            assert_eq!(chunks[0].scalar_encoding, WireScalarEncoding::Int32);
            assert_eq!(chunks[0].field_number, 5);
            let range = chunks[0].value_bytes;
            assert_eq!(
                &bytes[range.offset as usize..range.end().unwrap() as usize],
                &[0, 1, 31, 32, 63]
            );
            source.tensors()[0]
                .validate_source(&[bytes.len() as u64])
                .unwrap();
        }
    }

    #[test]
    fn ir14_scalar_and_empty_descriptors_keep_distinct_original_source_geometry() {
        for id in [27, 28] {
            for shape in [
                &[][..],
                &[0][..],
                &[3, 0, 999][..],
                &[0, i64::MAX as u64, i64::MAX as u64][..],
            ] {
                let mut weight = tensor(id, shape, Some("w"));
                if shape.is_empty() {
                    blob(&mut weight, 9, &[63]);
                }
                let mut graph = Vec::new();
                blob(&mut graph, 5, &weight);
                let bytes = model(&graph, 14);
                let document = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
                let source_owner = converted(document);
                let source = source_owner.completed().unwrap();
                let descriptor = &source.tensors()[0];
                assert_eq!(
                    descriptor.elements().unwrap(),
                    if shape.is_empty() { 1 } else { 0 }
                );
                if shape.is_empty() {
                    assert!(matches!(
                        descriptor.payload(),
                        SourcePayload::BitPacked {
                            final_byte_valid_bits: 6,
                            padding: PaddingPolicy::RequireZero,
                            ..
                        }
                    ));
                } else {
                    assert_eq!(descriptor.payload(), &SourcePayload::Empty);
                }
                descriptor.validate_source(&[bytes.len() as u64]).unwrap();
            }
        }
    }
}

#[cfg(test)]
mod original_onnx_complete_empty_source_tests {
    use super::original_onnx_source_tests::{
        blob, budget, converted, entry, model, refusal_of, scalar, tensor,
    };
    use super::*;
    use sha2::Digest;
    use tenta_model_formats::onnx::{DTYPES, read_model};

    #[test]
    fn complete_empty_all_dtypes_keep_source_shapes_and_independent_descriptor_transcripts() {
        let maximum = i64::MAX as u64;
        let mut shapes = Vec::new();
        for rank in 1..=4 {
            for zero in 0..rank {
                let mut shape = vec![maximum; rank];
                shape[zero] = 0;
                shapes.push(shape);
            }
        }
        shapes.push(vec![0, 0]);
        shapes.push(vec![maximum, 0, maximum, 0]);
        let mut full_rank = vec![maximum; 64];
        full_rank[63] = 0;
        shapes.push(full_rank);
        let mut digest = sha2::Sha256::new();
        let mut descriptors = 0;
        for dtype in DTYPES {
            for shape in &shapes {
                let mut weight = tensor(dtype.id(), shape, Some("w"));
                if dtype.id() != 8 {
                    blob(&mut weight, 9, &[]);
                }
                let mut graph = Vec::new();
                blob(&mut graph, 5, &weight);
                let bytes = model(&graph, 14);
                let document = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
                let source_owner = converted(document);
                let source = source_owner.completed().unwrap();
                let descriptor = &source.tensors()[0];
                assert_eq!(descriptor.dimensions(), shape);
                assert_eq!(descriptor.canonical_dimensions(), *shape);
                assert_eq!(descriptor.elements().unwrap(), 0);
                assert_eq!(descriptor.byte_len().unwrap(), 0);
                assert_eq!(descriptor.payload(), &SourcePayload::Empty);
                assert_eq!(descriptor.source_encoding().spelling(), dtype.name());
                assert_eq!(descriptor.source_encoding().source_schema_profile(), 14);
                assert_eq!(
                    descriptor.source_encoding().value_identity(),
                    &SourceValueIdentity::SourceOnly
                );
                descriptor.validate_source(&[bytes.len() as u64]).unwrap();
                assert_eq!(
                    source.source_artifacts()[0]
                        .declared_hash
                        .as_ref()
                        .unwrap()
                        .digest(),
                    &source_owner.document().sha256()
                );
                digest.update(descriptor.source_facts_digest().unwrap().digest());
                descriptors += 1;
            }
        }
        assert_eq!(descriptors, 364);
        assert_eq!(
            <[u8; 32]>::from(digest.finalize()),
            [
                193, 222, 199, 152, 107, 1, 155, 196, 174, 250, 98, 137, 177, 251, 148, 141, 170,
                231, 201, 95, 43, 180, 133, 215, 141, 254, 100, 32, 13, 42, 240, 46,
            ]
        );
    }

    #[test]
    fn complete_empty_external_source_keeps_actual_artifacts_and_unresolved_refusal() {
        let shape = [i64::MAX as u64, i64::MAX as u64, 0];
        let backing = [0xa5, 0xf0];
        for dtype in DTYPES.into_iter().filter(|dtype| dtype.id() != 8) {
            for offset in 0..=2 {
                let mut weight = tensor(dtype.id(), &shape, Some("w"));
                scalar(&mut weight, 14, 1);
                entry(&mut weight, 13, "location", "w.bin");
                entry(&mut weight, 13, "offset", &offset.to_string());
                entry(&mut weight, 13, "length", "0");
                let mut graph = Vec::new();
                blob(&mut graph, 5, &weight);
                let bytes = model(&graph, 14);
                let document =
                    read_model(&bytes, "model.onnx", &[("w.bin", &backing)], &mut budget())
                        .unwrap();
                let source_owner = converted(document);
                let source = source_owner.completed().unwrap();
                assert_eq!(source.tensors()[0].dimensions(), shape);
                assert_eq!(source.tensors()[0].payload(), &SourcePayload::Empty);
                assert_eq!(source.source_artifacts().len(), 2);
                let artifact = &source.source_artifacts()[1];
                assert_eq!(
                    (artifact.ordinal, artifact.role, artifact.byte_length),
                    (1, 7, 2)
                );
                assert_eq!(artifact.relative_locator, "w.bin");
                assert_eq!(
                    artifact.declared_hash.as_ref().unwrap().digest(),
                    &<[u8; 32]>::from(sha2::Sha256::digest(backing))
                );
                source.tensors()[0]
                    .validate_source(&[bytes.len() as u64, 2])
                    .unwrap();
                let unresolved = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
                assert_eq!(
                    refusal_of(unresolved),
                    ModelRuntimeRefusal::SourceGeometryInvalid("ONNX unresolved external payload")
                );
            }
        }
    }

    #[test]
    fn complete_empty_dense_success_does_not_promote_sparse_zero_geometry() {
        let shape = [i64::MAX as u64, i64::MAX as u64, 0];
        let mut values = tensor(27, &[0], Some("w"));
        blob(&mut values, 9, &[]);
        let mut indices = tensor(7, &[0, 3], None);
        blob(&mut indices, 9, &[]);
        let mut sparse = Vec::new();
        blob(&mut sparse, 1, &values);
        blob(&mut sparse, 2, &indices);
        for extent in shape {
            scalar(&mut sparse, 3, extent);
        }
        let mut graph = Vec::new();
        blob(&mut graph, 15, &sparse);
        let bytes = model(&graph, 14);
        let document = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
        assert_eq!(
            document.graph().sparse_initializers()[0].validation(),
            tenta_model_formats::onnx::SparseValidation::PendingScalarOrZeroDenseGeometry
        );
        assert_eq!(
            refusal_of(document),
            ModelRuntimeRefusal::SourceGeometryInvalid("ONNX sparse validation pending")
        );
    }
}

#[cfg(test)]
mod original_onnx_historical_source_ir_tests {
    use super::original_onnx_source_tests::{blob, budget, converted, model, tensor};
    use super::*;
    use sha2::Digest;
    use tenta_model_formats::onnx::{DTYPES, read_model};

    #[test]
    fn common_encoding_uses_the_independent_published_ir_table_and_keeps_268_transcripts() {
        let minimum = [
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4, 9, 9, 9, 9, 10, 10, 11, 12, 13, 13, 14,
            14,
        ];
        let mut digest = sha2::Sha256::new();
        let mut allowed = 0;
        for (dtype, minimum) in DTYPES.into_iter().zip(minimum) {
            for ir in 1..=14 {
                let encoding = SourceEncoding::onnx(dtype, ir, SourceUse::Weight);
                if ir < minimum {
                    assert_eq!(
                        encoding.unwrap_err(),
                        ModelRuntimeRefusal::SourceGeometryInvalid("ONNX source IR")
                    );
                    continue;
                }
                let encoding = encoding.unwrap();
                assert_eq!(encoding.value_identity(), &SourceValueIdentity::SourceOnly);
                let mut weight = tensor(
                    dtype.id(),
                    &[i64::MAX as u64, i64::MAX as u64, 0],
                    Some("w"),
                );
                if dtype.id() != 8 {
                    blob(&mut weight, 9, &[]);
                }
                let mut graph = Vec::new();
                blob(&mut graph, 5, &weight);
                let mut input = Vec::new();
                blob(&mut input, 1, b"w");
                let mut shape = Vec::new();
                for extent in [i64::MAX as u64, i64::MAX as u64, 0] {
                    let mut dimension = Vec::new();
                    super::original_onnx_source_tests::scalar(&mut dimension, 1, extent);
                    blob(&mut shape, 1, &dimension);
                }
                let mut body = Vec::new();
                super::original_onnx_source_tests::scalar(&mut body, 1, u64::from(dtype.id()));
                blob(&mut body, 2, &shape);
                let mut source_type = Vec::new();
                blob(&mut source_type, 1, &body);
                blob(&mut input, 2, &source_type);
                blob(&mut graph, 11, &input);
                let bytes = model(&graph, ir);
                let parsed = read_model(&bytes, "model.onnx", &[], &mut budget()).unwrap();
                let source_owner = converted(parsed);
                let source = source_owner.completed().unwrap();
                let descriptor = &source.tensors()[0];
                assert_eq!(descriptor.source_encoding(), &encoding);
                assert_eq!(descriptor.payload(), &SourcePayload::Empty);
                digest.update(descriptor.source_facts_digest().unwrap().digest());
                allowed += 1;
            }
            for ir in [0, 15, u64::MAX] {
                assert_eq!(
                    SourceEncoding::onnx(dtype, ir, SourceUse::Weight).unwrap_err(),
                    ModelRuntimeRefusal::SourceGeometryInvalid("ONNX source IR")
                );
            }
        }
        assert_eq!(allowed, 268);
        assert_eq!(
            <[u8; 32]>::from(digest.finalize()),
            [
                168, 126, 223, 103, 232, 129, 66, 172, 118, 36, 1, 32, 143, 246, 182, 66, 125, 58,
                94, 130, 252, 120, 22, 117, 43, 161, 157, 149, 0, 160, 186, 227
            ]
        );
    }
}
