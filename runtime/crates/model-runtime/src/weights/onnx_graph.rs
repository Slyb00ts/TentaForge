// =============================================================================
// File: weights/onnx_graph.rs
// Description: B3 for ONNX, slice S2 (TF-P02-080): phase `Inference` specialises the request inputs,
//              eliminates Identity and Constant, folds shape-carrying constants and infers every
//              value's static shape; phase `GraphArtifact` writes the canonical `onnx-graph` v1
//              head section by section, hashes the weights, parses its own head and identifies
//              it. Every event is charged before its work; partial results are retained.
// Example: MappedStage::build(&mut construction) with OnnxGraphBuilder::new(bindings).
// =============================================================================

//! The accepted S2 readiness packet (`evidence/TF-P02-080/s2-yunet-b3-readiness-20261005/`,
//! revision 4) is the specification: `contract.md` §2–§6 for the order of the checks and the
//! refusals, `charge-table.md` for the ten events, `grammar/onnx-graph-v1.txt` for the bytes. The
//! codec is `tenta_execution_artifact`'s; this module decides what goes into the head.
//!
//! [`OnnxGraphBuilder`] runs the S1 [`OnnxSchemaBuilder`] on destinations nested in its own partial
//! (phases `SourceAssociations` and `Schema`, unchanged), then its two phases on the same retained
//! document and the same cumulative lender. **B3 transforms no weight value**: the arena is the
//! source bytes, borrowed from the retained document (a typed payload is materialized once as its
//! little-endian elements). The first refusal of the load stays its cause; a raw panic is caught by
//! the construction with the same partial.
//!
//! Implementation errata of the packet (recorded in the S2 implementation record):
//! - the second phase is `ConstructionPhase::GraphArtifact`, because `Artifact` already names the
//!   artifact-read stage every load starts with;
//! - a `CheckHead` refusal that is not a budget refusal is the typed `ProducerFault`, not a panic
//!   (the crate's lint policy forbids `panic!` in library code); controls C19 and C21 show it is
//!   unreachable;
//! - a weight payload B3 cannot read as little-endian elements refuses `WeightPayload`
//!   (unreachable through the reader for the dtypes S2 admits).
//!
//! **Materialized bytes** (TF-P02-080 S4d, construction review, rounds 1 and 3). B1–B3 borrow
//! every raw or external payload from the document; the only payload bytes they allocate are an
//! `ints` attribute's values (S1), a typed payload materialized as little-endian elements and a
//! folded operand's element vector. All are admitted against one allowance,
//! [`OnnxGraphBuilder::with_materialization_cap`], before they are allocated: a list at its
//! counted length times its copies, a typed payload at its declared length, reserved exactly and
//! never grown past it, and a folded operand at its declared length plus its typed payload's. The
//! allowance counts what is held: a typed payload is given back once its vector is read, and the
//! vectors once their node is inferred. Past the allowance the load refuses `MaterializedBytes`,
//! with nothing allocated for it.

use super::OnnxSourceConstruction;
use super::load::{ModelGraphBuildInput, ModelGraphBuildTarget, ModelGraphBuilder};
use super::onnx_int_fold::{self as int_fold, IntArithmetic, IntTensor};
use super::onnx_schema::{
    Materialized, OnnxNodeSchema, OnnxSchemaBuildPartial, OnnxSchemaBuildRefusal,
    OnnxSchemaBuilder, OnnxSchemaGraph,
};
use crate::error::ModelLoadInterrupted;
use int_fold::MAX_LIST_NODES as CONSTANT_LIST_MAX_NODES;
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::BTreeMap;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{
    ChunkDigest, ExecutionManifest, ManifestTensorDescriptor, ONNX_GRAPH_ABSENT,
    ONNX_GRAPH_ARENA_CAP, ONNX_GRAPH_HEAD_CAP, ONNX_GRAPH_PASSES, ONNX_GRAPH_PROFILE_NAME,
    ONNX_GRAPH_TRANSPORT_BOUND, OnnxGraphClass, OnnxGraphDimension, OnnxGraphField, OnnxGraphHead,
    OnnxGraphHeadBuilder, OnnxGraphNode, OnnxGraphOperation, OnnxGraphParseLimits,
    OnnxGraphPortRow, OnnxGraphRecord, OnnxGraphRefusal, OnnxGraphValue, OnnxGraphWeightBinding,
    ProfileDescriptor, SpanDescriptor, chunk_leaves, decode_onnx_graph_head, onnx_graph_body_hash,
    onnx_graph_signature, onnx_graph_source_hash,
};
use tenta_graph::{
    ChargeAmount, ConstructionChargeEvent, ConstructionChargeRequest, ConstructionChargeSite,
    ConstructionPhase,
};
use tenta_ir::onnx_schema::{
    OnnxAutoPad, OnnxChoice, OnnxCoordinateTransformation, OnnxNearestMode, OnnxNormalizedValue,
    OnnxOperator, OnnxPadMode, OnnxResizeMode, head_entry, schema_table_text, slice_extent,
};
use tenta_model_formats::onnx::{
    Dimension, ModelDocument, NodeDocument, Payload, TensorDocument, TypeBody, ValueInfo, WireValue,
};

const INFERENCE: ConstructionPhase = ConstructionPhase::Inference;
const ARTIFACT: ConstructionPhase = ConstructionPhase::GraphArtifact;

/// ONNX `TensorProto.DataType` codes B3 reads.
const ONNX_FLOAT: u32 = 1;
const ONNX_INT64: u32 = 7;
/// A bool exists only inside a graph (ADR-0045 amendment of 2026-11-01): one byte 0 or 1 under the uint8 code, never a port or a weight.
const ONNX_BOOL: u32 = 9;
/// A byte exists only as an input port a `Cast` to float reads (ADR-0045 amendment of 2026-11-30, the byte input): an image's bytes.
const ONNX_UINT8: u32 = 2;

/// An ONNX element type's ADR-0045 tensor dtype code and width (contract §3.2).
/// The ADR-0045 code and width of an internal value: [`adr45_dtype`] and the bool byte.
fn value_dtype(onnx: u32) -> Option<(u32, u64)> {
    if onnx == ONNX_BOOL {
        Some((100, 1))
    } else {
        adr45_dtype(onnx)
    }
}

fn adr45_dtype(onnx: u32) -> Option<(u32, u64)> {
    match onnx {
        1 => Some((66, 4)),
        7 => Some((98, 8)),
        6 => Some((80, 4)),
        2 => Some((100, 1)),
        10 => Some((68, 2)),
        16 => Some((70, 2)),
        11 => Some((64, 8)),
        3 => Some((82, 1)),
        5 => Some((96, 2)),
        4 => Some((102, 2)),
        12 => Some((104, 4)),
        13 => Some((106, 8)),
        _ => None,
    }
}

// ---- the public outcome types ------------------------------------------------------------------

/// Which port list a `PortCount` or `PortTransport` refusal names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxPortList {
    Inputs,
    Outputs,
}

/// Why phase `Inference` refused, in the order of contract §3. Every variant owns the strings it
/// names (paid by its event's diagnostic reservation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OnnxInferenceRefusal {
    PortCount {
        list: OnnxPortList,
        count: u64,
    },
    BindingValue {
        symbol: String,
    },
    /// A binding symbol outside 1–128 printable ASCII bytes, or given twice; owns at most the first
    /// 128 bytes and whether it was cut.
    BindingSymbol {
        symbol: String,
        truncated: bool,
    },
    UnusedBinding {
        symbol: String,
    },
    InputType {
        input: String,
    },
    InputShapeAbsent {
        input: String,
    },
    InputRank {
        input: String,
    },
    InputExtent {
        input: String,
        axis: u64,
    },
    UnboundSymbol {
        input: String,
        axis: u64,
        symbol: String,
    },
    UnknownExtent {
        input: String,
        axis: u64,
    },
    PortTransport {
        list: OnnxPortList,
        port: String,
    },
    ShapeOperandNotConstant {
        node: u64,
        op_type: String,
        operand: &'static str,
    },
    ElementType {
        node: u64,
        op_type: String,
        operand: &'static str,
    },
    OperandRank {
        node: u64,
        op_type: String,
        operand: &'static str,
    },
    OperandExtent {
        node: u64,
        op_type: String,
        operand: &'static str,
    },
    OperandShape {
        node: u64,
        op_type: String,
        operand: &'static str,
    },
    OperandValue {
        node: u64,
        op_type: String,
        operand: &'static str,
    },
    AttributeShape {
        node: u64,
        op_type: String,
        attribute: &'static str,
    },
    ResultRank {
        node: u64,
        op_type: String,
        result: u64,
    },
    ResultExtent {
        node: u64,
        op_type: String,
        result: u64,
    },
    /// No node remains after elimination (review H2-1).
    NoComputation,
    DeclaredTypeConflict {
        value: String,
    },
    DeclaredShapeConflict {
        value: String,
    },
    OutputType {
        output: String,
    },
    OutputRank {
        output: String,
    },
    OutputExtent {
        output: String,
        axis: u64,
    },
    /// A weight payload B3 cannot read as little-endian elements (implementation erratum).
    WeightPayload {
        node: u64,
    },
    /// A folded operand whose elements would take the construction past its materialization
    /// allowance (S4d); nothing was allocated for it.
    MaterializedBytes {
        node: u64,
    },
    /// A state the earlier phases rule out (an Identity whose source is unknown, a Constant without
    /// its tensor, a missing B2 record): typed so no stop leaves the refusal slot empty (review
    /// L-5); unreachable through B1 and B2.
    ProducerFault {
        rule: &'static str,
    },
}

/// Why phase `GraphArtifact` refused (contract §4.6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OnnxArtifactRefusal {
    /// A cap of grammar §13, the head cap, the arena cap, or a manifest-codec refusal (section 9).
    ArtifactLimit { section: u32 },
    /// `CheckHead`'s parse ran out of a budget category.
    ArtifactBudget { category: &'static str },
    /// `CheckHead`'s parse refused a completed head on a grammar rule: a producer fault, which
    /// C19 and C21 show unreachable (implementation erratum: typed, not a panic).
    ProducerFault { rule: String },
    /// A weight payload B3 cannot read as little-endian elements (implementation erratum).
    WeightPayload { weight: u64 },
    /// A typed weight payload whose elements would take the construction past its
    /// materialization allowance (S4d); nothing was allocated for it.
    MaterializedBytes { weight: u64 },
}

/// The builder's typed refusal: the phase that refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OnnxGraphBuildRefusal {
    Schema(OnnxSchemaBuildRefusal),
    Inference(OnnxInferenceRefusal),
    Artifact(OnnxArtifactRefusal),
}

/// One node of phase `Inference`, as the partial retains it (contract §6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OnnxInferredNode {
    /// An `Identity` or `Constant`, removed: its output now names `source` (the Identity's input
    /// value, or the Constant's own output as a constant).
    Eliminated {
        node: u64,
        output: String,
        source: String,
    },
    /// A node kept: its result's ADR-0045 dtype and static shape, and its artifact record (the
    /// normalized attributes with prose defaults resolved, then the folded operands).
    Inferred {
        node: u64,
        dtype: u32,
        shape: Vec<u64>,
        fields: Vec<OnnxGraphField>,
    },
}

/// Phase `Inference`'s partial progress (contract §6).
#[derive(Debug, Default)]
pub struct OnnxInferencePartial {
    site: Option<ConstructionChargeSite>,
    inputs: Vec<Vec<u64>>,
    nodes: Vec<OnnxInferredNode>,
    declared_checked: u64,
    outputs_bound: u64,
}

impl OnnxInferencePartial {
    #[must_use]
    pub const fn site(&self) -> Option<ConstructionChargeSite> {
        self.site
    }
    /// The specialised request inputs' extents, in port order.
    #[must_use]
    pub fn inputs(&self) -> &[Vec<u64>] {
        &self.inputs
    }
    /// The nodes processed so far, in source order.
    #[must_use]
    pub fn nodes(&self) -> &[OnnxInferredNode] {
        &self.nodes
    }
    #[must_use]
    pub const fn declared_checked(&self) -> u64 {
        self.declared_checked
    }
    #[must_use]
    pub const fn outputs_bound(&self) -> u64 {
        self.outputs_bound
    }
}

/// Phase `GraphArtifact`'s partial progress: the partly built head (sections completed so far)
/// and the leaves of the weights hashed so far. A partial head has no identity.
#[derive(Debug, Default)]
pub struct OnnxArtifactPartial {
    site: Option<ConstructionChargeSite>,
    builder: Option<OnnxGraphHeadBuilder>,
    leaves: Vec<Vec<ChunkDigest>>,
}

impl OnnxArtifactPartial {
    #[must_use]
    pub const fn site(&self) -> Option<ConstructionChargeSite> {
        self.site
    }
    /// The bytes of the head written so far (sections completed, no identity). Only the bytes are
    /// exposed: nothing outside this phase can finish a partial head into an identity (review L-4).
    #[must_use]
    pub fn head_bytes(&self) -> Option<&[u8]> {
        self.builder.as_ref().map(OnnxGraphHeadBuilder::bytes)
    }
    /// How many sections the partial head holds.
    #[must_use]
    pub fn sections(&self) -> u32 {
        self.builder
            .as_ref()
            .map_or(0, OnnxGraphHeadBuilder::sections)
    }
    /// The leaves of the weights hashed so far, in weight order.
    #[must_use]
    pub fn leaves(&self) -> &[Vec<ChunkDigest>] {
        &self.leaves
    }
}

/// The builder's partial progress: the nested S1 destinations, then the two B3 phases.
#[derive(Debug, Default)]
pub struct OnnxGraphBuildPartial<'source> {
    schema: OnnxSchemaBuildPartial<'source>,
    schema_result: Option<OnnxSchemaGraph<'source>>,
    schema_refusal: Option<OnnxSchemaBuildRefusal>,
    inference: OnnxInferencePartial,
    artifact: OnnxArtifactPartial,
}

impl<'source> OnnxGraphBuildPartial<'source> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            schema: OnnxSchemaBuildPartial::new(),
            schema_result: None,
            schema_refusal: None,
            inference: OnnxInferencePartial {
                site: None,
                inputs: Vec::new(),
                nodes: Vec::new(),
                declared_checked: 0,
                outputs_bound: 0,
            },
            artifact: OnnxArtifactPartial {
                site: None,
                builder: None,
                leaves: Vec::new(),
            },
        }
    }
    /// The nested S1 partial.
    #[must_use]
    pub const fn schema(&self) -> &OnnxSchemaBuildPartial<'source> {
        &self.schema
    }
    /// The S1 result, once phase `Schema` completed and until the B3 result takes it.
    #[must_use]
    pub const fn schema_result(&self) -> Option<&OnnxSchemaGraph<'source>> {
        self.schema_result.as_ref()
    }
    #[must_use]
    pub const fn inference(&self) -> &OnnxInferencePartial {
        &self.inference
    }
    #[must_use]
    pub const fn artifact(&self) -> &OnnxArtifactPartial {
        &self.artifact
    }
}

/// The completed B3 result: the S1 graph, the canonical head, its identity and profile, and every
/// weight's bytes for the upload, in tensor order.
#[derive(Clone, Debug, PartialEq)]
pub struct OnnxGraphArtifact<'source> {
    schema: OnnxSchemaGraph<'source>,
    head: Vec<u8>,
    identity: ContentHash,
    profile: ProfileDescriptor,
    signature: ContentHash,
    weights: Vec<Cow<'source, [u8]>>,
}

impl<'source> OnnxGraphArtifact<'source> {
    #[must_use]
    pub const fn schema(&self) -> &OnnxSchemaGraph<'source> {
        &self.schema
    }
    /// The canonical head: `ArtifactRepr.bytes` of `begin_graph_load`.
    #[must_use]
    pub fn head(&self) -> &[u8] {
        &self.head
    }
    /// `source_artifact_hash`: `ContentHash("tentaforge-onnx-graph", 1, SHA-256(head))`.
    #[must_use]
    pub const fn identity(&self) -> &ContentHash {
        &self.identity
    }
    /// The load's `ProfileRefRepr`: `onnx-graph` v1, the grammar's `body_hash`, the table's
    /// `schema_ref`.
    #[must_use]
    pub const fn profile(&self) -> &ProfileDescriptor {
        &self.profile
    }
    /// ADR-0045's `signature_hash` over the head's port rows.
    #[must_use]
    pub const fn signature(&self) -> &ContentHash {
        &self.signature
    }
    /// Each weight's bytes, in tensor order: what `write_model_chunk` uploads, component 0.
    #[must_use]
    pub fn weights(&self) -> &[Cow<'source, [u8]>] {
        &self.weights
    }
}

/// The `onnx-graph` v1 profile of the S2 schema table: `body_hash` of the grammar, `schema_ref` of
/// the table text (contract §1.2).
///
/// # Errors
/// Never in practice; the schema names are valid constants.
pub fn onnx_graph_profile()
-> Result<ProfileDescriptor, tenta_execution_artifact::ExecutionArtifactRefusal> {
    onnx_graph_profile_for(1)
}

/// The `onnx-graph` profile of `version` (1 or 2, ADR-0045 amendment of 2026-11-01): the grammar of version 1 and the schema
/// table of that version. Version 1 is the profile every YuNet artifact carries, byte for byte.
///
/// # Errors
/// Never in practice; the schema names are valid constants.
pub fn onnx_graph_profile_for(
    version: u32,
) -> Result<ProfileDescriptor, tenta_execution_artifact::ExecutionArtifactRefusal> {
    let text = schema_table_text(version);
    let schema_ref = ContentHash::new(
        SchemaId::new("onnx-schema-table", version).map_err(|_| {
            tenta_execution_artifact::ExecutionArtifactRefusal::Invalid {
                message: "schema table name".to_owned(),
            }
        })?,
        Sha256::digest(text.as_bytes()).into(),
    );
    Ok(ProfileDescriptor {
        name: ONNX_GRAPH_PROFILE_NAME.to_owned(),
        version,
        body_hash: onnx_graph_body_hash()?,
        schema_ref,
    })
}

/// The Graph-purpose builder of an ONNX load: B1 associations, S1 schemas, then S2's B3.
#[derive(Debug)]
pub struct OnnxGraphBuilder<'source> {
    schema: OnnxSchemaBuilder<'source>,
    bindings: Vec<(String, u64)>,
    parse_limits: OnnxGraphParseLimits,
    head_cap: u64,
}

impl OnnxGraphBuilder<'_> {
    /// A builder with the load's specialisation bindings (contract §2), in the caller's order.
    #[must_use]
    pub fn new(bindings: Vec<(String, u64)>) -> Self {
        Self {
            schema: OnnxSchemaBuilder::new(),
            bindings,
            parse_limits: OnnxGraphParseLimits::FIXED,
            head_cap: ONNX_GRAPH_HEAD_CAP,
        }
    }

    /// A builder whose materialized payload bytes are bounded (S4d): `ints` attributes, folded
    /// operands and typed weights, each admitted before it is allocated, and a folded operand
    /// given back once its node is inferred. A host funds the construction with this figure,
    /// derived by [`super::onnx_materialization_bound`].
    #[must_use]
    pub fn with_materialization_cap(mut self, cap: u64) -> Self {
        self.schema = self.schema.with_materialization_cap(cap);
        self
    }

    /// A builder whose `CheckHead` parses under lowered limits: the test-only hook control C19
    /// uses to reach `ArtifactBudget` without a head near the real limits.
    #[cfg(any(test, feature = "fixture"))]
    #[must_use]
    pub fn with_parse_limits(mut self, limits: OnnxGraphParseLimits) -> Self {
        self.parse_limits = limits;
        self
    }

    /// A builder whose head cap is lowered (never raised past [`ONNX_GRAPH_HEAD_CAP`]): control
    /// C20's S2 half reaches the producer's `ArtifactLimit` past the cap without a 64 MiB head, and
    /// a host bounds the head its construction funds (S4d).
    #[must_use]
    pub fn with_head_cap(mut self, cap: u64) -> Self {
        self.head_cap = cap.min(ONNX_GRAPH_HEAD_CAP);
        self
    }
}

type Target<'target, 'source> = ModelGraphBuildTarget<
    'target,
    OnnxGraphBuildPartial<'source>,
    OnnxGraphArtifact<'source>,
    OnnxGraphBuildRefusal,
>;

fn count(value: usize) -> ChargeAmount {
    ChargeAmount::count(value)
}

fn charge(
    target: &mut Target<'_, '_>,
    phase: ConstructionPhase,
    event: ConstructionChargeEvent,
    item: u64,
    bundle: [ChargeAmount; 4],
) -> Result<(), ModelLoadInterrupted> {
    let site = ConstructionChargeSite::new(phase, event, item);
    if phase == INFERENCE {
        target.partial().inference.site = Some(site);
    } else {
        target.partial().artifact.site = Some(site);
    }
    let [objects, text, work, shape] = bundle;
    target
        .charges()
        .charge(
            site,
            ConstructionChargeRequest::bundle(objects, text, work, shape),
        )
        .map_err(|_| ModelLoadInterrupted::Budget { phase })
}

fn refuse(target: &mut Target<'_, '_>, refusal: OnnxInferenceRefusal) -> ModelLoadInterrupted {
    target.deposit_refusal(OnnxGraphBuildRefusal::Inference(refusal));
    ModelLoadInterrupted::Builder { phase: INFERENCE }
}

fn refuse_artifact(
    target: &mut Target<'_, '_>,
    refusal: OnnxArtifactRefusal,
) -> ModelLoadInterrupted {
    target.deposit_refusal(OnnxGraphBuildRefusal::Artifact(refusal));
    ModelLoadInterrupted::Builder { phase: ARTIFACT }
}

// ---- values ---------------------------------------------------------------------------------------

/// Where a value comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ValueKey {
    Input(usize),
    /// An initializer, by its position in the source graph's initializer list.
    Initializer(usize),
    /// The `value` of the `Constant` node at this source position.
    Constant(usize),
    Result(usize, usize),
}

#[derive(Clone)]
struct Value<'d, 'source> {
    key: ValueKey,
    dtype: u32,
    dims: Vec<u64>,
    constant: Option<&'d TensorDocument<'source>>,
    /// The elements of a shape value the load folded (at most eight): such a value has no tensor behind it.
    ints: Option<Vec<i64>>,
}

/// Whether a tensor's payload is typed, so that reading it allocates (S4d).
fn is_typed(tensor: &TensorDocument<'_>) -> bool {
    matches!(tensor.payload(), Payload::Typed { .. })
}

/// A tensor's little-endian element bytes: the raw or resolved external payload as it is, or a
/// typed payload materialized element by element into storage of exactly `length` bytes, reserved
/// once and never grown past it (S4d): a payload with more elements stops there. `None` for a
/// payload B3 cannot read, a typed payload longer than `length`, or storage that cannot be had.
fn tensor_bytes<'source>(
    tensor: &TensorDocument<'source>,
    length: u64,
) -> Option<Cow<'source, [u8]>> {
    match tensor.payload() {
        Payload::Raw(bytes) | Payload::External { bytes, .. } => Some(Cow::Borrowed(bytes)),
        Payload::ExternalUnresolved { .. } => None,
        Payload::Typed { field_number, .. } => {
            let width = adr45_dtype(tensor.dtype().id()).map(|(_, width)| width)?;
            let length = usize::try_from(length).ok()?;
            let mut out = Vec::new();
            out.try_reserve_exact(length).ok()?;
            let extend = |out: &mut Vec<u8>, bytes: &[u8]| -> Option<()> {
                if out.len().checked_add(bytes.len())? > length {
                    return None;
                }
                out.extend_from_slice(bytes);
                Some(())
            };
            for field in tensor
                .fields()
                .iter()
                .filter(|field| field.number() == field_number)
            {
                match (field_number, field.value()) {
                    (4, WireValue::Fixed32(bytes))
                    | (10, WireValue::Fixed64(bytes))
                    | (4 | 10, WireValue::Bytes(bytes)) => extend(&mut out, bytes)?,
                    (5 | 7 | 11, WireValue::Varint(value)) => {
                        let bytes = value.to_le_bytes();
                        extend(&mut out, bytes.get(..width as usize)?)?;
                    }
                    (5 | 7 | 11, WireValue::Bytes(packed)) => {
                        let mut position = 0;
                        while position < packed.len() {
                            let value = varint(packed, &mut position)?;
                            let bytes = value.to_le_bytes();
                            extend(&mut out, bytes.get(..width as usize)?)?;
                        }
                    }
                    _ => return None,
                }
            }
            Some(Cow::Owned(out))
        }
    }
}

fn varint(bytes: &[u8], position: &mut usize) -> Option<u64> {
    let mut value = 0u64;
    for lane in 0..10u32 {
        let byte = *bytes.get(*position)?;
        *position += 1;
        value |= u64::from(byte & 0x7f) << (7 * lane);
        if byte & 0x80 == 0 {
            return Some(value);
        }
    }
    None
}

fn element_count(dims: &[u64]) -> Option<u64> {
    dims.iter()
        .try_fold(1u64, |product, dim| product.checked_mul(*dim))
}

/// The tensor shape a value-info declares, if it declares a tensor type.
fn declared<'a>(info: &'a ValueInfo<'_>) -> Option<(u32, Option<&'a [Dimension<'a>]>)> {
    match info.type_document()?.body()? {
        TypeBody::Tensor { dtype, shape, .. } => Some((dtype.id(), shape.as_deref())),
        _ => None,
    }
}

/// The operand names of each entry, in operand order.
fn operand_name(operator: OnnxOperator, position: usize) -> &'static str {
    let names: &[&'static str] = match operator {
        OnnxOperator::Add | OnnxOperator::Mul | OnnxOperator::Sub | OnnxOperator::Div => {
            &["A", "B"]
        }
        OnnxOperator::MatMul => &["A", "B"],
        OnnxOperator::Concat => &["inputs"],
        OnnxOperator::Slice => &["data", "starts", "ends", "axes", "steps"],
        OnnxOperator::Conv => &["X", "W", "B"],
        OnnxOperator::Reshape => &["data", "shape"],
        OnnxOperator::Resize => &["X", "roi", "scales", "sizes"],
        OnnxOperator::Transpose => &["data"],
        OnnxOperator::Identity => &["input"],
        OnnxOperator::BatchNormalization => &["X", "scale", "B", "mean", "var"],
        OnnxOperator::ConvTranspose => &["X", "W", "B"],
        OnnxOperator::Split => &["input", "split"],
        OnnxOperator::Squeeze | OnnxOperator::Unsqueeze => &["data", "axes"],
        OnnxOperator::Expand => &["input", "shape"],
        OnnxOperator::Tile => &["input", "repeats"],
        OnnxOperator::Pad => &["data", "pads", "constant_value", "axes"],
        OnnxOperator::ConstantOfShape => &["input"],
        OnnxOperator::Gemm => &["A", "B", "C"],
        OnnxOperator::LayerNormalization => &["X", "Scale", "B"],
        OnnxOperator::ReduceSum => &["data", "axes"],
        OnnxOperator::Clip => &["input", "min", "max"],
        OnnxOperator::PRelu => &["X", "slope"],
        OnnxOperator::Equal => &["A", "B"],
        OnnxOperator::Where => &["condition", "X", "Y"],
        _ => &["X"],
    };
    // Concat's one operand is variadic: every position is `inputs`
    let position = if operator == OnnxOperator::Concat {
        0
    } else {
        position
    };
    names.get(position).copied().unwrap_or("")
}

/// The operand positions folded into the record (contract §3.3).
fn folded_positions(operator: OnnxOperator) -> &'static [(usize, &'static str)] {
    match operator {
        OnnxOperator::Reshape => &[(1, "shape")],
        OnnxOperator::Resize => &[(1, "roi"), (2, "scales"), (3, "sizes")],
        OnnxOperator::Pow => &[(1, "exponent")],
        OnnxOperator::Slice => &[(1, "starts"), (2, "ends"), (3, "axes"), (4, "steps")],
        OnnxOperator::Split => &[(1, "split")],
        OnnxOperator::Squeeze | OnnxOperator::Unsqueeze => &[(1, "axes")],
        OnnxOperator::Expand => &[(1, "shape")],
        OnnxOperator::Tile => &[(1, "repeats")],
        OnnxOperator::Pad => &[(1, "pads"), (2, "constant_value")],
        OnnxOperator::ConstantOfShape => &[(0, "shape")],
        OnnxOperator::ReduceSum => &[(1, "axes")],
        OnnxOperator::Clip => &[(1, "min"), (2, "max")],
        _ => &[],
    }
}

/// `m3` and `c3` of the charge table (§2).
const fn infer_constants(operator: OnnxOperator) -> (u64, u64) {
    match operator {
        OnnxOperator::Add | OnnxOperator::Mul | OnnxOperator::Sub | OnnxOperator::Div => (1, 3),
        OnnxOperator::MatMul => (6, 4),
        OnnxOperator::AveragePool => (12, 7),
        OnnxOperator::Concat => (4, 3),
        OnnxOperator::Slice => (6, 4),
        OnnxOperator::Conv => (12, 9),
        OnnxOperator::MaxPool => (12, 7),
        OnnxOperator::Reshape => (5, 4),
        OnnxOperator::Resize => (6, 4),
        OnnxOperator::Transpose => (4, 2),
        OnnxOperator::BatchNormalization => (5, 4),
        OnnxOperator::ConvTranspose => (12, 9),
        _ => (1, 1),
    }
}

/// A folded constant's elements.
#[derive(Clone, Debug, PartialEq)]
enum Folded {
    Ints(Vec<i64>),
    Floats(Vec<f32>),
}

fn ints_of(bytes: &[u8]) -> Vec<i64> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| {
            let mut word = [0u8; 8];
            word.copy_from_slice(chunk);
            i64::from_le_bytes(word)
        })
        .collect()
}

fn floats_of(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| {
            let mut word = [0u8; 4];
            word.copy_from_slice(chunk);
            f32::from_le_bytes(word)
        })
        .collect()
}

fn spelling(choice: OnnxChoice) -> &'static str {
    match choice {
        OnnxChoice::AutoPad(OnnxAutoPad::NotSet) => "NOTSET",
        OnnxChoice::AutoPad(OnnxAutoPad::SameUpper) => "SAME_UPPER",
        OnnxChoice::AutoPad(OnnxAutoPad::SameLower) => "SAME_LOWER",
        OnnxChoice::AutoPad(OnnxAutoPad::Valid) => "VALID",
        OnnxChoice::ResizeMode(OnnxResizeMode::Nearest) => "nearest",
        OnnxChoice::ResizeMode(OnnxResizeMode::Linear) => "linear",
        OnnxChoice::ResizeMode(OnnxResizeMode::Cubic) => "cubic",
        OnnxChoice::CoordinateTransformation(OnnxCoordinateTransformation::HalfPixel) => {
            "half_pixel"
        }
        OnnxChoice::CoordinateTransformation(OnnxCoordinateTransformation::PytorchHalfPixel) => {
            "pytorch_half_pixel"
        }
        OnnxChoice::CoordinateTransformation(OnnxCoordinateTransformation::AlignCorners) => {
            "align_corners"
        }
        OnnxChoice::CoordinateTransformation(OnnxCoordinateTransformation::Asymmetric) => {
            "asymmetric"
        }
        OnnxChoice::CoordinateTransformation(OnnxCoordinateTransformation::TfCropAndResize) => {
            "tf_crop_and_resize"
        }
        OnnxChoice::NearestMode(OnnxNearestMode::RoundPreferFloor) => "round_prefer_floor",
        OnnxChoice::NearestMode(OnnxNearestMode::RoundPreferCeil) => "round_prefer_ceil",
        OnnxChoice::NearestMode(OnnxNearestMode::Floor) => "floor",
        OnnxChoice::NearestMode(OnnxNearestMode::Ceil) => "ceil",
        OnnxChoice::PadMode(OnnxPadMode::Constant) => "constant",
        OnnxChoice::PadMode(OnnxPadMode::Reflect) => "reflect",
        OnnxChoice::PadMode(OnnxPadMode::Edge) => "edge",
        OnnxChoice::PadMode(OnnxPadMode::Wrap) => "wrap",
        OnnxChoice::Unrecognized => "UNRECOGNIZED",
    }
}

/// Why one node's rules refused: the refusal kind and what it names.
enum Rule {
    OperandRank(&'static str),
    OperandShape(&'static str),
    OperandValue(&'static str),
    AttributeShape(&'static str),
    ResultExtent,
    ResultRank,
}

/// The `axes` input of a Squeeze-13 or Unsqueeze-13, folded into the node's operands: `None` for the opset 11 entries, which carry it
/// as an attribute, and for a Squeeze-13 that names none.
fn axes_operand(
    schema: &OnnxNodeSchema,
    folded: &BTreeMap<&'static str, Folded>,
) -> Option<Vec<i64>> {
    if schema.entry().since < 13 {
        return None;
    }
    match folded.get("axes") {
        Some(Folded::Ints(values)) => Some(values.clone()),
        _ => None,
    }
}

fn record_ints(schema: &OnnxNodeSchema, name: &str) -> Option<Vec<i64>> {
    match schema.record().get(schema.entry(), name) {
        Some(OnnxNormalizedValue::Ints(values)) => Some(values.clone()),
        _ => None,
    }
}

/// The longest list the schema table allows an `ints` attribute; the rule `infer` checks a list
/// against before any later copy (see `ATTRIBUTE_LIST_COPIES`).
fn list_rule(schema: &OnnxNodeSchema, name: &str) -> u64 {
    schema
        .entry()
        .attribute_index(name)
        .and_then(|index| schema.entry().attributes.get(index))
        .map_or(0, |attribute| attribute.max_len)
}

fn record_int(schema: &OnnxNodeSchema, name: &str) -> Option<i64> {
    match schema.record().get(schema.entry(), name) {
        Some(OnnxNormalizedValue::Int(value)) => Some(*value),
        _ => None,
    }
}

/// The numpy broadcast of two shapes, or `None` where an extent differs and neither is 1.
fn broadcast_shapes(a: &[u64], b: &[u64]) -> Option<Vec<u64>> {
    let rank = a.len().max(b.len());
    let pad = |s: &[u64]| {
        let mut padded = vec![1u64; rank - s.len()];
        padded.extend_from_slice(s);
        padded
    };
    let mut out = Vec::with_capacity(rank);
    for (p, q) in pad(a).into_iter().zip(pad(b)) {
        if p != q && p != 1 && q != 1 {
            return None;
        }
        out.push(p.max(q));
    }
    Some(out)
}

/// The resolved list a Flatten's rule leaves for its record: the shape of the Reshape it is.
const FLATTEN_SHAPE: &str = "shape";

/// The mark a ReduceMean's rule leaves where the node is the mean of a plane: the head names GlobalAveragePool-1 for it, whose record
/// holds no field (ADR-0045 amendment of 2026-11-30, the mean of a plane).
const PLANE_MEAN: &str = "plane-mean";

/// A node's inferred result shape and its record's resolved lists.
type NodeInference = (Vec<u64>, BTreeMap<&'static str, Vec<i64>>);

const LIST_ORDER: [&str; 4] = ["dilations", "kernel_shape", "pads", "strides"];

/// The inference rules and checks of contract §3.4 on one node: its result shape and the record's
/// resolved lists, or the rule that refused.
#[allow(clippy::too_many_lines)]
fn infer(
    schema: &OnnxNodeSchema,
    shapes: &[Option<Vec<u64>>],
    folded: &BTreeMap<&'static str, Folded>,
) -> Result<NodeInference, Rule> {
    let operator = schema.entry().operator;
    let shape = |position: usize| shapes.get(position).cloned().flatten();
    let x = shape(0).unwrap_or_default();
    let mut resolved = BTreeMap::new();
    match operator {
        OnnxOperator::Relu
        | OnnxOperator::Sigmoid
        | OnnxOperator::HardSigmoid
        | OnnxOperator::Sqrt
        | OnnxOperator::Identity
        | OnnxOperator::Constant => Ok((x, resolved)),
        // handled by the caller, which owns a node's several results
        OnnxOperator::Split => Err(Rule::ResultRank),
        // the two extents `axis` cuts the shape into (an empty side is 1): the record is a Reshape's with that shape
        OnnxOperator::Flatten => {
            let rank = i64::try_from(x.len()).unwrap_or(0);
            let axis = record_int(schema, "axis").unwrap_or(1);
            let axis = if axis < 0 { axis + rank } else { axis };
            let Some((first, second)) = usize::try_from(axis)
                .ok()
                .and_then(|cut| x.split_at_checked(cut))
            else {
                return Err(Rule::AttributeShape("axis"));
            };
            let extent = |side: &[u64]| {
                side.iter()
                    .try_fold(1_u64, |product, d| product.checked_mul(*d))
                    .filter(|product| *product > 0)
                    .and_then(|product| i64::try_from(product).ok())
                    .ok_or(Rule::ResultExtent)
            };
            let (rows, columns) = (extent(first)?, extent(second)?);
            resolved.insert(FLATTEN_SHAPE, vec![rows, columns]);
            Ok((vec![rows.unsigned_abs(), columns.unsigned_abs()], resolved))
        }
        // a float fill of the folded shape (the integer ones folded before)
        OnnxOperator::ConstantOfShape => {
            let Some(Folded::Ints(target)) = folded.get("shape") else {
                return Err(Rule::OperandValue("input"));
            };
            let out: Option<Vec<u64>> = target.iter().map(|d| u64::try_from(*d).ok()).collect();
            let out = out.ok_or(Rule::OperandValue("input"))?;
            if out.is_empty() || out.len() > 4 || out.contains(&0) {
                return Err(Rule::OperandValue("input"));
            }
            Ok((out, resolved))
        }
        // the input broadcast to the target shape; the record keeps the result's shape
        OnnxOperator::Expand => {
            let Some(Folded::Ints(target)) = folded.get("shape") else {
                return Err(Rule::OperandValue("shape"));
            };
            let target: Option<Vec<u64>> = target.iter().map(|d| u64::try_from(*d).ok()).collect();
            let target = target.ok_or(Rule::OperandValue("shape"))?;
            if target.contains(&0) || target.len() < x.len() || target.len() > 4 {
                return Err(Rule::OperandValue("shape"));
            }
            let out = broadcast_shapes(&x, &target).ok_or(Rule::OperandShape("input"))?;
            if out.len() != target.len() {
                return Err(Rule::OperandShape("input"));
            }
            resolved.insert("shape", out.iter().map(|d| *d as i64).collect());
            Ok((out, resolved))
        }
        OnnxOperator::Gemm => {
            let b = shape(1).unwrap_or_default();
            let c = shape(2);
            let (&[m, k], &[b0, b1]) = (x.as_slice(), b.as_slice()) else {
                return Err(Rule::OperandRank("A"));
            };
            let transpose_b = record_int(schema, "transB") == Some(1);
            let (kb, n) = if transpose_b { (b1, b0) } else { (b0, b1) };
            if kb != k {
                return Err(Rule::OperandShape("B"));
            }
            let out = vec![m, n];
            if let Some(c) = c {
                // C broadcasts to the result, unidirectionally
                match broadcast_shapes(&c, &out) {
                    Some(joined) if joined == out => {}
                    _ => return Err(Rule::OperandShape("C")),
                }
            }
            Ok((out, resolved))
        }
        OnnxOperator::LayerNormalization => {
            let Some(&width) = x.last() else {
                return Err(Rule::OperandRank("X"));
            };
            for (position, name) in [(1, "Scale"), (2, "B")] {
                if let Some(operand) = shape(position)
                    && operand != [width]
                {
                    return Err(Rule::OperandShape(name));
                }
            }
            if shape(1).is_none() {
                return Err(Rule::OperandRank("Scale"));
            }
            Ok((x, resolved))
        }
        OnnxOperator::ReduceSum => {
            let Some(Folded::Ints(axes)) = folded.get("axes") else {
                return Err(Rule::OperandValue("axes"));
            };
            let rank = i64::try_from(x.len()).unwrap_or(0);
            if rank == 0 || axes.is_empty() || axes.len() > x.len() {
                return Err(Rule::OperandValue("axes"));
            }
            // the axes, normalised and ascending: the sum runs over them in that order (the last axis varies fastest)
            let mut at: Vec<usize> = Vec::with_capacity(axes.len());
            for axis in axes {
                if *axis < -rank || *axis >= rank {
                    return Err(Rule::OperandValue("axes"));
                }
                at.push(usize::try_from(if *axis < 0 { axis + rank } else { *axis }).unwrap_or(0));
            }
            at.sort_unstable();
            if at.windows(2).any(|pair| matches!(pair, [a, b] if a == b)) {
                return Err(Rule::OperandValue("axes"));
            }
            let keepdims = record_int(schema, "keepdims") == Some(1);
            let out: Vec<u64> = x
                .iter()
                .enumerate()
                .filter_map(|(axis, extent)| {
                    if at.contains(&axis) {
                        keepdims.then_some(1)
                    } else {
                        Some(*extent)
                    }
                })
                .collect();
            if out.is_empty() {
                return Err(Rule::ResultRank);
            }
            resolved.insert("axes", at.iter().map(|axis| *axis as i64).collect());
            Ok((out, resolved))
        }
        OnnxOperator::Tile => {
            let Some(Folded::Ints(repeats)) = folded.get("repeats") else {
                return Err(Rule::OperandValue("repeats"));
            };
            if repeats.len() != x.len() || x.len() > 4 || repeats.iter().any(|r| *r < 1) {
                return Err(Rule::OperandValue("repeats"));
            }
            let out = x
                .iter()
                .zip(repeats)
                .map(|(d, r)| d.checked_mul(*r as u64))
                .collect::<Option<Vec<_>>>()
                .ok_or(Rule::ResultExtent)?;
            Ok((out, resolved))
        }
        OnnxOperator::Pad => {
            let Some(Folded::Ints(pads)) = folded.get("pads") else {
                return Err(Rule::OperandValue("pads"));
            };
            if pads.len() != 2 * x.len() || x.len() > 4 || pads.iter().any(|p| *p < 0) {
                return Err(Rule::OperandValue("pads"));
            }
            match folded.get("constant_value") {
                Some(Folded::Floats(value))
                    if value.len() <= 1 && value.iter().all(|v| v.is_finite()) => {}
                _ => return Err(Rule::OperandValue("constant_value")),
            }
            let (before, after) = pads.split_at(x.len());
            let out = x
                .iter()
                .zip(before.iter().zip(after))
                .map(|(d, (b, a))| d.checked_add(*b as u64)?.checked_add(*a as u64))
                .collect::<Option<Vec<_>>>()
                .ok_or(Rule::ResultExtent)?;
            Ok((out, resolved))
        }
        OnnxOperator::Erf
        | OnnxOperator::Tanh
        | OnnxOperator::Sin
        | OnnxOperator::Cos
        | OnnxOperator::Exp
        | OnnxOperator::Reciprocal
        | OnnxOperator::Softplus
        | OnnxOperator::Clip => Ok((x, resolved)),
        OnnxOperator::Cast => match record_int(schema, "to") {
            Some(1 | 9) => Ok((x, resolved)),
            _ => Err(Rule::AttributeShape("to")),
        },
        // the slope broadcasts to the input (unidirectionally): the result is the input's shape
        OnnxOperator::PRelu => {
            let slope = shape(1).unwrap_or_default();
            match broadcast_shapes(&x, &slope) {
                Some(out) if out == x => Ok((x, resolved)),
                _ => Err(Rule::OperandShape("slope")),
            }
        }
        OnnxOperator::Equal => {
            let b = shape(1).unwrap_or_default();
            broadcast_shapes(&x, &b)
                .map(|out| (out, resolved))
                .ok_or(Rule::OperandShape("B"))
        }
        OnnxOperator::Where => {
            let (a, b) = (shape(1).unwrap_or_default(), shape(2).unwrap_or_default());
            broadcast_shapes(&x, &a)
                .and_then(|ab| broadcast_shapes(&ab, &b))
                .map(|out| (out, resolved))
                .ok_or(Rule::OperandShape("Y"))
        }
        OnnxOperator::Pow => {
            // the admitted subset: the exponent is the scalar 2.0 (then the node is `x * x`)
            match folded.get("exponent") {
                Some(Folded::Floats(values)) if values.as_slice() == [2.0] => Ok((x, resolved)),
                _ => Err(Rule::OperandValue("exponent")),
            }
        }
        OnnxOperator::Softmax => {
            let rank = i64::try_from(x.len()).unwrap_or(0);
            let axis = record_int(schema, "axis").unwrap_or(1);
            let axis = if axis < 0 { axis + rank } else { axis };
            // version 11: the last axis (opset 11 flattens at `axis`, the same only there); version 13: any one axis, which the
            // schedule's compile turns into a swap, the last-axis softmax and the swap back
            let admitted = if schema.entry().since >= 13 {
                (0..rank).contains(&axis)
            } else {
                rank > 0 && axis == rank - 1
            };
            if !admitted {
                return Err(Rule::AttributeShape("axis"));
            }
            Ok((x, resolved))
        }
        OnnxOperator::ReduceMean | OnnxOperator::ReduceMax => {
            let rank = i64::try_from(x.len()).unwrap_or(0);
            let axes = record_ints(schema, "axes").unwrap_or_default();
            // the mean over axes 2 and 3 of a value of four dimensions is the mean of each plane, which is GlobalAveragePool's: the
            // node is that one (its sum's order, its division), and the head names it so
            if schema.entry().operator == OnnxOperator::ReduceMean && rank == 4 && axes.len() == 2 {
                let mut plane: Vec<i64> = axes
                    .iter()
                    .map(|axis| if *axis < 0 { *axis + rank } else { *axis })
                    .collect();
                plane.sort_unstable();
                if plane == [2, 3] {
                    let mut out = x;
                    for extent in out.iter_mut().skip(2) {
                        *extent = 1;
                    }
                    resolved.insert(PLANE_MEAN, Vec::new());
                    return Ok((out, resolved));
                }
            }
            let (&[axis], true) = (axes.as_slice(), rank > 0) else {
                return Err(Rule::AttributeShape("axes"));
            };
            let axis = if axis < 0 { axis + rank } else { axis };
            if axis != rank - 1 {
                return Err(Rule::AttributeShape("axes"));
            }
            let mut out = x;
            if let Some(last) = out.last_mut() {
                *last = 1;
            }
            resolved.insert("axes", vec![axis]);
            Ok((out, resolved))
        }
        OnnxOperator::ArgMax => {
            let rank = i64::try_from(x.len()).unwrap_or(0);
            let axis = record_int(schema, "axis").unwrap_or(0);
            let axis = if axis < 0 { axis + rank } else { axis };
            if rank == 0 || axis != rank - 1 {
                return Err(Rule::AttributeShape("axis"));
            }
            let mut out = x;
            if let Some(last) = out.last_mut() {
                *last = 1;
            }
            Ok((out, resolved))
        }
        OnnxOperator::Unsqueeze => {
            let axes = axes_operand(schema, folded)
                .or_else(|| record_ints(schema, "axes"))
                .unwrap_or_default();
            let out_rank = x.len() + axes.len();
            if out_rank > 8 {
                return Err(Rule::ResultRank);
            }
            let rank = out_rank as i64;
            let mut inserted = vec![false; out_rank];
            let mut normalised = Vec::with_capacity(axes.len());
            for axis in &axes {
                let at = if *axis < 0 { *axis + rank } else { *axis };
                let slot = usize::try_from(at).ok().and_then(|at| inserted.get_mut(at));
                let Some(slot) = slot else {
                    return Err(Rule::AttributeShape("axes"));
                };
                if std::mem::replace(slot, true) {
                    return Err(Rule::AttributeShape("axes"));
                }
                normalised.push(at);
            }
            let mut source = x.iter();
            let out: Vec<u64> = inserted
                .iter()
                .map(|new| {
                    if *new {
                        1
                    } else {
                        source.next().copied().unwrap_or(1)
                    }
                })
                .collect();
            resolved.insert("axes", normalised);
            Ok((out, resolved))
        }
        OnnxOperator::Squeeze => {
            let rank = i64::try_from(x.len()).unwrap_or(0);
            // opset 13: `axes` an input; absent, every extent of 1 goes
            let axes = axes_operand(schema, folded)
                .or_else(|| record_ints(schema, "axes"))
                .unwrap_or_else(|| {
                    x.iter()
                        .enumerate()
                        .filter(|(_, d)| **d == 1)
                        .map(|(i, _)| i as i64)
                        .collect()
                });
            let mut drop = vec![false; x.len()];
            let mut normalised = Vec::with_capacity(axes.len());
            for axis in &axes {
                let at = if *axis < 0 { *axis + rank } else { *axis };
                let slot = usize::try_from(at).ok().and_then(|at| drop.get_mut(at));
                let Some(slot) = slot else {
                    return Err(Rule::AttributeShape("axes"));
                };
                if std::mem::replace(slot, true) {
                    return Err(Rule::AttributeShape("axes"));
                }
                if x.get(at as usize).copied() != Some(1) {
                    return Err(Rule::OperandShape("data"));
                }
                normalised.push(at);
            }
            let out: Vec<u64> = x
                .iter()
                .zip(&drop)
                .filter(|(_, dropped)| !**dropped)
                .map(|(d, _)| *d)
                .collect();
            resolved.insert("axes", normalised);
            Ok((out, resolved))
        }
        OnnxOperator::MatMul => {
            let b = shape(1).unwrap_or_default();
            if !(2..=4).contains(&x.len()) {
                return Err(Rule::OperandRank("A"));
            }
            if !(2..=4).contains(&b.len()) {
                return Err(Rule::OperandRank("B"));
            }
            let (a_batch, a_mat) = x.split_at(x.len() - 2);
            let (b_batch, b_mat) = b.split_at(b.len() - 2);
            let (&[m, k], &[k2, n]) = (a_mat, b_mat) else {
                return Err(Rule::OperandShape("B"));
            };
            if k != k2 {
                return Err(Rule::OperandShape("B"));
            }
            let rank = a_batch.len().max(b_batch.len());
            let pad = |d: &[u64]| {
                let mut out = vec![1_u64; rank - d.len()];
                out.extend_from_slice(d);
                out
            };
            let mut out = Vec::with_capacity(rank + 2);
            for (p, q) in pad(a_batch).into_iter().zip(pad(b_batch)) {
                if p != q && p != 1 && q != 1 {
                    return Err(Rule::OperandShape("B"));
                }
                out.push(p.max(q));
            }
            out.extend([m, n]);
            Ok((out, resolved))
        }
        OnnxOperator::BatchNormalization => {
            if x.len() < 2 {
                return Err(Rule::OperandRank("X"));
            }
            let channels = x.get(1).copied().unwrap_or(0);
            for (position, operand) in [(1, "scale"), (2, "B"), (3, "mean"), (4, "var")] {
                match shape(position) {
                    Some(parameter) if parameter.len() != 1 => {
                        return Err(Rule::OperandRank(operand));
                    }
                    Some(parameter) if parameter.first().copied() != Some(channels) => {
                        return Err(Rule::OperandShape(operand));
                    }
                    Some(_) => {}
                    None => return Err(Rule::OperandShape(operand)),
                }
            }
            Ok((x, resolved))
        }
        OnnxOperator::GlobalAveragePool => {
            if x.len() != 4 {
                return Err(Rule::OperandRank("X"));
            }
            Ok((
                vec![
                    x.first().copied().unwrap_or(0),
                    x.get(1).copied().unwrap_or(0),
                    1,
                    1,
                ],
                resolved,
            ))
        }
        OnnxOperator::ConvTranspose => {
            if x.len() != 4 {
                return Err(Rule::OperandRank("X"));
            }
            let w = shape(1).unwrap_or_default();
            if w.len() != 4 {
                return Err(Rule::OperandRank("W"));
            }
            if shape(2).as_ref().is_some_and(|b| b.len() != 1) {
                return Err(Rule::OperandRank("B"));
            }
            if w.first().copied() != x.get(1).copied() {
                return Err(Rule::OperandShape("W"));
            }
            let m = w.get(1).copied().unwrap_or(0);
            if shape(2).is_some_and(|b| b.first().copied() != Some(m)) {
                return Err(Rule::OperandShape("B"));
            }
            let mut lists: BTreeMap<&str, Option<Vec<i64>>> = BTreeMap::new();
            for name in [
                "dilations",
                "kernel_shape",
                "output_padding",
                "pads",
                "strides",
            ] {
                let value = record_ints(schema, name);
                if value
                    .as_ref()
                    .is_some_and(|values| values.len() as u64 != list_rule(schema, name))
                {
                    return Err(Rule::AttributeShape(name));
                }
                lists.insert(name, value);
            }
            let list = |name: &str| lists.get(name).cloned().flatten();
            let w_kernel: Vec<i64> = w
                .get(2..)
                .unwrap_or(&[])
                .iter()
                .map(|d| i64::try_from(*d).unwrap_or(i64::MAX))
                .collect();
            if let Some(kernel) = list("kernel_shape")
                && kernel != w_kernel
            {
                return Err(Rule::AttributeShape("kernel_shape"));
            }
            let strides = list("strides").unwrap_or_else(|| vec![1, 1]);
            // the admitted subset: the kernel is the stride, so no two input pixels write the same output pixel
            if strides != w_kernel {
                return Err(Rule::AttributeShape("strides"));
            }
            let (kh, kw) = (
                w.get(2).copied().unwrap_or(0),
                w.get(3).copied().unwrap_or(0),
            );
            let out = vec![
                x.first().copied().unwrap_or(0),
                m,
                x.get(2)
                    .copied()
                    .and_then(|h| h.checked_mul(kh))
                    .ok_or(Rule::ResultExtent)?,
                x.get(3)
                    .copied()
                    .and_then(|v| v.checked_mul(kw))
                    .ok_or(Rule::ResultExtent)?,
            ];
            resolved.insert("dilations", list("dilations").unwrap_or_else(|| vec![1, 1]));
            resolved.insert("kernel_shape", w_kernel);
            resolved.insert(
                "output_padding",
                list("output_padding").unwrap_or_else(|| vec![0, 0]),
            );
            resolved.insert("pads", list("pads").unwrap_or_else(|| vec![0, 0, 0, 0]));
            resolved.insert("strides", strides);
            Ok((out, resolved))
        }
        // the embedding lookup (version 7): a float table `[V, D]` by `int64` indices of rank one to three gives the indices' shape then the row; an
        // integer table is a shape value the fold took, so what reaches here is the table of a model
        OnnxOperator::Gather => {
            let indices = shape(1).ok_or(Rule::OperandRank("indices"))?;
            if x.len() != 2 {
                return Err(Rule::OperandRank("data"));
            }
            if indices.is_empty() || indices.len() > 3 {
                return Err(Rule::OperandRank("indices"));
            }
            let mut out = indices;
            out.extend_from_slice(x.get(1..).unwrap_or(&[]));
            Ok((out, resolved))
        }
        // folded before inference: a node of this reaches here only through a fold that did not happen
        OnnxOperator::Shape => Err(Rule::OperandValue("data")),
        OnnxOperator::Concat => {
            let rank = i64::try_from(x.len()).unwrap_or(0);
            let axis = record_int(schema, "axis").unwrap_or(0);
            if rank == 0 || axis < -rank || axis >= rank {
                return Err(Rule::AttributeShape("axis"));
            }
            let axis = usize::try_from(if axis < 0 { axis + rank } else { axis }).unwrap_or(0);
            let mut total = 0_u64;
            for operand in shapes.iter().flatten() {
                if operand.len() != x.len()
                    || operand
                        .iter()
                        .zip(&x)
                        .enumerate()
                        .any(|(a, (p, q))| a != axis && p != q)
                {
                    return Err(Rule::OperandShape("inputs"));
                }
                let extent = operand
                    .get(axis)
                    .copied()
                    .ok_or(Rule::OperandShape("inputs"))?;
                total = total.checked_add(extent).ok_or(Rule::ResultExtent)?;
            }
            let mut out = x;
            *out.get_mut(axis).ok_or(Rule::AttributeShape("axis"))? = total;
            if total == 0 {
                return Err(Rule::ResultExtent);
            }
            Ok((out, resolved))
        }
        OnnxOperator::Slice => {
            let list = |name: &str| match folded.get(name) {
                Some(Folded::Ints(values)) => values.clone(),
                _ => Vec::new(),
            };
            let (starts, ends, axes, steps) =
                (list("starts"), list("ends"), list("axes"), list("steps"));
            if starts.is_empty() {
                return Err(Rule::OperandValue("starts"));
            }
            if ends.len() != starts.len() {
                return Err(Rule::OperandValue("ends"));
            }
            if axes.len() != starts.len() {
                return Err(Rule::OperandValue("axes"));
            }
            if steps.len() != starts.len() || steps.contains(&0) {
                return Err(Rule::OperandValue("steps"));
            }
            let rank = i64::try_from(x.len()).unwrap_or(0);
            let mut out = x.clone();
            let mut seen = vec![false; x.len()];
            for (((start, end), axis), step) in starts.iter().zip(&ends).zip(&axes).zip(&steps) {
                if *axis < -rank || *axis >= rank {
                    return Err(Rule::OperandValue("axes"));
                }
                let axis =
                    usize::try_from(if *axis < 0 { *axis + rank } else { *axis }).unwrap_or(0);
                let (Some(seen_axis), Some(dim), Some(slot)) =
                    (seen.get_mut(axis), x.get(axis), out.get_mut(axis))
                else {
                    return Err(Rule::OperandValue("axes"));
                };
                if std::mem::replace(seen_axis, true) {
                    return Err(Rule::OperandValue("axes"));
                }
                let dim = i64::try_from(*dim).unwrap_or(i64::MAX);
                *slot = slice_extent(dim, *start, *end, *step);
            }
            if out.contains(&0) {
                return Err(Rule::ResultExtent);
            }
            Ok((out, resolved))
        }
        OnnxOperator::Add | OnnxOperator::Mul | OnnxOperator::Sub | OnnxOperator::Div => {
            let b = shape(1).unwrap_or_default();
            let rank = x.len().max(b.len());
            let pad = |s: &[u64]| {
                let mut padded = vec![1u64; rank - s.len()];
                padded.extend_from_slice(s);
                padded
            };
            let mut out = Vec::with_capacity(rank);
            for (p, q) in pad(&x).into_iter().zip(pad(&b)) {
                if p != q && p != 1 && q != 1 {
                    return Err(Rule::OperandShape("B"));
                }
                out.push(p.max(q));
            }
            Ok((out, resolved))
        }
        OnnxOperator::Conv | OnnxOperator::MaxPool | OnnxOperator::AveragePool => {
            let conv = operator == OnnxOperator::Conv;
            // the wider Conv-11 (ADR-0045 amendment of 2026-11-01) also takes one spatial axis: [N, C, W] with a [M, C/g, k] weight
            let ranks: &[usize] = if conv && tenta_ir::onnx_schema::is_conv_s2(schema.entry()) {
                &[3, 4]
            } else {
                &[4]
            };
            if !ranks.contains(&x.len()) {
                return Err(Rule::OperandRank("X"));
            }
            let spatial = x.len() - 2;
            let w = shape(1).unwrap_or_default();
            let bias = shape(2);
            if conv {
                if w.len() != x.len() {
                    return Err(Rule::OperandRank("W"));
                }
                if bias.as_ref().is_some_and(|b| b.len() != 1) {
                    return Err(Rule::OperandRank("B"));
                }
            }
            let mut lists: BTreeMap<&str, Option<Vec<i64>>> = BTreeMap::new();
            for name in LIST_ORDER {
                let value = record_ints(schema, name);
                let want = if name == "pads" { 2 * spatial } else { spatial } as u64;
                if value
                    .as_ref()
                    .is_some_and(|values| values.len() as u64 != want)
                {
                    return Err(Rule::AttributeShape(name));
                }
                lists.insert(name, value);
            }
            let list = |name: &str| lists.get(name).cloned().flatten();
            let (kernel, channels): (Vec<i64>, u64) = if conv {
                let group = u64::try_from(record_int(schema, "group").unwrap_or(1)).unwrap_or(0);
                let (c, m) = (
                    x.get(1).copied().unwrap_or(0),
                    w.first().copied().unwrap_or(0),
                );
                if group == 0
                    || c % group != 0
                    || w.get(1).copied() != Some(c / group)
                    || m % group != 0
                {
                    return Err(Rule::OperandShape("W"));
                }
                let w_kernel: Vec<i64> = w
                    .get(2..)
                    .unwrap_or(&[])
                    .iter()
                    .map(|d| i64::try_from(*d).unwrap_or(i64::MAX))
                    .collect();
                if let Some(kernel) = list("kernel_shape")
                    && kernel != w_kernel
                {
                    return Err(Rule::AttributeShape("kernel_shape"));
                }
                if bias.as_ref().is_some_and(|b| b.first().copied() != Some(m)) {
                    return Err(Rule::OperandShape("B"));
                }
                (list("kernel_shape").unwrap_or(w_kernel), m)
            } else {
                (
                    list("kernel_shape").unwrap_or_default(),
                    x.get(1).copied().unwrap_or(0),
                )
            };
            let dilations = list("dilations").unwrap_or_else(|| vec![1; spatial]);
            let pads = list("pads").unwrap_or_else(|| vec![0; 2 * spatial]);
            let strides = list("strides").unwrap_or_else(|| vec![1; spatial]);
            let mut out = vec![x.first().copied().unwrap_or(0), channels];
            for axis in 0..spatial {
                let at = |values: &[i64], index: usize| values.get(index).copied().unwrap_or(0);
                let extent = i64::try_from(x.get(2 + axis).copied().unwrap_or(0))
                    .map_err(|_| Rule::ResultExtent)?;
                let window = at(&dilations, axis)
                    .checked_mul(at(&kernel, axis) - 1)
                    .and_then(|v| v.checked_add(1))
                    .ok_or(Rule::ResultExtent)?;
                let span = extent
                    .checked_add(at(&pads, axis))
                    .and_then(|v| v.checked_add(at(&pads, axis + spatial)))
                    .and_then(|v| v.checked_sub(window))
                    .ok_or(Rule::ResultExtent)?;
                if span < 0 {
                    return Err(Rule::ResultExtent);
                }
                let stride = at(&strides, axis).max(1);
                out.push(u64::try_from(span / stride + 1).map_err(|_| Rule::ResultExtent)?);
            }
            resolved.insert("dilations", dilations);
            resolved.insert("kernel_shape", kernel);
            resolved.insert("pads", pads);
            resolved.insert("strides", strides);
            Ok((out, resolved))
        }
        OnnxOperator::Transpose => {
            let perm =
                record_ints(schema, "perm").unwrap_or_else(|| (0..x.len() as i64).rev().collect());
            if perm.len() != x.len() || perm.len() as u64 > list_rule(schema, "perm") {
                return Err(Rule::AttributeShape("perm"));
            }
            let out = perm
                .iter()
                .map(|axis| {
                    usize::try_from(*axis)
                        .ok()
                        .and_then(|axis| x.get(axis).copied())
                        .unwrap_or(0)
                })
                .collect();
            resolved.insert("perm", perm);
            Ok((out, resolved))
        }
        OnnxOperator::Reshape => {
            let Some(Folded::Ints(target)) = folded.get("shape") else {
                return Err(Rule::OperandValue("shape"));
            };
            if target.len() > 8 {
                return Err(Rule::ResultRank);
            }
            if target.iter().filter(|d| **d == -1).count() > 1 || target.iter().any(|d| *d < -1) {
                return Err(Rule::OperandValue("shape"));
            }
            if target
                .iter()
                .enumerate()
                .any(|(i, d)| *d == 0 && i >= x.len())
            {
                return Err(Rule::OperandValue("shape"));
            }
            let total = element_count(&x).ok_or(Rule::ResultExtent)?;
            let mut known = 1u64;
            for (index, d) in target.iter().enumerate() {
                let factor = match d {
                    -1 => continue,
                    0 => x.get(index).copied().unwrap_or(0),
                    other => u64::try_from(*other).unwrap_or(0),
                };
                known = known
                    .checked_mul(factor)
                    .ok_or(Rule::OperandValue("shape"))?;
            }
            let inferred = if target.contains(&-1) {
                if known == 0 || total % known != 0 {
                    return Err(Rule::OperandValue("shape"));
                }
                total / known
            } else {
                if known != total {
                    return Err(Rule::OperandValue("shape"));
                }
                0
            };
            let out = target
                .iter()
                .enumerate()
                .map(|(index, d)| match d {
                    -1 => inferred,
                    0 => x.get(index).copied().unwrap_or(0),
                    other => u64::try_from(*other).unwrap_or(0),
                })
                .collect();
            Ok((out, resolved))
        }
        OnnxOperator::Resize => {
            let floats = |name: &str| match folded.get(name) {
                Some(Folded::Floats(values)) => values.clone(),
                _ => Vec::new(),
            };
            let (roi, scales) = (floats("roi"), floats("scales"));
            if !(roi.is_empty() || roi.len() == 2 * x.len()) || !roi.iter().all(|v| v.is_finite()) {
                return Err(Rule::OperandValue("roi"));
            }
            if scales.len() != x.len() || !scales.iter().all(|s| s.is_finite() && *s > 0.0) {
                return Err(Rule::OperandValue("scales"));
            }
            let mut out = Vec::with_capacity(x.len());
            for (d, s) in x.iter().zip(&scales) {
                // floor(d · scale), the f64 product of the f32 scale, below 2^64 before conversion
                let product = (*d as f64) * f64::from(*s);
                if product.is_nan() || product >= 18_446_744_073_709_551_616.0 {
                    return Err(Rule::ResultExtent);
                }
                out.push(product.floor() as u64);
            }
            Ok((out, resolved))
        }
    }
}

/// The node's artifact record (contract §4.3): schema attribute order with prose defaults
/// resolved, then the folded operands.
fn fields_of(
    schema: &OnnxNodeSchema,
    resolved: &BTreeMap<&'static str, Vec<i64>>,
    folded: &BTreeMap<&'static str, Folded>,
) -> Vec<OnnxGraphField> {
    let entry = schema.entry();
    // a Flatten's record is the Reshape's its head names: the shape the rule computed, and no `axis`
    if entry.operator == OnnxOperator::Flatten {
        return resolved
            .get(FLATTEN_SHAPE)
            .map(|shape| OnnxGraphField::Ints(shape.clone()))
            .into_iter()
            .collect();
    }
    // a ReduceMean of a plane is the GlobalAveragePool its head names, whose record holds no field
    if resolved.contains_key(PLANE_MEAN) {
        return Vec::new();
    }
    let mut fields = Vec::new();
    for (attribute, value) in entry.attributes.iter().zip(schema.record().values()) {
        if let Some(values) = resolved.get(attribute.name) {
            fields.push(OnnxGraphField::Ints(values.clone()));
            continue;
        }
        match value {
            OnnxNormalizedValue::Float(value) => {
                fields.push(OnnxGraphField::Float(value.to_bits()))
            }
            OnnxNormalizedValue::Int(value) => fields.push(OnnxGraphField::Int(*value)),
            OnnxNormalizedValue::Ints(values) => fields.push(OnnxGraphField::Ints(values.clone())),
            OnnxNormalizedValue::Choice(choice) => {
                fields.push(OnnxGraphField::Spelling(spelling(*choice).to_owned()));
            }
            OnnxNormalizedValue::Tensor { .. }
            | OnnxNormalizedValue::SparseTensor
            | OnnxNormalizedValue::Default => {}
        }
    }
    let fill = (entry.operator == OnnxOperator::ConstantOfShape)
        .then(|| folded.get("value"))
        .flatten();
    for (_, name) in folded_positions(entry.operator) {
        // a folded operand the node's rules normalised (Squeeze-13 and Unsqueeze-13 `axes`) is written normalised, as the opset 11 record is
        if entry.attribute_index(name).is_none()
            && let Some(values) = resolved.get(name)
        {
            fields.push(OnnxGraphField::Ints(values.clone()));
            continue;
        }
        match folded.get(name) {
            Some(Folded::Ints(values)) => fields.push(OnnxGraphField::Ints(values.clone())),
            Some(Folded::Floats(values)) => {
                fields.push(OnnxGraphField::Floats(
                    values.iter().map(|v| v.to_bits()).collect(),
                ));
            }
            None => {}
        }
    }
    if let Some(Folded::Floats(values)) = fill {
        fields.push(OnnxGraphField::Floats(
            values.iter().map(|v| v.to_bits()).collect(),
        ));
    }
    fields
}

/// Whether a Conv record (`auto_pad`, `dilations`, `group`, `kernel_shape`, `pads`, `strides`) is within `conv-11-s1-v1`: two spatial axes, unit dilations.
fn conv_within_s1(fields: &[OnnxGraphField]) -> bool {
    matches!(
        (fields.get(1), fields.get(3)),
        (Some(OnnxGraphField::Ints(dilations)), Some(OnnxGraphField::Ints(kernel)))
            if kernel.len() == 2 && dilations.iter().all(|d| *d == 1)
    )
}

/// Whether a Resize record (`coordinate_transformation_mode`, `cubic_coeff_a`, `exclude_outside`, `extrapolation_value`, `mode`, ...) is
/// the linear one, which only the wider Resize-11 of version 8 holds.
fn resize_is_linear(fields: &[OnnxGraphField]) -> bool {
    matches!(fields.get(4), Some(OnnxGraphField::Spelling(mode)) if mode == "linear")
}

/// The first profile version whose head holds a constant list node.
const CONSTANT_LIST_PROFILE: u32 = 7;

/// The entry a head of `profile` names for a kept node resolved to `entry`: the wider Conv-11 stands for version 1's below version 6, and
/// [`head_entry`] names a Resize by the entry of the head's version.
fn head_entry_of(
    profile: &ProfileDescriptor,
    entry: &'static tenta_ir::onnx_schema::OnnxSchemaEntry,
) -> &'static tenta_ir::onnx_schema::OnnxSchemaEntry {
    if tenta_ir::onnx_schema::is_conv_s2(entry) && profile.version < 6 {
        tenta_ir::onnx_schema::conv_s1_entry()
    } else if let Some(equivalent) = tenta_ir::onnx_schema::head_equivalent(entry) {
        equivalent
    } else {
        head_entry(entry, profile.version)
    }
}

/// A node kept after elimination, with what the artifact needs.
struct Kept<'d> {
    node: usize,
    document: &'d NodeDocument<'d>,
    schema: OnnxNodeSchema,
    fields: Vec<OnnxGraphField>,
    /// `(operand position, name)` of the present data operands.
    data: Vec<(usize, &'d str)>,
    /// A constant list node: the head names Constant-11 for it, whatever node of the source it stands for.
    list: bool,
    /// A ReduceMean of a plane: the head names GlobalAveragePool-1 for it.
    plane_mean: bool,
}

impl Kept<'_> {
    /// The schema entry the head names for the node.
    fn entry(&self) -> &'static tenta_ir::onnx_schema::OnnxSchemaEntry {
        if self.list {
            tenta_ir::onnx_schema::ONNX_SCHEMA_TABLE
                .iter()
                .find(|entry| entry.operator == OnnxOperator::Constant)
                .unwrap_or(self.schema.entry())
        } else if self.plane_mean {
            tenta_ir::onnx_schema::ONNX_SCHEMA_TABLE
                .iter()
                .find(|entry| entry.operator == OnnxOperator::GlobalAveragePool)
                .unwrap_or(self.schema.entry())
        } else {
            self.schema.entry()
        }
    }
}

/// Everything phase `Inference` hands to phase `GraphArtifact`.
struct Inferred<'d, 'source> {
    request: Vec<&'d str>,
    env: BTreeMap<&'d str, Value<'d, 'source>>,
    kept: Vec<Kept<'d>>,
    outputs: Vec<&'d str>,
}

// ---- shape values (ADR-0045 amendment of 2026-11-01, fold-only entries) ------------------------------

/// The longest integer vector the folder keeps: a shape value of at most eight elements.
const FOLD_MAX_ELEMENTS: u64 = 8;
const ONNX_INT32: u32 = 6;

/// Why a node of the fold-only kind did not fold to a constant.
enum FoldFailure {
    NotConstant(&'static str),
    Element(&'static str),
    Rank(&'static str),
    Value(&'static str),
    Attribute(&'static str),
}

/// A folded shape value: its elements, shape and element type.
type FoldedValue = IntTensor;

impl From<int_fold::Fail> for FoldFailure {
    fn from(fail: int_fold::Fail) -> Self {
        match fail {
            int_fold::Fail::Element(operand) => Self::Element(operand),
            int_fold::Fail::Rank(operand) => Self::Rank(operand),
            int_fold::Fail::Value(operand) => Self::Value(operand),
            int_fold::Fail::Attribute(attribute) => Self::Attribute(attribute),
        }
    }
}

/// The refusal a failed fold is: it names the node and the operand.
fn fold_refusal(failure: FoldFailure, node: u64, op_type: &str) -> OnnxInferenceRefusal {
    let op_type = op_type.to_owned();
    match failure {
        FoldFailure::NotConstant(operand) => OnnxInferenceRefusal::ShapeOperandNotConstant {
            node,
            op_type,
            operand,
        },
        FoldFailure::Element(operand) => OnnxInferenceRefusal::ElementType {
            node,
            op_type,
            operand,
        },
        FoldFailure::Rank(operand) => OnnxInferenceRefusal::OperandRank {
            node,
            op_type,
            operand,
        },
        FoldFailure::Value(operand) => OnnxInferenceRefusal::OperandValue {
            node,
            op_type,
            operand,
        },
        FoldFailure::Attribute(attribute) => OnnxInferenceRefusal::AttributeShape {
            node,
            op_type,
            attribute,
        },
    }
}

/// Whether a value is an integer constant the evaluator can read: a vector a fold left, or an `int32` or `int64` tensor of the file.
fn is_int_const(value: &Value<'_, '_>) -> bool {
    value.ints.is_some()
        || (value.constant.is_some() && matches!(value.dtype, ONNX_INT32 | ONNX_INT64))
}

/// An operand as the evaluator's tensor: more than 1,024 elements (or rank above four) is refused naming the operand.
fn int_tensor(
    value: &Value<'_, '_>,
    materialized: &mut Materialized,
    operand: &'static str,
) -> Result<IntTensor, FoldFailure> {
    let big = value.ints.is_none()
        && value.constant.is_some()
        && (value.dims.len() > int_fold::MAX_FOLD_RANK
            || element_count(&value.dims).is_none_or(|n| n > int_fold::MAX_ELEMENTS as u64));
    if big {
        return Err(FoldFailure::Value(operand));
    }
    let ints = int_operand(value, materialized).ok_or(FoldFailure::NotConstant(operand))?;
    Ok(IntTensor::new(ints, value.dims.clone(), value.dtype)?)
}

/// An operand's integer elements: the vector a fold left, or a constant tensor of at most 1,024 `int32` or `int64`
/// elements (rank four) read once, its bytes admitted before and given back after.
fn int_operand(value: &Value<'_, '_>, materialized: &mut Materialized) -> Option<Vec<i64>> {
    if let Some(ints) = &value.ints {
        return Some(ints.clone());
    }
    let tensor = value.constant?;
    if !matches!(value.dtype, ONNX_INT32 | ONNX_INT64) || value.dims.len() > int_fold::MAX_FOLD_RANK
    {
        return None;
    }
    let elements = element_count(tensor.shape()).filter(|n| *n <= int_fold::MAX_ELEMENTS as u64)?;
    let width: u64 = if value.dtype == ONNX_INT64 { 8 } else { 4 };
    let length = elements * width;
    let payload = if is_typed(tensor) { length } else { 0 };
    if !materialized.admit(length + payload) {
        return None;
    }
    let read = tensor_bytes(tensor, length).map(|bytes| {
        if width == 8 {
            ints_of(&bytes)
        } else {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| i64::from(i32::from_le_bytes(*chunk)))
                .collect()
        }
    });
    materialized.release(length + payload);
    read
}

/// The axes of a Squeeze or Unsqueeze being folded: the attribute of the opset 11 entries, or the constant `axes` operand of the opset 13 ones.
fn fold_axes(
    schema: &OnnxNodeSchema,
    operand: Option<&Value<'_, '_>>,
    materialized: &mut Materialized,
) -> Option<Vec<i64>> {
    if schema.entry().since < 13 {
        return record_ints(schema, "axes");
    }
    operand.and_then(|value| int_operand(value, materialized))
}

/// The index `value` names in a vector of `len` elements: a negative one counts from the end.
fn wrapped(value: i64, len: usize) -> Option<usize> {
    let len = i64::try_from(len).ok()?;
    let at = if value < 0 {
        value.checked_add(len)?
    } else {
        value
    };
    usize::try_from(at).ok().filter(|at| (*at as i64) < len)
}

/// Folds a node of the fold-only kind (`Shape`, `Gather`, `Unsqueeze`), or a `Concat` or `Slice` with an operand a fold left,
/// into a constant; `Ok(None)` for any other node. Everything is host integer arithmetic on vectors of at most eight elements.
fn fold_shape_value<'d, 'source>(
    operator: OnnxOperator,
    schema: &OnnxNodeSchema,
    inputs: &[&'d str],
    env: &BTreeMap<&'d str, Value<'d, 'source>>,
    materialized: &mut Materialized,
) -> Result<Option<FoldedValue>, FoldFailure> {
    let value_of = |position: usize| {
        inputs
            .get(position)
            .copied()
            .filter(|name| !name.is_empty())
            .and_then(|name| env.get(name))
    };
    match operator {
        OnnxOperator::Shape => {
            let data = value_of(0).ok_or(FoldFailure::NotConstant("data"))?;
            let ints: Vec<i64> = data
                .dims
                .iter()
                .map(|d| i64::try_from(*d).map_err(|_| FoldFailure::Value("data")))
                .collect::<Result<_, _>>()?;
            if data.dims.len() as u64 > FOLD_MAX_ELEMENTS {
                return Err(FoldFailure::Rank("data"));
            }
            let dims = vec![ints.len() as u64];
            Ok(Some(FoldedValue {
                ints,
                dims,
                dtype: ONNX_INT64,
            }))
        }
        OnnxOperator::Gather => {
            let data = value_of(0).ok_or(FoldFailure::NotConstant("data"))?;
            let indices = value_of(1).ok_or(FoldFailure::NotConstant("indices"))?;
            // a Gather of a float table is an executable node (the embedding lookup); only an integer constant folds
            if !is_int_const(data) {
                return Ok(None);
            }
            if record_int(schema, "axis").unwrap_or(0) != 0 {
                return Err(FoldFailure::Attribute("axis"));
            }
            let data = int_tensor(data, materialized, "data")?;
            let picks = int_tensor(indices, materialized, "indices")?;
            Ok(Some(int_fold::gather(&data, &picks)?))
        }
        OnnxOperator::Unsqueeze => {
            let data = value_of(0).ok_or(FoldFailure::NotConstant("data"))?;
            // an Unsqueeze of an activation is an executable node, not a shape value to fold
            let Some(ints) = int_operand(data, materialized) else {
                return Ok(None);
            };
            let axes = fold_axes(schema, value_of(1), materialized)
                .ok_or(FoldFailure::Attribute("axes"))?;
            let out_rank = data.dims.len() + axes.len();
            if out_rank > int_fold::MAX_FOLD_RANK {
                return Err(FoldFailure::Rank("data"));
            }
            let mut inserted = vec![false; out_rank];
            for axis in &axes {
                let at = wrapped(*axis, out_rank).ok_or(FoldFailure::Attribute("axes"))?;
                let slot = inserted.get_mut(at).ok_or(FoldFailure::Attribute("axes"))?;
                if std::mem::replace(slot, true) {
                    return Err(FoldFailure::Attribute("axes"));
                }
            }
            let mut source = data.dims.iter();
            let dims = inserted
                .iter()
                .map(|new| {
                    if *new {
                        1
                    } else {
                        source.next().copied().unwrap_or(1)
                    }
                })
                .collect();
            Ok(Some(FoldedValue {
                ints,
                dims,
                dtype: data.dtype,
            }))
        }
        OnnxOperator::Squeeze => {
            let data = value_of(0).ok_or(FoldFailure::NotConstant("data"))?;
            // a Squeeze of an activation is an executable node; only a shape value folds
            let Some(ints) = int_operand(data, materialized) else {
                return Ok(None);
            };
            let axes = fold_axes(schema, value_of(1), materialized).unwrap_or_else(|| {
                // a Squeeze-13 that names none drops every extent of 1
                data.dims
                    .iter()
                    .enumerate()
                    .filter(|(_, d)| **d == 1)
                    .map(|(i, _)| i as i64)
                    .collect()
            });
            let mut drop = vec![false; data.dims.len()];
            for axis in &axes {
                let at = wrapped(*axis, data.dims.len()).ok_or(FoldFailure::Attribute("axes"))?;
                let slot = drop.get_mut(at).ok_or(FoldFailure::Attribute("axes"))?;
                if std::mem::replace(slot, true) || data.dims.get(at).copied() != Some(1) {
                    return Err(FoldFailure::Attribute("axes"));
                }
            }
            let dims = data
                .dims
                .iter()
                .zip(&drop)
                .filter(|(_, dropped)| !**dropped)
                .map(|(d, _)| *d)
                .collect();
            Ok(Some(FoldedValue {
                ints,
                dims,
                dtype: data.dtype,
            }))
        }
        // Integer arithmetic on constants (ADR-0045 amendments of 2026-11-01, shape values and static integer subgraphs): the numpy broadcast over
        // `int32` or `int64`, `Div` truncating toward zero, an overflow or a division by zero a refusal naming the node.
        OnnxOperator::Add
        | OnnxOperator::Sub
        | OnnxOperator::Mul
        | OnnxOperator::Div
        | OnnxOperator::Pow => {
            let a = value_of(0).ok_or(FoldFailure::NotConstant("A"))?;
            let b = value_of(1).ok_or(FoldFailure::NotConstant("B"))?;
            if !(is_int_const(a) && is_int_const(b)) {
                if a.ints.is_some() || b.ints.is_some() {
                    // a shape value beside an activation: the type is what is wrong with it
                    return Err(FoldFailure::Element(if is_int_const(a) {
                        "B"
                    } else {
                        "A"
                    }));
                }
                return Ok(None);
            }
            let left = int_tensor(a, materialized, "A")?;
            let right = int_tensor(b, materialized, "B")?;
            let op = match operator {
                OnnxOperator::Add => IntArithmetic::Add,
                OnnxOperator::Sub => IntArithmetic::Sub,
                OnnxOperator::Mul => IntArithmetic::Mul,
                OnnxOperator::Pow => IntArithmetic::Pow,
                _ => IntArithmetic::Div,
            };
            Ok(Some(int_fold::arithmetic(op, &left, &right)?))
        }
        // Cast, Clip, Equal and Where on shape values (ADR-0045 amendment of 2026-11-01): the index arithmetic of an attention head. A bool is
        // 0 or 1 under the dtype code of ONNX bool. Anything with an activation (no vector) is an executable node.
        OnnxOperator::Cast => {
            let data = value_of(0).ok_or(FoldFailure::NotConstant("input"))?;
            if !is_int_const(data) {
                return Ok(None);
            }
            let tensor = int_tensor(data, materialized, "input")?;
            match record_int(schema, "to") {
                Some(6) => Ok(Some(int_fold::cast_int(&tensor, int_fold::INT32)?)),
                Some(7) => Ok(Some(int_fold::cast_int(&tensor, int_fold::INT64)?)),
                Some(9) => Ok(Some(IntTensor::new(
                    tensor.ints.iter().map(|v| i64::from(*v != 0)).collect(),
                    tensor.dims,
                    ONNX_BOOL,
                )?)),
                // the constant list node (the caller keeps it)
                Some(1) => Ok(None),
                _ => Err(FoldFailure::Attribute("to")),
            }
        }
        OnnxOperator::Clip => {
            let data = value_of(0).ok_or(FoldFailure::NotConstant("input"))?;
            if data.ints.is_none() {
                return Ok(None);
            }
            let bound =
                |position: usize, operand: &'static str, materialized: &mut Materialized| {
                    value_of(position)
                        .map(|v| {
                            let vector = int_operand(v, materialized)
                                .ok_or(FoldFailure::NotConstant(operand))?;
                            match vector.as_slice() {
                                [one] => Ok(*one),
                                _ => Err(FoldFailure::Rank(operand)),
                            }
                        })
                        .transpose()
                };
            let low = bound(1, "min", materialized)?;
            let high = bound(2, "max", materialized)?;
            let vector =
                int_operand(data, materialized).ok_or(FoldFailure::NotConstant("input"))?;
            let ints = vector
                .iter()
                .map(|v| {
                    let v = low.map_or(*v, |low| (*v).max(low));
                    high.map_or(v, |high| v.min(high))
                })
                .collect();
            Ok(Some(FoldedValue {
                ints,
                dims: data.dims.clone(),
                dtype: data.dtype,
            }))
        }
        OnnxOperator::Equal => {
            let a = value_of(0).ok_or(FoldFailure::NotConstant("A"))?;
            let b = value_of(1).ok_or(FoldFailure::NotConstant("B"))?;
            if a.ints.is_none() && b.ints.is_none() {
                return Ok(None);
            }
            if a.dims.len() > 1 || b.dims.len() > 1 {
                return Err(FoldFailure::Rank("A"));
            }
            let left = int_operand(a, materialized).ok_or(FoldFailure::NotConstant("A"))?;
            let right = int_operand(b, materialized).ok_or(FoldFailure::NotConstant("B"))?;
            let (length, dims) = match (left.len(), right.len()) {
                (x, y) if x == y => (
                    x,
                    if a.dims.len() >= b.dims.len() {
                        a.dims.clone()
                    } else {
                        b.dims.clone()
                    },
                ),
                (1, y) => (y, b.dims.clone()),
                (x, 1) => (x, a.dims.clone()),
                _ => return Err(FoldFailure::Value("B")),
            };
            let pick =
                |side: &[i64], at: usize| side.get(if side.len() == 1 { 0 } else { at }).copied();
            let ints = (0..length)
                .map(|at| match (pick(&left, at), pick(&right, at)) {
                    (Some(x), Some(y)) => Ok(i64::from(x == y)),
                    _ => Err(FoldFailure::Value("A")),
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Some(FoldedValue {
                ints,
                dims,
                dtype: ONNX_BOOL,
            }))
        }
        OnnxOperator::Where => {
            let condition = value_of(0).ok_or(FoldFailure::NotConstant("condition"))?;
            let x = value_of(1).ok_or(FoldFailure::NotConstant("X"))?;
            let y = value_of(2).ok_or(FoldFailure::NotConstant("Y"))?;
            if condition.ints.is_none() {
                return Ok(None);
            }
            if condition.dims.len() > 1 || x.dims.len() > 1 || y.dims.len() > 1 {
                return Err(FoldFailure::Rank("condition"));
            }
            if x.dtype != y.dtype {
                return Err(FoldFailure::Element("Y"));
            }
            let c = int_operand(condition, materialized)
                .ok_or(FoldFailure::NotConstant("condition"))?;
            let a = int_operand(x, materialized).ok_or(FoldFailure::NotConstant("X"))?;
            let b = int_operand(y, materialized).ok_or(FoldFailure::NotConstant("Y"))?;
            let length = c.len().max(a.len()).max(b.len());
            let ok = |n: usize| n == 1 || n == length;
            if !(ok(c.len()) && ok(a.len()) && ok(b.len())) {
                return Err(FoldFailure::Value("Y"));
            }
            let pick =
                |side: &[i64], at: usize| side.get(if side.len() == 1 { 0 } else { at }).copied();
            let ints = (0..length)
                .map(|at| match (pick(&c, at), pick(&a, at), pick(&b, at)) {
                    (Some(c), Some(a), Some(b)) => Ok(if c != 0 { a } else { b }),
                    _ => Err(FoldFailure::Value("X")),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let dims = if length == 1 {
                condition.dims.clone()
            } else {
                vec![length as u64]
            };
            Ok(Some(FoldedValue {
                ints,
                dims,
                dtype: x.dtype,
            }))
        }
        OnnxOperator::Concat => {
            let present: Vec<&Value<'d, 'source>> =
                (0..inputs.len()).filter_map(value_of).collect();
            if !present.iter().any(|v| is_int_const(v)) {
                return Ok(None);
            }
            let axis = record_int(schema, "axis").ok_or(FoldFailure::Attribute("axis"))?;
            let mut parts = Vec::with_capacity(present.len());
            for value in present {
                parts.push(int_tensor(value, materialized, "inputs")?);
            }
            let parts: Vec<&IntTensor> = parts.iter().collect();
            Ok(Some(int_fold::concat(&parts, axis)?))
        }
        OnnxOperator::Slice => {
            let data = value_of(0).ok_or(FoldFailure::NotConstant("data"))?;
            if !is_int_const(data) {
                return Ok(None);
            }
            let tensor = int_tensor(data, materialized, "data")?;
            let list = |position: usize, operand: &'static str, materialized: &mut Materialized| {
                value_of(position)
                    .map(|v| int_operand(v, materialized).ok_or(FoldFailure::NotConstant(operand)))
                    .transpose()
            };
            let starts =
                list(1, "starts", materialized)?.ok_or(FoldFailure::NotConstant("starts"))?;
            let ends = list(2, "ends", materialized)?.ok_or(FoldFailure::NotConstant("ends"))?;
            let axes = list(3, "axes", materialized)?
                .unwrap_or_else(|| (0..starts.len() as i64).collect());
            let steps = list(4, "steps", materialized)?.unwrap_or_else(|| vec![1; starts.len()]);
            Ok(Some(int_fold::slice(
                &tensor, &starts, &ends, &axes, &steps,
            )?))
        }
        OnnxOperator::Reshape => {
            let data = value_of(0).ok_or(FoldFailure::NotConstant("data"))?;
            if !is_int_const(data) {
                return Ok(None);
            }
            if record_int(schema, "allowzero").unwrap_or(0) != 0 {
                return Err(FoldFailure::Attribute("allowzero"));
            }
            let tensor = int_tensor(data, materialized, "data")?;
            let shape = value_of(1)
                .and_then(|v| int_operand(v, materialized))
                .ok_or(FoldFailure::NotConstant("shape"))?;
            Ok(Some(int_fold::reshape(&tensor, &shape)?))
        }
        OnnxOperator::Transpose => {
            let data = value_of(0).ok_or(FoldFailure::NotConstant("data"))?;
            if !is_int_const(data) {
                return Ok(None);
            }
            let tensor = int_tensor(data, materialized, "data")?;
            let perm = record_ints(schema, "perm").filter(|perm| !perm.is_empty());
            Ok(Some(int_fold::transpose(&tensor, perm.as_deref())?))
        }
        _ => Ok(None),
    }
}

// ---- phase Inference ------------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
fn inference<'d, 'source: 'd>(
    target: &mut Target<'_, 'source>,
    document: &'d ModelDocument<'source>,
    schemas: &[OnnxNodeSchema],
    bindings: &[(String, u64)],
    materialized: &mut Materialized,
) -> Result<Inferred<'d, 'source>, ModelLoadInterrupted>
where
    'd: 'd,
{
    use ConstructionChargeEvent as Event;
    let graph = document.graph();
    let mut env: BTreeMap<&'d str, Value<'d, 'source>> = BTreeMap::new();
    for (index, tensor) in graph.initializers().iter().enumerate() {
        if let Some(name) = tensor.name() {
            env.insert(
                name,
                Value {
                    key: ValueKey::Initializer(index),
                    dtype: tensor.dtype().id(),
                    dims: tensor.shape().to_vec(),
                    constant: Some(tensor),
                    ints: None,
                },
            );
        }
    }
    let request: Vec<&'d ValueInfo<'source>> = graph
        .inputs()
        .iter()
        .filter(|input| !env.contains_key(input.name()))
        .collect();
    let params = |info: &ValueInfo<'_>| -> Vec<usize> {
        declared(info)
            .and_then(|(_, shape)| shape)
            .map(|shape| {
                shape
                    .iter()
                    .filter_map(|d| match d {
                        Dimension::Symbol { name, .. } => Some(name.len()),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default()
    };

    // AdmitInterface (contract §3.1).
    let symbol_text = bindings
        .iter()
        .map(|(s, _)| s.len())
        .max()
        .unwrap_or(0)
        .min(128);
    let binding_bytes: usize = bindings.iter().map(|(s, _)| s.len()).sum();
    let param_bytes: usize = request
        .iter()
        .map(|info| params(info).iter().sum::<usize>())
        .sum();
    charge(
        target,
        INFERENCE,
        Event::AdmitInterface,
        0,
        [
            ChargeAmount::of(2),
            count(symbol_text),
            ChargeAmount::of(1) + count(binding_bytes) + count(param_bytes),
            ChargeAmount::ZERO,
        ],
    )?;
    if !(1..=32).contains(&request.len()) {
        return Err(refuse(
            target,
            OnnxInferenceRefusal::PortCount {
                list: OnnxPortList::Inputs,
                count: request.len() as u64,
            },
        ));
    }
    if !(1..=32).contains(&graph.outputs().len()) {
        return Err(refuse(
            target,
            OnnxInferenceRefusal::PortCount {
                list: OnnxPortList::Outputs,
                count: graph.outputs().len() as u64,
            },
        ));
    }
    for (symbol, value) in bindings {
        if *value < 1 {
            return Err(refuse(
                target,
                OnnxInferenceRefusal::BindingValue {
                    symbol: symbol.clone(),
                },
            ));
        }
    }
    let mut seen: Vec<&str> = Vec::new();
    for (symbol, _) in bindings {
        let bytes = symbol.as_bytes();
        let printable = bytes.iter().all(|b| (0x21..0x7f).contains(b));
        if bytes.is_empty() || bytes.len() > 128 || !printable || seen.contains(&symbol.as_str()) {
            let cut = bytes.len() > 128;
            let shown = String::from_utf8_lossy(bytes.get(..bytes.len().min(128)).unwrap_or(&[]))
                .into_owned();
            return Err(refuse(
                target,
                OnnxInferenceRefusal::BindingSymbol {
                    symbol: shown,
                    truncated: cut,
                },
            ));
        }
        seen.push(symbol);
    }
    let used: Vec<&str> = request
        .iter()
        .filter_map(|info| declared(info).and_then(|(_, shape)| shape))
        .flat_map(|shape| {
            shape.iter().filter_map(|d| match d {
                Dimension::Symbol { name, .. } => Some(*name),
                _ => None,
            })
        })
        .collect();
    for (symbol, _) in bindings {
        if !used.contains(&symbol.as_str()) {
            return Err(refuse(
                target,
                OnnxInferenceRefusal::UnusedBinding {
                    symbol: symbol.clone(),
                },
            ));
        }
    }
    let bound = |name: &str| bindings.iter().find(|(s, _)| s == name).map(|(_, v)| *v);

    // SpecialiseInput (contract §3.2).
    let mut request_names = Vec::with_capacity(request.len());
    for (k, info) in request.iter().enumerate() {
        let shape = declared(info).and_then(|(_, shape)| shape);
        let rank = shape.map_or(0, <[Dimension<'_>]>::len);
        let ps = params(info);
        charge(
            target,
            INFERENCE,
            Event::SpecialiseInput,
            k as u64,
            [
                ChargeAmount::of(2),
                count(info.name().len()) + count(ps.iter().copied().max().unwrap_or(0)),
                ChargeAmount::of(1) + count(rank) + count(ps.iter().sum()),
                count(rank),
            ],
        )?;
        let input = info.name().to_owned();
        let Some((dtype, shape)) =
            declared(info).filter(|(dtype, _)| adr45_dtype(*dtype).is_some())
        else {
            return Err(refuse(target, OnnxInferenceRefusal::InputType { input }));
        };
        let Some(shape) = shape else {
            return Err(refuse(
                target,
                OnnxInferenceRefusal::InputShapeAbsent { input },
            ));
        };
        if shape.len() > 8 {
            return Err(refuse(target, OnnxInferenceRefusal::InputRank { input }));
        }
        let mut extents = Vec::with_capacity(shape.len());
        for (axis, dimension) in shape.iter().enumerate() {
            let axis = axis as u64;
            match dimension {
                Dimension::Value { value, .. } if *value >= 1 => extents.push(*value),
                Dimension::Value { .. } => {
                    return Err(refuse(
                        target,
                        OnnxInferenceRefusal::InputExtent { input, axis },
                    ));
                }
                Dimension::Symbol { name, .. } => match bound(name) {
                    Some(value) => extents.push(value),
                    None => {
                        return Err(refuse(
                            target,
                            OnnxInferenceRefusal::UnboundSymbol {
                                input,
                                axis,
                                symbol: (*name).to_owned(),
                            },
                        ));
                    }
                },
                Dimension::Unknown { .. } => {
                    return Err(refuse(
                        target,
                        OnnxInferenceRefusal::UnknownExtent { input, axis },
                    ));
                }
            }
        }
        let width = adr45_dtype(dtype).map_or(1, |(_, width)| width);
        if element_count(&extents)
            .and_then(|elements| elements.checked_mul(width))
            .is_none_or(|bytes| bytes > ONNX_GRAPH_TRANSPORT_BOUND)
        {
            return Err(refuse(
                target,
                OnnxInferenceRefusal::PortTransport {
                    list: OnnxPortList::Inputs,
                    port: input,
                },
            ));
        }
        target.partial().inference.inputs.push(extents.clone());
        env.insert(
            info.name(),
            Value {
                key: ValueKey::Input(k),
                dtype,
                dims: extents,
                constant: None,
                ints: None,
            },
        );
        request_names.push(info.name());
    }

    // Nodes, in source order (contract §3.3).
    let mut kept: Vec<Kept<'d>> = Vec::new();
    let mut lists = 0_usize;
    for (index, node) in graph.nodes().iter().enumerate() {
        let item = index as u64;
        let Some(schema) = schemas.get(index).cloned() else {
            return Err(refuse(
                target,
                OnnxInferenceRefusal::ProducerFault {
                    rule: "a node without its B2 record",
                },
            ));
        };
        let operator = schema.entry().operator;
        let op_type = node.op_type();
        let q = count(op_type.len());
        let input_name = |position: usize| {
            node.inputs()
                .get(position)
                .copied()
                .filter(|n| !n.is_empty())
        };
        if operator == OnnxOperator::Identity {
            let Some(source) = input_name(0).and_then(|name| env.get(name)).cloned() else {
                return Err(refuse(
                    target,
                    OnnxInferenceRefusal::ProducerFault {
                        rule: "an Identity whose source is unknown",
                    },
                ));
            };
            let rank = source.dims.len();
            charge(
                target,
                INFERENCE,
                Event::EliminateNode,
                item,
                [
                    ChargeAmount::of(1),
                    ChargeAmount::ZERO,
                    ChargeAmount::of(1) + count(rank),
                    count(rank),
                ],
            )?;
            let output = node.outputs().first().copied().unwrap_or("");
            let source_name = input_name(0).unwrap_or("").to_owned();
            env.insert(output, source);
            target
                .partial()
                .inference
                .nodes
                .push(OnnxInferredNode::Eliminated {
                    node: item,
                    output: output.to_owned(),
                    source: source_name,
                });
            continue;
        }
        if operator == OnnxOperator::Constant {
            let tensor = node
                .attributes()
                .iter()
                .find(|attribute| attribute.name() == "value")
                .and_then(|attribute| attribute.tensors().first());
            let Some(tensor) = tensor else {
                return Err(refuse(
                    target,
                    OnnxInferenceRefusal::ProducerFault {
                        rule: "a Constant without its value tensor",
                    },
                ));
            };
            let rank = tensor.shape().len();
            charge(
                target,
                INFERENCE,
                Event::EliminateNode,
                item,
                [
                    ChargeAmount::of(1),
                    ChargeAmount::ZERO,
                    ChargeAmount::of(1) + count(rank),
                    count(rank),
                ],
            )?;
            if let Some(output) = node.outputs().first() {
                env.insert(
                    output,
                    Value {
                        key: ValueKey::Constant(index),
                        dtype: tensor.dtype().id(),
                        dims: tensor.shape().to_vec(),
                        constant: Some(tensor),
                        ints: None,
                    },
                );
            }
            let output = node.outputs().first().copied().unwrap_or("");
            target
                .partial()
                .inference
                .nodes
                .push(OnnxInferredNode::Eliminated {
                    node: item,
                    output: output.to_owned(),
                    source: output.to_owned(),
                });
            continue;
        }
        // ConstantOfShape (ADR-0045 amendment of 2026-11-01, structural operators): an integer fill of a shape the load knows is a shape
        // value, folded into a constant. A float fill is an executable node, which its own entry will carry.
        let mut float_fill: Option<f32> = None;
        if operator == OnnxOperator::ConstantOfShape {
            let shape = input_name(0)
                .and_then(|name| env.get(name))
                .and_then(|value| int_operand(value, materialized));
            let tensor = node
                .attributes()
                .iter()
                .find(|attribute| attribute.name() == "value")
                .and_then(|attribute| attribute.tensors().first());
            if tensor.is_none_or(|tensor| tensor.dtype().id() == ONNX_FLOAT) {
                // a float fill (the default, zero) is an executable node: it writes its value
                let value = match tensor {
                    None => Some(0.0_f32),
                    Some(tensor) if element_count(tensor.shape()) == Some(1) => {
                        let payload = if is_typed(tensor) { 4 } else { 0 };
                        if !materialized.admit(4 + payload) {
                            return Err(refuse(
                                target,
                                OnnxInferenceRefusal::MaterializedBytes { node: item },
                            ));
                        }
                        let read = tensor_bytes(tensor, 4)
                            .and_then(|bytes| floats_of(&bytes).first().copied());
                        materialized.release(4 + payload);
                        read
                    }
                    Some(_) => None,
                };
                let Some(value) = value.filter(|v| v.is_finite()) else {
                    return Err(refuse(
                        target,
                        OnnxInferenceRefusal::ProducerFault {
                            rule: "a ConstantOfShape fill that is not one finite float",
                        },
                    ));
                };
                float_fill = Some(value);
            } else {
                let fill = tensor.and_then(|tensor| {
                    let width: u64 = match tensor.dtype().id() {
                        ONNX_INT32 => 4,
                        ONNX_INT64 => 8,
                        _ => return None,
                    };
                    if element_count(tensor.shape()) != Some(1) {
                        return None;
                    }
                    let payload = if is_typed(tensor) { width } else { 0 };
                    if !materialized.admit(width + payload) {
                        return None;
                    }
                    let read = tensor_bytes(tensor, width).and_then(|bytes| {
                        if width == 8 {
                            ints_of(&bytes).first().copied()
                        } else {
                            bytes
                                .as_chunks::<4>()
                                .0
                                .first()
                                .map(|chunk| i64::from(i32::from_le_bytes(*chunk)))
                        }
                    });
                    materialized.release(width + payload);
                    read.map(|value| (tensor.dtype().id(), value))
                });
                let dims: Option<Vec<u64>> = shape.and_then(|shape| {
                    shape
                        .iter()
                        .map(|extent| u64::try_from(*extent).ok())
                        .collect()
                });
                let elements = dims
                    .as_ref()
                    .filter(|dims| dims.len() <= int_fold::MAX_FOLD_RANK)
                    .and_then(|dims| element_count(dims))
                    .filter(|elements| *elements <= int_fold::MAX_ELEMENTS as u64);
                let (Some((dtype, fill)), Some(dims), Some(elements)) = (fill, dims, elements)
                else {
                    return Err(refuse(
                        target,
                        OnnxInferenceRefusal::ProducerFault {
                            rule: "a ConstantOfShape that is not an integer fill of at most 1,024 elements",
                        },
                    ));
                };
                let rank = dims.len();
                charge(
                    target,
                    INFERENCE,
                    Event::EliminateNode,
                    item,
                    [
                        ChargeAmount::of(1),
                        ChargeAmount::ZERO,
                        ChargeAmount::of(1) + count(rank),
                        count(rank),
                    ],
                )?;
                let output = node.outputs().first().copied().unwrap_or("");
                env.insert(
                    output,
                    Value {
                        key: ValueKey::Constant(index),
                        dtype,
                        dims,
                        constant: None,
                        ints: Some(vec![fill; usize::try_from(elements).unwrap_or(0)]),
                    },
                );
                target
                    .partial()
                    .inference
                    .nodes
                    .push(OnnxInferredNode::Eliminated {
                        node: item,
                        output: output.to_owned(),
                        source: output.to_owned(),
                    });
                continue;
            }
        }
        // The fold-only entries, and a Concat or Slice over a value a fold left: evaluated on the host into a constant.
        let folds = matches!(
            operator,
            OnnxOperator::Shape | OnnxOperator::Gather | OnnxOperator::Unsqueeze
        ) || matches!(
            operator,
            OnnxOperator::Concat
                | OnnxOperator::Slice
                | OnnxOperator::Squeeze
                | OnnxOperator::Add
                | OnnxOperator::Sub
                | OnnxOperator::Mul
                | OnnxOperator::Div
                | OnnxOperator::Cast
                | OnnxOperator::Clip
                | OnnxOperator::Equal
                | OnnxOperator::Where
                | OnnxOperator::Reshape
                | OnnxOperator::Transpose
                | OnnxOperator::Pow
        );
        if folds {
            match fold_shape_value(operator, &schema, node.inputs(), &env, materialized) {
                Ok(Some(folded_value)) => {
                    let rank = folded_value.dims.len();
                    charge(
                        target,
                        INFERENCE,
                        Event::EliminateNode,
                        item,
                        [
                            ChargeAmount::of(1),
                            ChargeAmount::ZERO,
                            ChargeAmount::of(1) + count(rank),
                            count(rank),
                        ],
                    )?;
                    let output = node.outputs().first().copied().unwrap_or("");
                    env.insert(
                        output,
                        Value {
                            key: ValueKey::Constant(index),
                            dtype: folded_value.dtype,
                            dims: folded_value.dims,
                            constant: None,
                            ints: Some(folded_value.ints),
                        },
                    );
                    target
                        .partial()
                        .inference
                        .nodes
                        .push(OnnxInferredNode::Eliminated {
                            node: item,
                            output: output.to_owned(),
                            source: output.to_owned(),
                        });
                    continue;
                }
                Ok(None) => {}
                Err(failure) => {
                    return Err(refuse(target, fold_refusal(failure, item, op_type)));
                }
            }
        }
        // The constant list node (ADR-0045 amendment of 2026-11-01, static integer subgraphs): a Cast to float of an integer constant the load
        // evaluated becomes an executable Constant-11 node whose record is the shape and the elements, each rounded to the nearest binary32
        // (ties to even). It reads no operand; the float arithmetic over it runs on the device as for any activation.
        if operator == OnnxOperator::Cast
            && record_int(&schema, "to") == Some(1)
            && let Some(source) = input_name(0)
                .and_then(|name| env.get(name))
                .filter(|v| is_int_const(v))
        {
            let tensor = match int_tensor(source, materialized, "input") {
                Ok(tensor) => tensor,
                Err(failure) => {
                    return Err(refuse(target, fold_refusal(failure, item, op_type)));
                }
            };
            lists += 1;
            if tensor.dims.is_empty() || lists > CONSTANT_LIST_MAX_NODES {
                let rule = if tensor.dims.is_empty() {
                    "a constant list of rank zero"
                } else {
                    "more than 16 constant lists in one graph"
                };
                return Err(refuse(target, OnnxInferenceRefusal::ProducerFault { rule }));
            }
            let rank = tensor.dims.len();
            let values: Vec<u32> = tensor.ints.iter().map(|v| (*v as f32).to_bits()).collect();
            let fields = vec![
                OnnxGraphField::Ints(tensor.dims.iter().map(|d| *d as i64).collect()),
                OnnxGraphField::Floats(values),
            ];
            charge(
                target,
                INFERENCE,
                Event::InferNode,
                item,
                [
                    ChargeAmount::of(2),
                    q + ChargeAmount::of(1),
                    ChargeAmount::of(1) + count(rank),
                    count(rank),
                ],
            )?;
            target
                .partial()
                .inference
                .nodes
                .push(OnnxInferredNode::Inferred {
                    node: item,
                    dtype: 66,
                    shape: tensor.dims.clone(),
                    fields: fields.clone(),
                });
            if let Some(output) = node.outputs().first() {
                env.insert(
                    output,
                    Value {
                        key: ValueKey::Result(index, 0),
                        dtype: ONNX_FLOAT,
                        dims: tensor.dims,
                        constant: None,
                        ints: None,
                    },
                );
            }
            kept.push(Kept {
                node: index,
                document: node,
                schema,
                fields,
                data: Vec::new(),
                list: true,
                plane_mean: false,
            });
            continue;
        }
        // FoldOperand per present shape-carrying operand. Its vector's bytes stay admitted until
        // the node is inferred; a typed payload's are given back once the vector is read from it.
        let mut folded: BTreeMap<&'static str, Folded> = BTreeMap::new();
        let mut folded_bytes = 0_u64;
        for (position, operand) in folded_positions(operator) {
            let Some(name) = input_name(*position) else {
                continue;
            };
            let value = env.get(name).cloned();
            let n = value
                .as_ref()
                .map(|v| {
                    v.ints.as_ref().map_or_else(
                        || {
                            v.constant
                                .and_then(|t| element_count(t.shape()))
                                .unwrap_or(0)
                        },
                        |ints| ints.len() as u64,
                    )
                })
                .unwrap_or(0);
            charge(
                target,
                INFERENCE,
                Event::FoldOperand,
                item,
                [
                    ChargeAmount::of(2),
                    q + count(operand.len()),
                    ChargeAmount::of(1) + ChargeAmount::of(n),
                    ChargeAmount::ZERO,
                ],
            )?;
            let refusal = |kind: fn(u64, String, &'static str) -> OnnxInferenceRefusal| {
                kind(item, op_type.to_owned(), operand)
            };
            let Some(value) = value.filter(|v| v.constant.is_some() || v.ints.is_some()) else {
                return Err(refuse(
                    target,
                    refusal(|node, op_type, operand| {
                        OnnxInferenceRefusal::ShapeOperandNotConstant {
                            node,
                            op_type,
                            operand,
                        }
                    }),
                ));
            };
            let want = if matches!(
                *operand,
                "shape"
                    | "starts"
                    | "ends"
                    | "axes"
                    | "steps"
                    | "sizes"
                    | "split"
                    | "pads"
                    | "repeats"
            ) {
                ONNX_INT64
            } else {
                ONNX_FLOAT
            };
            if value.dtype != want {
                return Err(refuse(
                    target,
                    refusal(|node, op_type, operand| OnnxInferenceRefusal::ElementType {
                        node,
                        op_type,
                        operand,
                    }),
                ));
            }
            // a scalar exponent is rank 0; every other folded operand is a vector
            if value.dims.len() != 1
                && !(matches!(*operand, "exponent" | "min" | "max" | "constant_value")
                    && value.dims.is_empty())
            {
                return Err(refuse(
                    target,
                    refusal(|node, op_type, operand| OnnxInferenceRefusal::OperandRank {
                        node,
                        op_type,
                        operand,
                    }),
                ));
            }
            // A shape value a fold left is its vector already; a list that becomes a record field stays short (at most eight elements).
            if let Some(ints) = value.ints.clone() {
                if ints.len() as u64 > FOLD_MAX_ELEMENTS {
                    return Err(refuse(
                        target,
                        refusal(
                            |node, op_type, operand| OnnxInferenceRefusal::OperandValue {
                                node,
                                op_type,
                                operand,
                            },
                        ),
                    ));
                }
                folded.insert(operand, Folded::Ints(ints));
                continue;
            }
            let Some(tensor) = value.constant else {
                continue;
            };
            // The operand's element vector, and its typed payload before it, at the declared
            // length (S4d): admitted before either is allocated.
            let width: u64 = if want == ONNX_INT64 { 8 } else { 4 };
            let length = element_count(tensor.shape()).and_then(|n| n.checked_mul(width));
            let payload = if is_typed(tensor) { length } else { Some(0) };
            let admitted = length.zip(payload).and_then(|(length, payload)| {
                materialized
                    .admit(length.checked_add(payload)?)
                    .then_some((length, payload))
            });
            let Some((length, payload)) = admitted else {
                return Err(refuse(
                    target,
                    OnnxInferenceRefusal::MaterializedBytes { node: item },
                ));
            };
            let Some(bytes) = tensor_bytes(tensor, length) else {
                return Err(refuse(
                    target,
                    OnnxInferenceRefusal::WeightPayload { node: item },
                ));
            };
            folded.insert(
                operand,
                if want == ONNX_INT64 {
                    Folded::Ints(ints_of(&bytes))
                } else {
                    Folded::Floats(floats_of(&bytes))
                },
            );
            drop(bytes);
            materialized.release(payload);
            folded_bytes = folded_bytes.saturating_add(length);
        }
        // A constant `sizes` is lowered to the `scales` it is an integer multiple of (ADR-0045 amendment of 2026-11-01).
        if operator == OnnxOperator::Resize
            && let Some(Folded::Ints(sizes)) = folded.remove("sizes")
        {
            let x = input_name(0)
                .and_then(|name| env.get(name))
                .map(|v| v.dims.clone())
                .unwrap_or_default();
            let scales_given =
                matches!(folded.get("scales"), Some(Folded::Floats(s)) if !s.is_empty());
            let lowered: Option<Vec<f32>> = (sizes.len() == x.len() && !scales_given)
                .then(|| {
                    sizes
                        .iter()
                        .zip(&x)
                        .map(|(size, d)| {
                            let size = u64::try_from(*size).ok()?;
                            (*d > 0 && size >= *d && size % *d == 0).then(|| (size / *d) as f32)
                        })
                        .collect()
                })
                .flatten();
            let Some(lowered) = lowered else {
                return Err(refuse(
                    target,
                    OnnxInferenceRefusal::OperandValue {
                        node: item,
                        op_type: op_type.to_owned(),
                        operand: "sizes",
                    },
                ));
            };
            folded.insert("scales", Folded::Floats(lowered));
        }
        // A linear Resize interpolates the plane of `[N, C, H, W]` alone (ADR-0045 amendment of 2026-12-01).
        if operator == OnnxOperator::Resize
            && schema.record().get(schema.entry(), "mode")
                == Some(&OnnxNormalizedValue::Choice(OnnxChoice::ResizeMode(
                    OnnxResizeMode::Linear,
                )))
            && !matches!(
                folded.get("scales"),
                Some(Folded::Floats(scales))
                    if matches!(scales.as_slice(), [n, c, _, _] if *n == 1.0 && *c == 1.0)
            )
        {
            return Err(refuse(
                target,
                OnnxInferenceRefusal::OperandValue {
                    node: item,
                    op_type: op_type.to_owned(),
                    operand: "scales",
                },
            ));
        }
        // Pad-19: an absent `constant_value` is the empty list (zero).
        if operator == OnnxOperator::Pad && !folded.contains_key("constant_value") {
            folded.insert("constant_value", Folded::Floats(Vec::new()));
        }
        // a float ConstantOfShape fill writes its value (the integer ones folded above)
        if let Some(value) = float_fill {
            folded.insert("value", Folded::Floats(vec![value]));
        }
        // Clip-13 made `min` and `max` optional: an absent bound is the empty list (unbounded).
        if operator == OnnxOperator::Clip {
            for bound in ["min", "max"] {
                if !folded.contains_key(bound) {
                    folded.insert(bound, Folded::Floats(Vec::new()));
                }
            }
        }
        // Resize-13 made `roi` optional: an absent one is the empty list Resize-11's admitted subset has anyway.
        if operator == OnnxOperator::Resize && !folded.contains_key("roi") {
            folded.insert("roi", Folded::Floats(Vec::new()));
        }
        // Slice's absent `axes` are `0..n` and its absent `steps` ones (the specification's defaults), so the record always
        // carries the four lists its layout names.
        if operator == OnnxOperator::Slice
            && let Some(Folded::Ints(starts)) = folded.get("starts")
        {
            let n = starts.len();
            if !folded.contains_key("axes") {
                folded.insert("axes", Folded::Ints((0..n as i64).collect()));
            }
            if !folded.contains_key("steps") {
                folded.insert("steps", Folded::Ints(vec![1; n]));
            }
        }
        // InferNode.
        let folded_names: Vec<usize> = folded_positions(operator).iter().map(|(p, _)| *p).collect();
        let data: Vec<(usize, &'d str)> = node
            .inputs()
            .iter()
            .enumerate()
            .filter(|(position, name)| !folded_names.contains(position) && !name.is_empty())
            .map(|(position, name)| (position, *name))
            .collect();
        let results = node
            .outputs()
            .iter()
            .filter(|name| !name.is_empty())
            .count();
        let rank_of = |name: &str| env.get(name).map_or(0, |v| v.dims.len());
        let sum_in: usize = data.iter().map(|(_, name)| rank_of(name)).sum();
        let x_rank = input_name(0).map_or(0, rank_of);
        let sum_out = match operator {
            OnnxOperator::Add | OnnxOperator::Mul | OnnxOperator::Sub | OnnxOperator::Div => {
                x_rank.max(input_name(1).map_or(0, rank_of))
            }
            OnnxOperator::Reshape => match folded.get("shape") {
                Some(Folded::Ints(values)) => values.len(),
                _ => 0,
            },
            OnnxOperator::Flatten => 2,
            _ => x_rank,
        };
        let (m3, c3) = infer_constants(operator);
        charge(
            target,
            INFERENCE,
            Event::InferNode,
            item,
            [
                ChargeAmount::of(1) + count(results),
                q + ChargeAmount::of(m3),
                ChargeAmount::of(c3) + count(sum_in) + count(sum_out),
                count(sum_out),
            ],
        )?;
        let node_refusal = |rule: Rule| -> OnnxInferenceRefusal {
            let op_type = op_type.to_owned();
            match rule {
                Rule::OperandRank(operand) => OnnxInferenceRefusal::OperandRank {
                    node: item,
                    op_type,
                    operand,
                },
                Rule::OperandShape(operand) => OnnxInferenceRefusal::OperandShape {
                    node: item,
                    op_type,
                    operand,
                },
                Rule::OperandValue(operand) => OnnxInferenceRefusal::OperandValue {
                    node: item,
                    op_type,
                    operand,
                },
                Rule::AttributeShape(attribute) => OnnxInferenceRefusal::AttributeShape {
                    node: item,
                    op_type,
                    attribute,
                },
                Rule::ResultRank => OnnxInferenceRefusal::ResultRank {
                    node: item,
                    op_type,
                    result: 0,
                },
                Rule::ResultExtent => OnnxInferenceRefusal::ResultExtent {
                    node: item,
                    op_type,
                    result: 0,
                },
            }
        };
        for (position, name) in &data {
            let accepted = |dtype: u32| match (operator, *position) {
                (OnnxOperator::Where, 0) => dtype == ONNX_BOOL,
                (OnnxOperator::Gather, 1) => dtype == ONNX_INT64,
                (OnnxOperator::Cast, _) => matches!(dtype, ONNX_FLOAT | ONNX_BOOL | ONNX_UINT8),
                _ => dtype == ONNX_FLOAT,
            };
            // a byte is an input port's alone: a weight or a result of bytes has no reader
            let byte_elsewhere =
                |v: &Value| v.dtype == ONNX_UINT8 && !matches!(v.key, ValueKey::Input(_));
            if env
                .get(name)
                .is_none_or(|v| !accepted(v.dtype) || byte_elsewhere(v))
            {
                let operand = operand_name(operator, *position);
                return Err(refuse(
                    target,
                    OnnxInferenceRefusal::ElementType {
                        node: item,
                        op_type: op_type.to_owned(),
                        operand,
                    },
                ));
            }
        }
        for (position, name) in &data {
            if rank_of(name) > 8 {
                return Err(refuse(
                    target,
                    node_refusal(Rule::OperandRank(operand_name(operator, *position))),
                ));
            }
        }
        for (position, name) in &data {
            if env.get(name).is_some_and(|v| v.dims.contains(&0)) {
                let operand = operand_name(operator, *position);
                return Err(refuse(
                    target,
                    OnnxInferenceRefusal::OperandExtent {
                        node: item,
                        op_type: op_type.to_owned(),
                        operand,
                    },
                ));
            }
        }
        let shapes: Vec<Option<Vec<u64>>> = (0..node.inputs().len())
            .map(|position| {
                input_name(position)
                    .and_then(|name| env.get(name))
                    .map(|v| v.dims.clone())
            })
            .collect();
        if operator == OnnxOperator::Split {
            // The first operator with several results (ADR-0045 amendment of 2026-11-01): one slice of the input a result, the
            // sizes from `split`, from `num_outputs` (the last part the smaller) or from the result count (equal parts).
            let x = shapes.first().cloned().flatten().unwrap_or_default();
            let rank = i64::try_from(x.len()).unwrap_or(0);
            let axis = record_int(&schema, "axis").unwrap_or(0);
            let axis = if axis < 0 { axis + rank } else { axis };
            let Some(extent) = (rank > 0 && axis < rank)
                .then(|| usize::try_from(axis).ok().and_then(|a| x.get(a)).copied())
                .flatten()
            else {
                return Err(refuse(target, node_refusal(Rule::AttributeShape("axis"))));
            };
            let count = node.outputs().len() as u64;
            // Split-11 carries the sizes as an attribute
            let sizes: Vec<i64> = match folded
                .get("split")
                .cloned()
                .or_else(|| record_ints(&schema, "split").map(Folded::Ints))
            {
                Some(Folded::Ints(values)) => values,
                _ => match record_int(&schema, "num_outputs") {
                    Some(parts) => {
                        let parts = u64::try_from(parts).unwrap_or(0);
                        if parts == 0 || parts > 64 {
                            return Err(refuse(
                                target,
                                node_refusal(Rule::AttributeShape("num_outputs")),
                            ));
                        }
                        let chunk = extent.div_ceil(parts);
                        let rest = chunk
                            .checked_mul(parts - 1)
                            .and_then(|used| extent.checked_sub(used));
                        let (Ok(chunk), Some(Ok(rest))) =
                            (i64::try_from(chunk), rest.map(i64::try_from))
                        else {
                            return Err(refuse(
                                target,
                                node_refusal(Rule::AttributeShape("num_outputs")),
                            ));
                        };
                        let mut sizes = vec![chunk; usize::try_from(parts - 1).unwrap_or(0)];
                        sizes.push(rest);
                        sizes
                    }
                    None => {
                        if count == 0 || count > 64 || extent % count != 0 {
                            return Err(refuse(target, node_refusal(Rule::OperandValue("split"))));
                        }
                        vec![i64::try_from(extent / count).unwrap_or(0); count as usize]
                    }
                },
            };
            let total: Option<u64> = sizes.iter().try_fold(0_u64, |sum, size| {
                sum.checked_add(u64::try_from(*size).ok().filter(|s| *s > 0)?)
            });
            if sizes.len() as u64 != count || count > 64 || total != Some(extent) {
                return Err(refuse(target, node_refusal(Rule::OperandValue("split"))));
            }
            let fields = vec![
                OnnxGraphField::Int(axis),
                OnnxGraphField::Ints(sizes.clone()),
            ];
            let a = usize::try_from(axis).unwrap_or(0);
            let mut first = Vec::new();
            for (slot, (name, size)) in node.outputs().iter().zip(&sizes).enumerate() {
                let mut dims = x.clone();
                if let Some(d) = dims.get_mut(a) {
                    *d = u64::try_from(*size).unwrap_or(0);
                }
                if first.is_empty() {
                    first = dims.clone();
                }
                if name.is_empty() {
                    continue;
                }
                env.insert(
                    name,
                    Value {
                        key: ValueKey::Result(index, slot),
                        dtype: ONNX_FLOAT,
                        dims,
                        constant: None,
                        ints: None,
                    },
                );
            }
            target
                .partial()
                .inference
                .nodes
                .push(OnnxInferredNode::Inferred {
                    node: item,
                    dtype: 66,
                    shape: first,
                    fields: fields.clone(),
                });
            kept.push(Kept {
                node: index,
                document: node,
                schema,
                fields,
                data,
                list: false,
                plane_mean: false,
            });
            drop(folded);
            materialized.release(folded_bytes);
            continue;
        }
        let (out, resolved) = match infer(&schema, &shapes, &folded) {
            Ok(inferred) => inferred,
            Err(rule) => return Err(refuse(target, node_refusal(rule))),
        };
        if out.len() > 8 {
            return Err(refuse(target, node_refusal(Rule::ResultRank)));
        }
        if out.contains(&0) || element_count(&out).and_then(|e| e.checked_mul(4)).is_none() {
            return Err(refuse(target, node_refusal(Rule::ResultExtent)));
        }
        let fields = fields_of(&schema, &resolved, &folded);
        let plane_mean = resolved.contains_key(PLANE_MEAN);
        // a comparison gives a bool; a Cast gives the type it names; the rest keep the float
        let result_dtype = match operator {
            OnnxOperator::Equal => ONNX_BOOL,
            OnnxOperator::ArgMax => ONNX_INT64,
            OnnxOperator::Cast if record_int(&schema, "to") == Some(9) => ONNX_BOOL,
            _ => ONNX_FLOAT,
        };
        target
            .partial()
            .inference
            .nodes
            .push(OnnxInferredNode::Inferred {
                node: item,
                dtype: match result_dtype {
                    ONNX_BOOL => 100,
                    ONNX_INT64 => 98,
                    _ => 66,
                },
                shape: out.clone(),
                fields: fields.clone(),
            });
        if let Some(output) = node.outputs().first() {
            env.insert(
                output,
                Value {
                    key: ValueKey::Result(index, 0),
                    dtype: result_dtype,
                    dims: out,
                    constant: None,
                    ints: None,
                },
            );
        }
        kept.push(Kept {
            node: index,
            document: node,
            schema,
            fields,
            data,
            list: false,
            plane_mean,
        });
        // The folded vectors go with the node; what its record keeps of them the rules bounded
        // (eight or sixteen elements), and that is structure.
        drop(folded);
        materialized.release(folded_bytes);
    }

    // CheckDeclared (contract §3.5); the first event also checks NoComputation.
    let declarations: Vec<&'d ValueInfo<'source>> =
        graph.value_info().iter().chain(graph.outputs()).collect();
    for (item, info) in declarations.iter().enumerate() {
        let declared_shape = declared(info);
        let rank = declared_shape
            .and_then(|(_, shape)| shape)
            .map_or(0, <[Dimension<'_>]>::len);
        charge(
            target,
            INFERENCE,
            Event::CheckDeclared,
            item as u64,
            [
                ChargeAmount::of(1),
                count(info.name().len()),
                ChargeAmount::of(1) + count(rank),
                ChargeAmount::ZERO,
            ],
        )?;
        if item == 0 && kept.is_empty() {
            return Err(refuse(target, OnnxInferenceRefusal::NoComputation));
        }
        target.partial().inference.declared_checked = item as u64 + 1;
        let (Some(value), Some((dtype, shape))) = (env.get(info.name()), declared_shape) else {
            continue;
        };
        if dtype != value.dtype {
            return Err(refuse(
                target,
                OnnxInferenceRefusal::DeclaredTypeConflict {
                    value: info.name().to_owned(),
                },
            ));
        }
        let Some(shape) = shape else {
            continue;
        };
        let conflict = shape.len() != value.dims.len()
            || shape.iter().zip(&value.dims).any(|(d, actual)| {
                let expected = match d {
                    Dimension::Value { value, .. } => Some(*value),
                    Dimension::Symbol { name, .. } => bound(name),
                    Dimension::Unknown { .. } => None,
                };
                expected.is_some_and(|expected| expected != *actual)
            });
        if conflict {
            return Err(refuse(
                target,
                OnnxInferenceRefusal::DeclaredShapeConflict {
                    value: info.name().to_owned(),
                },
            ));
        }
    }

    // BindOutput (contract §3.6).
    let mut outputs = Vec::with_capacity(graph.outputs().len());
    for (k, info) in graph.outputs().iter().enumerate() {
        let value = env.get(info.name()).cloned();
        let rank = value.as_ref().map_or(0, |v| v.dims.len());
        charge(
            target,
            INFERENCE,
            ConstructionChargeEvent::BindOutput,
            k as u64,
            [
                ChargeAmount::of(2),
                count(info.name().len()),
                ChargeAmount::of(1) + count(rank),
                count(rank),
            ],
        )?;
        let output = info.name().to_owned();
        let Some(value) = value else {
            return Err(refuse(target, OnnxInferenceRefusal::OutputType { output }));
        };
        let Some((_, width)) = adr45_dtype(value.dtype) else {
            return Err(refuse(target, OnnxInferenceRefusal::OutputType { output }));
        };
        if rank > 8 {
            return Err(refuse(target, OnnxInferenceRefusal::OutputRank { output }));
        }
        if let Some(axis) = value.dims.iter().position(|d| *d == 0) {
            return Err(refuse(
                target,
                OnnxInferenceRefusal::OutputExtent {
                    output,
                    axis: axis as u64,
                },
            ));
        }
        if element_count(&value.dims)
            .and_then(|e| e.checked_mul(width))
            .is_none_or(|bytes| bytes > ONNX_GRAPH_TRANSPORT_BOUND)
        {
            return Err(refuse(
                target,
                OnnxInferenceRefusal::PortTransport {
                    list: OnnxPortList::Outputs,
                    port: output,
                },
            ));
        }
        target.partial().inference.outputs_bound = k as u64 + 1;
        outputs.push(info.name());
    }
    Ok(Inferred {
        request: request_names,
        env,
        kept,
        outputs,
    })
}

// ---- phase GraphArtifact ---------------------------------------------------------------------------

fn static_row(role: u32, dtype: u32, dims: &[u64]) -> OnnxGraphPortRow {
    let mut row = OnnxGraphPortRow {
        role,
        pair: 0,
        dtype,
        rank: dims.len() as u32,
        min: [0; 8],
        max: [0; 8],
        symbol: [0; 8],
        value_dependent: 0,
    };
    for ((low, high), dim) in row.min.iter_mut().zip(row.max.iter_mut()).zip(dims) {
        *low = *dim;
        *high = *dim;
    }
    row
}

/// The head without its manifest (section 9 fills it), and every weight's dims, dtype, provenance
/// and bytes, in tensor order (contract §4.1–§4.5).
/// One weight of the head: its dims, its dtype code, its provenance and its bytes.
/// The payload is read (a typed one materialized) only by its `HashWeight` event, which pays for it
/// (review L-1); the length comes from the dims and the dtype.
type WeightSpec<'d, 'source> = (
    Vec<u64>,
    u32,
    String,
    u64,
    Option<&'d TensorDocument<'source>>,
);

fn assemble<'d, 'source>(
    inferred: &Inferred<'d, 'source>,
    profile: &ProfileDescriptor,
    source_sha256: [u8; 32],
    source_length: u64,
    bindings: &[(String, u64)],
) -> Result<(OnnxGraphHead, Vec<WeightSpec<'d, 'source>>), ()> {
    let env = &inferred.env;
    let mut index_of: BTreeMap<ValueKey, u32> = BTreeMap::new();
    let mut values: Vec<OnnxGraphValue> = Vec::new();
    let value_of = |v: &Value<'_, '_>| OnnxGraphValue {
        dtype: value_dtype(v.dtype).map_or(0, |(code, _)| code),
        dimensions: v
            .dims
            .iter()
            .map(|d| OnnxGraphDimension::Static(*d))
            .collect(),
    };
    for name in &inferred.request {
        let v = env.get(name).ok_or(())?;
        index_of.insert(v.key, values.len() as u32);
        values.push(value_of(v));
    }
    let input_count = values.len() as u32;
    // Weights in first-reference order: node data operands, node by node, then output ports.
    let mut weight_values: Vec<&Value<'d, 'source>> = Vec::new();
    let names = inferred
        .kept
        .iter()
        .flat_map(|kept| kept.data.iter().map(|(_, name)| *name))
        .chain(inferred.outputs.iter().copied());
    for name in names {
        if let Some(v) = env.get(name) {
            let constant = matches!(v.key, ValueKey::Initializer(_) | ValueKey::Constant(_));
            if constant && !weight_values.iter().any(|w| w.key == v.key) {
                weight_values.push(v);
            }
        }
    }
    for v in &weight_values {
        index_of.insert(v.key, values.len() as u32);
        values.push(value_of(v));
    }
    let weight_count = weight_values.len() as u32;
    // operations, sorted by (namespace, name, version)
    let mut operations: Vec<OnnxGraphOperation> = Vec::new();
    for kept in &inferred.kept {
        let entry = head_entry_of(profile, kept.entry());
        let schema: [u8; 32] = Sha256::digest(entry.canonical_text().as_bytes()).into();
        let operation = OnnxGraphOperation {
            namespace: "onnx".to_owned(),
            name: entry.op_type.to_owned(),
            version: entry.since as u32,
            schema,
        };
        if !operations.contains(&operation) {
            operations.push(operation);
        }
    }
    operations.sort_by(|a, b| {
        (a.namespace.as_bytes(), a.name.as_bytes(), a.version).cmp(&(
            b.namespace.as_bytes(),
            b.name.as_bytes(),
            b.version,
        ))
    });
    let mut records: Vec<OnnxGraphRecord> = Vec::new();
    let mut nodes = Vec::with_capacity(inferred.kept.len());
    for kept in &inferred.kept {
        let entry = kept.entry();
        let named = head_entry_of(profile, entry);
        let operation = operations
            .iter()
            .position(|o| o.name == named.op_type && u64::from(o.version) == named.since)
            .ok_or(())? as u32;
        let record = OnnxGraphRecord {
            operation,
            fields: kept.fields.clone(),
        };
        let record_index = match records.iter().position(|r| *r == record) {
            Some(index) => index,
            None => {
                records.push(record);
                records.len() - 1
            }
        } as u32;
        let folded: Vec<usize> = folded_positions(entry.operator)
            .iter()
            .map(|(p, _)| *p)
            .collect();
        let present: BTreeMap<usize, &str> = kept.data.iter().copied().collect();
        let mut operands: Vec<u32> = Vec::new();
        // a variadic last operand (Concat's `inputs`) stands for every input the node names
        let slots = if entry.inputs.last().is_some_and(|operand| operand.variadic) {
            kept.document.inputs().len().max(entry.inputs.len())
        } else {
            entry.inputs.len()
        };
        for position in (0..slots).filter(|p| !folded.contains(p)) {
            operands.push(match present.get(&position) {
                Some(name) => *env.get(name).and_then(|v| index_of.get(&v.key)).ok_or(())?,
                None => ONNX_GRAPH_ABSENT,
            });
        }
        while operands.last() == Some(&ONNX_GRAPH_ABSENT) {
            operands.pop();
        }
        let mut results = Vec::new();
        for (slot, name) in kept.document.outputs().iter().enumerate() {
            if name.is_empty() {
                results.push(ONNX_GRAPH_ABSENT);
            } else {
                let key = ValueKey::Result(kept.node, slot);
                let v = env.get(name).ok_or(())?;
                index_of.insert(key, values.len() as u32);
                values.push(value_of(v));
                results.push(values.len() as u32 - 1);
            }
        }
        while results.last() == Some(&ONNX_GRAPH_ABSENT) {
            results.pop();
        }
        nodes.push(OnnxGraphNode {
            operation,
            record: record_index,
            operands,
            results,
        });
    }
    let inputs: Vec<OnnxGraphPortRow> = (0..input_count as usize)
        .map(|k| {
            let value = values.get(k);
            let dims: Vec<u64> = value
                .map(|v| {
                    v.dimensions
                        .iter()
                        .map(|d| match d {
                            OnnxGraphDimension::Static(e) => *e,
                            _ => 0,
                        })
                        .collect()
                })
                .unwrap_or_default();
            static_row(1, value.map_or(0, |v| v.dtype), &dims)
        })
        .collect();
    let mut outputs = Vec::new();
    for name in &inferred.outputs {
        let v = env.get(name).ok_or(())?;
        let index = *index_of.get(&v.key).ok_or(())?;
        let code = adr45_dtype(v.dtype).map_or(0, |(code, _)| code);
        outputs.push((static_row(1, code, &v.dims), index));
    }
    let output_rows: Vec<OnnxGraphPortRow> = outputs.iter().map(|(row, _)| *row).collect();
    let signature = onnx_graph_signature(&inputs, &output_rows).map_err(|_| ())?;
    let tensors = weight_values
        .iter()
        .map(|v| {
            let provenance = match v.key {
                ValueKey::Initializer(index) => format!("onnx-initializer {index}"),
                ValueKey::Constant(node) => format!("onnx-constant {node}"),
                _ => String::new(),
            };
            let (code, width) = adr45_dtype(v.dtype).unwrap_or((0, 0));
            let length = element_count(&v.dims)
                .and_then(|elements| elements.checked_mul(width))
                .unwrap_or(u64::MAX);
            (v.dims.clone(), code, provenance, length, v.constant)
        })
        .collect();
    let mut specialisation = bindings.to_vec();
    specialisation.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    let head = OnnxGraphHead {
        variant: 0,
        signature,
        source_sha256,
        source_length,
        operations,
        records,
        expressions: Vec::new(),
        values,
        input_count,
        weight_count,
        nodes,
        inputs,
        outputs,
        state: Vec::new(),
        classes: vec![OnnxGraphClass::Exact; input_count as usize],
        manifest: Vec::new(),
        bindings: (0..weight_count)
            .map(|k| OnnxGraphWeightBinding {
                value: input_count + k,
                tensor: k,
                lineage: 0,
            })
            .collect(),
        schema_table: profile.schema_ref.clone(),
        passes: ONNX_GRAPH_PASSES.to_vec(),
        specialisation,
    };
    Ok((head, tensors))
}

/// The caps of grammar §13 one section's content must meet.
fn section_within_caps(head: &OnnxGraphHead, tag: u32) -> bool {
    use tenta_execution_artifact::{
        CAP_BINDINGS, CAP_ELEMENTS, CAP_EXPRESSIONS, CAP_FIELDS, CAP_NODES, CAP_OPERATIONS,
        CAP_PASSES, CAP_PER_NODE, CAP_RECORDS, CAP_STATE, CAP_VALUES, CAP_WEIGHTS,
    };
    let within = |length: usize, cap: u64| length as u64 <= cap;
    match tag {
        2 => within(head.operations.len(), CAP_OPERATIONS),
        3 => {
            within(head.records.len(), CAP_RECORDS)
                && head.records.iter().all(|record| {
                    within(record.fields.len(), CAP_FIELDS)
                        && record.fields.iter().all(|field| match field {
                            OnnxGraphField::Ints(values) => within(values.len(), CAP_ELEMENTS),
                            OnnxGraphField::Floats(values) => within(values.len(), CAP_ELEMENTS),
                            _ => true,
                        })
                })
        }
        4 => {
            within(head.expressions.len(), CAP_EXPRESSIONS)
                && within(head.values.len(), CAP_VALUES)
                && u64::from(head.weight_count) <= CAP_WEIGHTS
        }
        5 => {
            within(head.nodes.len(), CAP_NODES)
                && head.nodes.iter().all(|node| {
                    within(node.operands.len(), CAP_PER_NODE)
                        && within(node.results.len(), CAP_PER_NODE)
                })
        }
        7 => within(head.state.len(), CAP_STATE),
        10 => {
            within(head.passes.len(), CAP_PASSES) && within(head.specialisation.len(), CAP_BINDINGS)
        }
        _ => true,
    }
}

fn round64(value: u64) -> u64 {
    value.div_ceil(64) * 64
}

/// The embedded manifest of grammar §11, or `None` when the manifest codec refuses it.
fn manifest_of(
    head: &OnnxGraphHead,
    profile: &ProfileDescriptor,
    tensors: &[WeightSpec<'_, '_>],
    leaves: &[Vec<ChunkDigest>],
) -> Option<Vec<u8>> {
    let mut descriptors = Vec::with_capacity(tensors.len());
    let mut end = 0u64;
    let placeholder = |name: &str, version: u32| {
        SchemaId::new(name, version)
            .ok()
            .map(|id| ContentHash::new(id, [0; 32]))
    };
    for (k, ((dims, code, provenance, length, _), chunks)) in tensors.iter().zip(leaves).enumerate()
    {
        let length = *length;
        let offset = if k == 0 { 0 } else { round64(end) };
        descriptors.push(ManifestTensorDescriptor {
            role: 0,
            name: format!("w{k:08}"),
            dimensions: dims.clone(),
            encoding: tenta_execution_artifact::onnx_graph_weight_encoding(*code),
            span: 0,
            offset,
            length,
            alignment: 64,
            chunks: chunks.clone(),
            hash: placeholder("tentaforge-model-tensor", 2)?,
            provenance: provenance.clone(),
        });
        end = offset.checked_add(length)?;
    }
    if round64(end) > ONNX_GRAPH_ARENA_CAP {
        return None;
    }
    let spans = if tensors.is_empty() {
        Vec::new()
    } else {
        vec![SpanDescriptor {
            ordinal: 0,
            kind: 0,
            arena_offset: 0,
            length: round64(end),
            alignment: 64,
            hash: placeholder("tentaforge-model-span", 2)?,
        }]
    };
    ExecutionManifest {
        profile: profile.clone(),
        model_snapshot_hash: onnx_graph_source_hash(head.source_sha256).ok()?,
        binding_schema_id: "onnx-graph-weights".to_owned(),
        binding_schema_version: 1,
        binding_schema_hash: head.signature.clone(),
        schedule_class: 0,
        schedule_hash: placeholder("tentaforge-execution-schedule", 1)?,
        spans,
        tensors: descriptors,
        sections: Vec::new(),
        regions: Vec::new(),
    }
    .with_derived_hashes()
    .ok()?
    .encode()
    .ok()
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn artifact<'source>(
    target: &mut Target<'_, 'source>,
    inferred: &Inferred<'_, 'source>,
    profile: &ProfileDescriptor,
    source: (&[u8; 32], u64),
    bindings: &[(String, u64)],
    parse_limits: &OnnxGraphParseLimits,
    head_cap: u64,
    materialized: &mut Materialized,
) -> Result<OnnxGraphArtifactParts<'source>, ModelLoadInterrupted> {
    use ConstructionChargeEvent as Event;
    let Ok((mut head, tensors)) = assemble(inferred, profile, *source.0, source.1, bindings) else {
        return Err(refuse_artifact(
            target,
            OnnxArtifactRefusal::ProducerFault {
                rule: "assembly found an unknown value".to_owned(),
            },
        ));
    };
    target.partial().artifact.builder = Some(OnnxGraphHeadBuilder::new(head.variant));
    let encode = |target: &mut Target<'_, 'source>,
                  head: &OnnxGraphHead,
                  tag: u32|
     -> Result<(), ModelLoadInterrupted> {
        let body = head.section(tag);
        charge(
            target,
            ARTIFACT,
            Event::EncodeSection,
            u64::from(tag),
            [
                ChargeAmount::of(2),
                ChargeAmount::ZERO,
                ChargeAmount::of(1 + (body.len() as u64).div_ceil(64)),
                ChargeAmount::ZERO,
            ],
        )?;
        let written = target
            .partial()
            .artifact
            .builder
            .as_ref()
            .map_or(0, |b| b.bytes().len() as u64);
        // the section ends on the next multiple of 8 (grammar 2: zero pad to 8)
        let end = (written + 16 + body.len() as u64).div_ceil(8) * 8;
        if !section_within_caps(head, tag) || end > head_cap {
            return Err(refuse_artifact(
                target,
                OnnxArtifactRefusal::ArtifactLimit { section: tag },
            ));
        }
        let pushed = target
            .partial()
            .artifact
            .builder
            .as_mut()
            .is_some_and(|builder| builder.push(tag, &body).is_ok());
        if !pushed {
            return Err(refuse_artifact(
                target,
                OnnxArtifactRefusal::ProducerFault {
                    rule: "a section out of order".to_owned(),
                },
            ));
        }
        Ok(())
    };
    for tag in 1..=8 {
        encode(target, &head, tag)?;
    }
    let mut weights = Vec::with_capacity(tensors.len());
    for (k, (_, _, _, length, tensor)) in tensors.iter().enumerate() {
        let length = *length;
        charge(
            target,
            ARTIFACT,
            Event::HashWeight,
            k as u64,
            [
                ChargeAmount::of(1),
                ChargeAmount::ZERO,
                ChargeAmount::of(1 + length.div_ceil(65_536)),
                ChargeAmount::ZERO,
            ],
        )?;
        if tensor.is_some_and(is_typed) && !materialized.admit(length) {
            return Err(refuse_artifact(
                target,
                OnnxArtifactRefusal::MaterializedBytes { weight: k as u64 },
            ));
        }
        let bytes = tensor
            .and_then(|tensor| tensor_bytes(tensor, length))
            .filter(|bytes| bytes.len() as u64 == length);
        let Some(bytes) = bytes else {
            return Err(refuse_artifact(
                target,
                OnnxArtifactRefusal::WeightPayload { weight: k as u64 },
            ));
        };
        let leaves = chunk_leaves(&bytes);
        target.partial().artifact.leaves.push(leaves);
        weights.push(bytes);
    }
    // Section 9's manifest: any manifest-codec refusal or an arena past its cap is
    // `ArtifactLimit { section: 9 }` (review M2-2), charged at section 9's event.
    let leaves = target.partial().artifact.leaves.clone();
    let manifest = manifest_of(&head, profile, &tensors, &leaves);
    head.manifest = manifest.clone().unwrap_or_default();
    if manifest.is_none() {
        let body = head.section(9);
        charge(
            target,
            ARTIFACT,
            Event::EncodeSection,
            9,
            [
                ChargeAmount::of(2),
                ChargeAmount::ZERO,
                ChargeAmount::of(1 + (body.len() as u64).div_ceil(64)),
                ChargeAmount::ZERO,
            ],
        )?;
        return Err(refuse_artifact(
            target,
            OnnxArtifactRefusal::ArtifactLimit { section: 9 },
        ));
    }
    for tag in [9, 10] {
        encode(target, &head, tag)?;
    }
    // CheckHead: the head's own parse work, charged before the parse (review M2-1).
    let work = head.parse_work();
    charge(
        target,
        ARTIFACT,
        Event::CheckHead,
        0,
        [
            ChargeAmount::of(1),
            ChargeAmount::ZERO,
            ChargeAmount::of(1) + ChargeAmount::of(work),
            ChargeAmount::ZERO,
        ],
    )?;
    let bytes = target
        .partial()
        .artifact
        .builder
        .as_ref()
        .map(|builder| builder.bytes().to_vec())
        .unwrap_or_default();
    match decode_onnx_graph_head(&bytes, profile, parse_limits) {
        Ok((_, usage)) if usage.work == work => {}
        Ok((_, usage)) => {
            return Err(refuse_artifact(
                target,
                OnnxArtifactRefusal::ProducerFault {
                    rule: format!("parse work {} differs from {work}", usage.work),
                },
            ));
        }
        Err(OnnxGraphRefusal::Budget { category, .. }) => {
            return Err(refuse_artifact(
                target,
                OnnxArtifactRefusal::ArtifactBudget { category },
            ));
        }
        Err(OnnxGraphRefusal::Grammar(rule)) => {
            return Err(refuse_artifact(
                target,
                OnnxArtifactRefusal::ProducerFault { rule },
            ));
        }
    }
    // IdentifyArtifact: the identity exists only for the finished head.
    charge(
        target,
        ARTIFACT,
        Event::IdentifyArtifact,
        0,
        [
            ChargeAmount::of(1),
            ChargeAmount::ZERO,
            ChargeAmount::of(1 + (bytes.len() as u64).div_ceil(65_536)),
            ChargeAmount::ZERO,
        ],
    )?;
    let Some(builder) = target.partial().artifact.builder.take() else {
        return Err(refuse_artifact(
            target,
            OnnxArtifactRefusal::ProducerFault {
                rule: "no head to identify".to_owned(),
            },
        ));
    };
    let Ok((head_bytes, identity)) = builder.finish() else {
        return Err(refuse_artifact(
            target,
            OnnxArtifactRefusal::ProducerFault {
                rule: "an unfinished head".to_owned(),
            },
        ));
    };
    Ok(OnnxGraphArtifactParts {
        head: head_bytes,
        identity,
        signature: head.signature,
        weights,
    })
}

struct OnnxGraphArtifactParts<'source> {
    head: Vec<u8>,
    identity: ContentHash,
    signature: ContentHash,
    weights: Vec<Cow<'source, [u8]>>,
}

/// A stop of the nested S1 builder: its typed refusal becomes this builder's (first-cause rule
/// R6); the nested slot keeps it with the rest of the nested partial.
fn forward_schema_stop(
    target: &mut Target<'_, '_>,
    marker: ModelLoadInterrupted,
) -> ModelLoadInterrupted {
    if let Some(refusal) = target.partial().schema_refusal.clone() {
        target.deposit_refusal(OnnxGraphBuildRefusal::Schema(refusal));
    }
    marker
}

impl<'source> ModelGraphBuilder for OnnxGraphBuilder<'source> {
    type Source = OnnxSourceConstruction<'source>;
    type Partial = OnnxGraphBuildPartial<'source>;
    type Graph = OnnxGraphArtifact<'source>;
    type Refusal = OnnxGraphBuildRefusal;

    fn build(
        &mut self,
        input: ModelGraphBuildInput<'_, Self::Source>,
        target: &mut Target<'_, 'source>,
    ) -> Result<(), ModelLoadInterrupted> {
        let source = input.source();
        // Phases SourceAssociations and Schema: the S1 builder, unchanged, on nested destinations.
        let built = {
            let mut nested = target.nested(|partial| {
                (
                    &mut partial.schema,
                    &mut partial.schema_result,
                    &mut partial.schema_refusal,
                )
            });
            self.schema.build(input, &mut nested)
        };
        if let Err(marker) = built {
            return Err(forward_schema_stop(target, marker));
        }
        let Some(schemas) = target
            .partial()
            .schema_result
            .as_ref()
            .map(|graph| graph.schema().nodes().to_vec())
        else {
            return Ok(());
        };
        let document = source.document();
        let materialized = self.schema.materialized();
        let inferred = inference(target, document, &schemas, &self.bindings, materialized)?;
        // The head's profile is the lowest whose table holds the operations the folding kept (ADR-0045 amendment of
        // 2026-11-01): a document that names only fold-only entries beside the original ten writes a profile 1 head.
        let kept_profile = |kept: &Kept<'_>| {
            // a compile-only entry (Squeeze-13, Unsqueeze-13) is the opset 11 entry its head names
            let named =
                tenta_ir::onnx_schema::head_equivalent(kept.entry()).unwrap_or(kept.entry());
            tenta_ir::onnx_schema::ONNX_SCHEMA_TABLE
                .iter()
                .find(|entry| entry.op_type == named.op_type && entry.since == named.since)
                .map_or(1, |entry| entry.profile)
        };
        // A Conv the original entry does not hold (one spatial axis, a dilation above 1) needs the wider Conv-11.
        let conv_needs_s2 = inferred.kept.iter().any(|kept| {
            tenta_ir::onnx_schema::is_conv_s2(kept.schema.entry()) && !conv_within_s1(&kept.fields)
        });
        // A linear Resize needs the wider Resize-11 (ADR-0045 amendment of 2026-12-01).
        let resize_needs_s2 = inferred.kept.iter().any(|kept| {
            tenta_ir::onnx_schema::is_resize_wide(kept.schema.entry())
                && resize_is_linear(&kept.fields)
        });
        // a constant list node is Constant-11 in a head of version 7 (the entry is the original's, the realization version 7's)
        let widest = inferred.kept.iter().map(kept_profile).max().unwrap_or(1);
        let widest = if inferred.kept.iter().any(|k| k.list) {
            widest.max(CONSTANT_LIST_PROFILE)
        } else {
            widest
        };
        let widest = if conv_needs_s2 { widest.max(6) } else { widest };
        let version = if resize_needs_s2 {
            widest.max(tenta_ir::onnx_schema::RESIZE_WIDENED_PROFILE)
        } else {
            widest
        };
        let profile = match onnx_graph_profile_for(version) {
            Ok(profile) => profile,
            Err(_) => {
                return Err(refuse(
                    target,
                    OnnxInferenceRefusal::ProducerFault {
                        rule: "the profile hashes",
                    },
                ));
            }
        };
        let source_sha256 = document.sha256();
        let parts = artifact(
            target,
            &inferred,
            &profile,
            (&source_sha256, document.file_len()),
            &self.bindings,
            &self.parse_limits,
            self.head_cap,
            self.schema.materialized(),
        )?;
        let Some(schema) = target.partial().schema_result.take() else {
            return Ok(());
        };
        target.deposit_result(OnnxGraphArtifact {
            schema,
            head: parts.head,
            identity: parts.identity,
            profile,
            signature: parts.signature,
            weights: parts.weights,
        });
        Ok(())
    }
}
