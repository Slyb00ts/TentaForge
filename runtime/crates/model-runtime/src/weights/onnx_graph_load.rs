// =============================================================================
// File: onnx_graph_load.rs
// Description: B1–B3 of one ONNX file as one call pair for a host that loads the graph on a
//              backend (TF-P02-080 S3, contract section 10): prepare the retained construction,
//              then run its stages to the onnx-graph v1 head.
// Example: let mut construction =
//              prepare_onnx_graph(&bytes, bindings, &OnnxGraphAllowance::DEFAULT)?;
//          build_onnx_graph(&mut construction)?; let artifact = construction.result();
// =============================================================================

//! **The same stages the S2 harness runs, in one place a host can call.** The reader admits the
//! document; the converter turns it into the retained source; a registry pass names the tensors
//! and the mapping maps each to itself under a positional canonical name; the construction then
//! runs the common stages (artifact, manifest, registry, mapping) and the ONNX graph builder (B2,
//! B3). The construction is returned to the caller, who keeps it until the weights it borrows have
//! been written to the backend (S2 contract §6).
//!
//! **What a construction may grow to** (TF-P02-080 S4d, construction review). B1–B3 borrow every
//! raw and external weight from the document; what they allocate is structure — the reader's
//! wire fields and documents, the construction's objects, names and shape slots, and the head —
//! plus the typed payloads and folded operands they materialize. [`OnnxGraphAllowance`] limits each
//! of these where it is counted: the reader's `fields`, the construction budget's objects, text
//! bytes and shape slots, the head cap, and the materialization cap. Every limit refuses before
//! the allocation it guards; a host funds the construction from these figures.

use super::load::{
    ArtifactStage, ManifestStage, MappedStage, ModelGraphConstruction, ModelLoadBudget,
    ModelMappingInput, RegistryStage,
};
use super::onnx_graph::{OnnxGraphBuildPartial, OnnxGraphBuilder};
use super::onnx_schema::ATTRIBUTE_LIST_COPIES;
use super::{
    CanonicalTensorMapping, CanonicalTensorName, OnnxSourceConstruction, OnnxWeightSource,
    SourceTensorDescriptor,
};
use crate::component::{ComponentId, ComponentKind, ModelComponentRef};
use crate::error::ModelLoadInterrupted;
use tenta_execution_artifact::ONNX_GRAPH_HEAD_CAP;
use tenta_graph::{ConstructionBudget, ConstructionCharge};
use tenta_model_formats::onnx::{
    ModelBudget, OnnxBudget, OnnxError, OnnxGraphLimits, OnnxLimits, OnnxWireScan, ProtoLimits,
    read_model,
};

/// Why a file did not reach the construction.
#[derive(Debug)]
pub enum OnnxGraphPrepareRefusal {
    /// The reader refused the document.
    Read(OnnxError),
    /// The converter stopped.
    Interrupted(ModelLoadInterrupted),
    /// A canonical name or a component identity could not be formed.
    Identity(&'static str),
}

/// The limits one construction runs under (S4d). [`Self::DEFAULT`] is the reader's, the
/// construction budget's and the head grammar's own limits, with no materialization cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnnxGraphAllowance {
    /// The reader's wire fields, over every message it reads (`ProtoLimits::fields`).
    pub fields: u64,
    /// The construction budget's limits (objects, text bytes, work, shape slots).
    pub construction: ConstructionCharge,
    /// The head's byte cap, never above [`ONNX_GRAPH_HEAD_CAP`].
    pub head_bytes: u64,
    /// The `ints` attribute, folded operand and typed payload bytes B1–B3 may hold materialized
    /// at once (a host derives it with [`onnx_materialization_bound`]).
    pub materialized_bytes: u64,
}

impl OnnxGraphAllowance {
    /// The limits of the reader, the construction budget and the head grammar themselves.
    pub const DEFAULT: Self = Self {
        fields: 1_000_000,
        construction: ConstructionBudget::DEFAULT_LIMITS,
        head_bytes: ONNX_GRAPH_HEAD_CAP,
        materialized_bytes: u64::MAX,
    };
}

/// **The most payload bytes B1–B3 hold materialized at once** for a document `scan` describes (S4d
/// construction review, round 3), as [`OnnxGraphBuilder::with_materialization_cap`] admits them:
///
/// - every `ints` attribute value, eight bytes in each of its at most four live copies;
/// - while a node is inferred, its folded operands: each vector at most the bytes of its tensor's
///   values (eight per varint, the fixed-width and `raw_data` bytes as they are), plus a typed
///   payload's own copy until the vector is read from it — so at most twice the typed bytes and
///   once the raw bytes, two operands being two tensors (one tensor folded twice is past every
///   rule, and refused);
/// - afterwards (the folds given back), every typed weight once, within the typed term.
///
/// `32 × attribute ints + 2 × (8 × tensor varints + tensor fixed bytes) + raw bytes`, saturating.
/// It is an upper bound for a document the reader admits; a document that needs more is refused
/// `MaterializedBytes` before the allocation, never overrun.
#[must_use]
pub const fn onnx_materialization_bound(scan: &OnnxWireScan) -> u64 {
    let lists = scan
        .attribute_ints
        .saturating_mul(8)
        .saturating_mul(ATTRIBUTE_LIST_COPIES);
    let typed = scan
        .tensor_varints
        .saturating_mul(8)
        .saturating_add(scan.tensor_fixed_bytes);
    lists
        .saturating_add(typed.saturating_mul(2))
        .saturating_add(scan.raw_bytes)
}

/// The construction of one ONNX graph, as [`prepare_onnx_graph`] returns it.
pub type OnnxGraphConstruction<'a> = ModelGraphConstruction<OnnxGraphBuilder<'a>>;

fn budget(fields: u64) -> Result<ModelBudget, OnnxGraphPrepareRefusal> {
    let wire = ProtoLimits {
        fields: fields.min(ProtoLimits::default().fields),
        ..ProtoLimits::default()
    };
    Ok(ModelBudget::new(
        OnnxBudget::new(OnnxLimits::default(), wire).map_err(OnnxGraphPrepareRefusal::Read)?,
        OnnxGraphLimits::default(),
    ))
}

fn converted(
    bytes: &[u8],
    fields: u64,
) -> Result<OnnxSourceConstruction<'_>, OnnxGraphPrepareRefusal> {
    let document = read_model(bytes, "model.onnx", &[], &mut budget(fields)?)
        .map_err(OnnxGraphPrepareRefusal::Read)?;
    let mut construction = OnnxSourceConstruction::holding(document);
    OnnxWeightSource::of(&mut construction).map_err(OnnxGraphPrepareRefusal::Interrupted)?;
    Ok(construction)
}

/// The retained construction of `bytes` with the specialisation `bindings`, before any stage ran,
/// under `allowance`'s limits (the reader's now, the construction's and the head's when its stages
/// run). The reader's and the construction budget's limits are never raised past their own.
///
/// # Errors
/// A document the reader refuses (a field past the allowance among them), a conversion or registry
/// stop, or an identity that cannot form.
pub fn prepare_onnx_graph<'a>(
    bytes: &'a [u8],
    bindings: Vec<(String, u64)>,
    allowance: &OnnxGraphAllowance,
) -> Result<OnnxGraphConstruction<'a>, OnnxGraphPrepareRefusal> {
    // One conversion (implementation review LOW-7: the file was read twice). The mapping names
    // each source tensor positionally, in the registry's order (its names are the sorted tensor
    // names); a duplicate name is left to the construction's own registry stage, which refuses it
    // with its cause retained.
    let source = converted(bytes, allowance.fields)?;
    let completed = source
        .completed()
        .ok_or(OnnxGraphPrepareRefusal::Identity("source"))?;
    let mut names: Vec<&str> = crate::weights::WeightArtifactSource::tensors(completed)
        .iter()
        .map(SourceTensorDescriptor::name)
        .collect();
    names.sort_unstable();
    names.dedup();
    let mut mapping = CanonicalTensorMapping::new();
    for (index, tensor) in names.iter().enumerate() {
        let canonical = CanonicalTensorName::new(&format!("t{index}"))
            .map_err(|_| OnnxGraphPrepareRefusal::Identity("canonical name"))?;
        mapping
            .map(canonical, tensor)
            .map_err(|_| OnnxGraphPrepareRefusal::Identity("mapping"))?;
    }
    let component = ModelComponentRef::new(
        ComponentId::parse("onnx-graph", 1)
            .map_err(|_| OnnxGraphPrepareRefusal::Identity("component"))?,
        ComponentKind::Target,
        crate::weights::WeightArtifactSource::artifact_hash(completed).clone(),
        1,
        crate::weights::WeightArtifactSource::format(completed).clone(),
    );
    Ok(ModelGraphConstruction::prepare(
        source,
        component,
        ModelMappingInput::Explicit(mapping),
        Vec::new(),
        OnnxGraphBuilder::new(bindings)
            .with_head_cap(allowance.head_bytes)
            .with_materialization_cap(allowance.materialized_bytes),
        OnnxGraphBuildPartial::new(),
        ModelLoadBudget::new(within(allowance.construction)),
    ))
}

/// `limits`, each never above the construction budget's own.
const fn within(limits: ConstructionCharge) -> ConstructionCharge {
    let default = ConstructionBudget::DEFAULT_LIMITS;
    const fn min(a: u64, b: u64) -> u64 {
        if a < b { a } else { b }
    }
    ConstructionCharge {
        objects: min(limits.objects, default.objects),
        text_bytes: min(limits.text_bytes, default.text_bytes),
        work: min(limits.work, default.work),
        shape_slots: min(limits.shape_slots, default.shape_slots),
    }
}

/// Runs the construction's stages to the head: artifact, manifest, registry, mapping, then the
/// graph builder (B2, B3). Every partial result and the first cause stay in the construction.
///
/// # Errors
/// The stage that stopped; its cause is the construction's.
pub fn build_onnx_graph(
    construction: &mut OnnxGraphConstruction<'_>,
) -> Result<(), ModelLoadInterrupted> {
    ArtifactStage::of(construction.stage_body())
        .and_then(ArtifactStage::bind)
        .and_then(ManifestStage::registry)
        .and_then(RegistryStage::map)?;
    MappedStage::build(construction)
}
