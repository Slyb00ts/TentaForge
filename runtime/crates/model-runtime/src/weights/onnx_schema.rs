// =============================================================================
// File: weights/onnx_schema.rs
// Description: B2 for ONNX, slice S1 (TF-P02-080): phase `Schema` resolves every top-level node of
//              the retained original document to an entry of the S1 schema table, checks its
//              operands and attributes, normalizes and admits it, charging every event of the S1
//              charge table before the work it pays for and retaining partial results.
// Example: MappedStage::build(&mut construction) with OnnxSchemaBuilder::new() as its builder.
// =============================================================================

//! The accepted S1 readiness packet (`evidence/TF-P02-080/s1-yunet-b2-readiness-20261004/`) is the
//! specification: `contract.md` for the order of the checks and the refusals, `charge-table.md` for
//! the four events and their bundles, `corpus.md` for the controls.
//!
//! [`OnnxSchemaBuilder`] is the Graph-purpose builder of an ONNX load. It runs the B1
//! [`OnnxAssociationBuilder`] on destinations nested in its own partial (phase
//! `SourceAssociations`, unchanged), then phase `Schema` on the same retained document and the same
//! cumulative lender. The table and the pure resolve, operand, normalize and admit functions are
//! `tenta_ir::onnx_schema`'s; this module sequences them, charges each event first, records each
//! completed node in the partial, and turns a typed answer into a refusal that owns the strings it
//! names (copies paid by the events' diagnostic reservations). Nothing is registered with
//! `IrRegistry`; that is S3's.

use super::OnnxSourceConstruction;
use super::load::{ModelGraphBuildInput, ModelGraphBuildTarget, ModelGraphBuilder};
use super::onnx_association::{
    OnnxAssociationBuilder, OnnxAssociationPartial, OnnxAssociationRefusal, OnnxSourceAssociations,
};
use crate::error::ModelLoadInterrupted;
use tenta_graph::{
    ChargeAmount, ConstructionChargeEvent, ConstructionChargeRequest, ConstructionChargeSite,
    ConstructionPhase,
};
use tenta_ir::onnx_schema::{
    ONNX_COMPILE_PROFILE_FOLD, ONNX_SCHEMA_TABLE_COMPILE_ONLY, ONNX_SCHEMA_TABLE_FOLD_ONLY,
    OnnxAdmitRefusal, OnnxAttributeInput, OnnxAttributeKind, OnnxNormalizedRecord,
    OnnxOperandRefusal, OnnxResolveRefusal, OnnxSchemaEntry, admit, check_operands, kind_matches,
    normalize, op_type_profile, operator_versions, resolve, table_names,
};
use tenta_model_formats::onnx::{Attribute, NodeDocument, Payload, WireValue};

const PHASE: ConstructionPhase = ConstructionPhase::Schema;

/// One resolved, normalized and admitted node.
#[derive(Clone, Debug, PartialEq)]
pub struct OnnxNodeSchema {
    entry: &'static OnnxSchemaEntry,
    record: OnnxNormalizedRecord,
}

impl OnnxNodeSchema {
    /// The schema-table entry the node resolved to.
    #[must_use]
    pub const fn entry(&self) -> &'static OnnxSchemaEntry {
        self.entry
    }
    /// The node's normalized attributes.
    #[must_use]
    pub const fn record(&self) -> &OnnxNormalizedRecord {
        &self.record
    }
}

/// The phase's partial progress: the site of the last event requested (recorded before the
/// request) and, in node order, every node completed so far. A stop leaves them in place.
#[derive(Debug, Default)]
pub struct OnnxSchemaPartial {
    site: Option<ConstructionChargeSite>,
    nodes: Vec<OnnxNodeSchema>,
}

impl OnnxSchemaPartial {
    #[must_use]
    pub const fn site(&self) -> Option<ConstructionChargeSite> {
        self.site
    }
    #[must_use]
    pub fn nodes(&self) -> &[OnnxNodeSchema] {
        &self.nodes
    }
}

/// Why a node is refused, in the order of contract section 3. Each variant owns the strings it
/// names, so it outlives the borrowed document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OnnxSchemaRefusalKind {
    MissingImport {
        ir: u64,
    },
    UnregisteredDomain {
        domain: String,
        op_type: String,
    },
    ImportOutOfRange {
        import: u64,
        max: u64,
    },
    UnregisteredOperator {
        op_type: String,
    },
    NoVersionAtImport {
        op_type: String,
        import: u64,
    },
    UnregisteredVersion {
        op_type: String,
        since: u64,
        import: u64,
    },
    InputArity {
        op_type: String,
        refusal: OnnxOperandRefusal,
    },
    OutputArity {
        op_type: String,
        refusal: OnnxOperandRefusal,
    },
    UnknownAttribute {
        op_type: String,
        attribute: String,
    },
    AttributeType {
        op_type: String,
        attribute: String,
    },
    MissingRequiredAttribute {
        op_type: String,
        attribute: String,
    },
    AttributeValue {
        op_type: String,
        attribute: String,
    },
    AttributeNotAdmitted {
        op_type: String,
        attribute: String,
    },
    /// A named optional input the subset does not admit (erratum E-1: Resize `sizes`).
    InputNotAdmitted {
        op_type: String,
        input: String,
    },
    OutputNotAdmitted {
        op_type: String,
        output: String,
    },
    /// An `ints` attribute whose values would take the construction past its materialization
    /// allowance (S4d construction review, round 3); nothing was allocated for them.
    MaterializedBytes {
        op_type: String,
        attribute: String,
    },
    /// The allocator refused the storage of an `ints` attribute the allowance admitted: its raw
    /// cause, kept distinct from every content refusal.
    AttributeAllocation {
        op_type: String,
        attribute: String,
        cause: std::collections::TryReserveError,
    },
}

/// The phase's typed refusal: the node position and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnnxSchemaRefusal {
    node: u64,
    kind: OnnxSchemaRefusalKind,
}

impl OnnxSchemaRefusal {
    #[must_use]
    pub const fn node(&self) -> u64 {
        self.node
    }
    #[must_use]
    pub const fn kind(&self) -> &OnnxSchemaRefusalKind {
        &self.kind
    }
}

/// The completed result of phase `Schema`: one record per top-level node, in node order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OnnxSchemaResolution {
    nodes: Vec<OnnxNodeSchema>,
}

impl OnnxSchemaResolution {
    #[must_use]
    pub fn nodes(&self) -> &[OnnxNodeSchema] {
        &self.nodes
    }
}

/// The builder's result: the B1 associations and the S1 schema resolution.
#[derive(Clone, Debug, PartialEq)]
pub struct OnnxSchemaGraph<'source> {
    associations: OnnxSourceAssociations<'source>,
    schema: OnnxSchemaResolution,
    /// The `onnx-graph` profile version whose table the nodes resolved against (1 unless the document names an entry
    /// version 2 adds).
    profile: u32,
}

impl<'source> OnnxSchemaGraph<'source> {
    #[must_use]
    pub const fn associations(&self) -> &OnnxSourceAssociations<'source> {
        &self.associations
    }
    #[must_use]
    pub const fn schema(&self) -> &OnnxSchemaResolution {
        &self.schema
    }
    /// The profile version of the table the nodes resolved against.
    #[must_use]
    pub const fn profile(&self) -> u32 {
        self.profile
    }
}

/// The builder's typed refusal: the phase that refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OnnxSchemaBuildRefusal {
    Association(OnnxAssociationRefusal),
    Schema(OnnxSchemaRefusal),
}

/// The builder's partial progress: the B1 association destinations (partial, result, refusal),
/// nested here so a stop in either phase retains them, and the `Schema` phase's own partial.
#[derive(Debug, Default)]
pub struct OnnxSchemaBuildPartial<'source> {
    associations: OnnxAssociationPartial<'source>,
    association_result: Option<OnnxSourceAssociations<'source>>,
    association_refusal: Option<OnnxAssociationRefusal>,
    schema: OnnxSchemaPartial,
}

impl<'source> OnnxSchemaBuildPartial<'source> {
    /// An empty partial, for the caller to hand to `ModelGraphConstruction::prepare`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            associations: OnnxAssociationPartial::new(),
            association_result: None,
            association_refusal: None,
            schema: OnnxSchemaPartial {
                site: None,
                nodes: Vec::new(),
            },
        }
    }
    /// The B1 association partial.
    #[must_use]
    pub const fn associations(&self) -> &OnnxAssociationPartial<'source> {
        &self.associations
    }
    /// The B1 associations, once phase `SourceAssociations` completed and until the result takes
    /// them.
    #[must_use]
    pub const fn association_result(&self) -> Option<&OnnxSourceAssociations<'source>> {
        self.association_result.as_ref()
    }
    /// The `Schema` phase's partial.
    #[must_use]
    pub const fn schema(&self) -> &OnnxSchemaPartial {
        &self.schema
    }
}

/// **How many copies of one `ints` attribute B1–B3 may hold at once** (S4d construction review,
/// round 3): in B3, the normalized record S1 keeps; B3's copy of every node's schema; the working
/// copy of the node being inferred (kept with the node when it survives); and the list its rule
/// reads. S1 holds at most two: the record and the sorted copy `Transpose`'s admission checks.
/// Every copy made after a rule has checked a list's length against the node's rank (eight axes
/// at most) is structure, funded per wire field. Measured: a 300,000-axis `perm` peaks at four
/// copies plus 22 KB (`an_ints_attribute_is_funded_before_it_is_materialized`).
///
/// The constant holds only while every `Kind::Ints` attribute in the operator schema table has a
/// length rule (the attribute entry's `max_len`, enforced in `infer`); the ir crate's test
/// `every_ints_attribute_has_a_length_rule` fails when a new one lacks it.
pub(crate) const ATTRIBUTE_LIST_COPIES: u64 = 4;

/// The payload bytes B1–B3 hold materialized now, against their allowance (S4d): `ints`
/// attributes, folded operands and typed weights. Each is admitted before it is allocated; a
/// folded operand's bytes are given back once its node is inferred.
#[derive(Debug)]
pub(crate) struct Materialized {
    pub(crate) cap: u64,
    pub(crate) used: u64,
}

impl Materialized {
    /// Admits `bytes` more before they are allocated; `false` past the allowance.
    pub(crate) fn admit(&mut self, bytes: u64) -> bool {
        match self.used.checked_add(bytes) {
            Some(used) if used <= self.cap => {
                self.used = used;
                true
            }
            _ => false,
        }
    }

    /// Gives back `bytes` whose storage has been dropped.
    pub(crate) fn release(&mut self, bytes: u64) {
        self.used = self.used.saturating_sub(bytes);
    }
}

/// The Graph-purpose builder of an ONNX load: B1 associations, then S1 schema resolution.
#[derive(Debug)]
pub struct OnnxSchemaBuilder<'source> {
    associations: OnnxAssociationBuilder<'source>,
    materialized: Materialized,
}

impl Default for OnnxSchemaBuilder<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl OnnxSchemaBuilder<'_> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            associations: OnnxAssociationBuilder::new(),
            materialized: Materialized {
                cap: u64::MAX,
                used: 0,
            },
        }
    }

    /// The builder whose `ints` attributes are admitted against `cap` materialized bytes, the
    /// allowance B3 then continues with (S4d).
    #[must_use]
    pub(crate) const fn with_materialization_cap(mut self, cap: u64) -> Self {
        self.materialized.cap = cap;
        self
    }

    /// The materialized bytes so far and their allowance, for B3 to continue with.
    pub(crate) const fn materialized(&mut self) -> &mut Materialized {
        &mut self.materialized
    }
}

type Target<'target, 'source> = ModelGraphBuildTarget<
    'target,
    OnnxSchemaBuildPartial<'source>,
    OnnxSchemaGraph<'source>,
    OnnxSchemaBuildRefusal,
>;

fn count(value: usize) -> ChargeAmount {
    ChargeAmount::count(value)
}

/// Records the site in the partial first, then requests the bundle (charge contract section 5).
fn charge(
    target: &mut Target<'_, '_>,
    event: ConstructionChargeEvent,
    node: u64,
    bundle: [ChargeAmount; 4],
) -> Result<(), ModelLoadInterrupted> {
    let site = ConstructionChargeSite::new(PHASE, event, node);
    target.partial().schema.site = Some(site);
    let [objects, text, work, shape] = bundle;
    target
        .charges()
        .charge(
            site,
            ConstructionChargeRequest::bundle(objects, text, work, shape),
        )
        .map_err(|_| ModelLoadInterrupted::Budget { phase: PHASE })
}

/// Deposits the typed refusal and returns the builder marker rule R6 accepts.
fn refuse(
    target: &mut Target<'_, '_>,
    node: u64,
    kind: OnnxSchemaRefusalKind,
) -> ModelLoadInterrupted {
    target.deposit_refusal(OnnxSchemaBuildRefusal::Schema(OnnxSchemaRefusal {
        node,
        kind,
    }));
    ModelLoadInterrupted::Builder { phase: PHASE }
}

/// Decodes a present attribute in the kind its entry declares (the caller has checked the kind).
/// Integers are the proto2 `int64` reinterpretation of the wire varint; the float is the
/// little-endian `fixed32`. A malformed value decodes to nothing. `None` for a list, which
/// [`materialize_ints`] reads against the allowance.
fn decode<'a>(
    attribute: &Attribute<'a>,
    kind: OnnxAttributeKind,
) -> Option<OnnxAttributeInput<'a>> {
    let fields = attribute.source_fields();
    let last = |number: u32| fields.iter().rev().find(|field| field.number() == number);
    Some(match kind {
        OnnxAttributeKind::Float => {
            let value = match last(2).map(|field| field.value()) {
                Some(WireValue::Fixed32(bytes)) => <[u8; 4]>::try_from(*bytes)
                    .map(f32::from_le_bytes)
                    .unwrap_or(f32::NAN),
                _ => f32::NAN,
            };
            OnnxAttributeInput::Float(value)
        }
        OnnxAttributeKind::Int => {
            let value = match last(3).map(|field| field.value()) {
                Some(WireValue::Varint(value)) => i64::from_ne_bytes(value.to_ne_bytes()),
                _ => 0,
            };
            OnnxAttributeInput::Int(value)
        }
        OnnxAttributeKind::String => match last(4).map(|field| field.value()) {
            Some(WireValue::Bytes(bytes)) => OnnxAttributeInput::Text(bytes),
            _ => OnnxAttributeInput::Text(&[]),
        },
        OnnxAttributeKind::Ints => return None,
        // TF-P02-080 S2: a Constant's `value` through the reader's own attribute tensor parse.
        OnnxAttributeKind::Tensor => OnnxAttributeInput::Tensor {
            external: attribute.tensors().first().is_none_or(|tensor| {
                matches!(
                    tensor.payload(),
                    Payload::External { .. } | Payload::ExternalUnresolved { .. }
                )
            }),
        },
        OnnxAttributeKind::SparseTensor => OnnxAttributeInput::SparseTensor,
    })
}

/// An `ints` attribute's values, packed or unpacked, in wire order, read from the borrowed fields
/// without allocating: what [`elements`] counts and [`materialize_ints`] stores. A malformed packed
/// tail ends its field.
fn ints<'a>(attribute: &'a Attribute<'_>) -> impl Iterator<Item = i64> + 'a {
    attribute
        .source_fields()
        .iter()
        .filter(|field| field.number() == 8)
        .flat_map(|field| {
            let (single, packed) = match field.value() {
                WireValue::Varint(value) => (Some(*value), &[][..]),
                WireValue::Bytes(packed) => (None, *packed),
                _ => (None, &[][..]),
            };
            let mut position = 0;
            single
                .into_iter()
                .chain(std::iter::from_fn(move || varint(packed, &mut position)))
        })
        .map(|value| i64::from_ne_bytes(value.to_ne_bytes()))
}

/// Why an `ints` attribute was not materialized.
enum IntsRefusal {
    /// Past the allowance: nothing was allocated.
    Allowance,
    /// The allocator's raw refusal of storage the allowance admitted.
    Allocation(std::collections::TryReserveError),
}

/// An `ints` attribute's values, admitted against the allowance at
/// [`ATTRIBUTE_LIST_COPIES`] eight-byte copies of each before its storage is reserved, exactly
/// once, at its counted length (S4d construction review, round 3).
fn materialize_ints(
    attribute: &Attribute<'_>,
    materialized: &mut Materialized,
) -> Result<Vec<i64>, IntsRefusal> {
    let count = ints(attribute).count();
    let bytes = (count as u64).saturating_mul(8 * ATTRIBUTE_LIST_COPIES);
    if !materialized.admit(bytes) {
        return Err(IntsRefusal::Allowance);
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(IntsRefusal::Allocation)?;
    values.extend(ints(attribute).take(count));
    Ok(values)
}

/// One unsigned varint of a packed list; `None` at the end or on a malformed tail.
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

/// `n` of a `CheckAttribute` event: the list length, the string length, or 1 for a scalar (or a
/// kind the table never declares).
fn elements(attribute: &Attribute<'_>) -> usize {
    let fields = attribute.source_fields();
    match attribute.kind() {
        3 => fields
            .iter()
            .rev()
            .find(|field| field.number() == 4)
            .and_then(|field| match field.value() {
                WireValue::Bytes(bytes) => Some(bytes.len()),
                _ => None,
            })
            .unwrap_or(0),
        7 => ints(attribute).count(),
        _ => 1,
    }
}

fn resolve_refusal(
    refusal: OnnxResolveRefusal,
    domain: &str,
    op_type: &str,
) -> OnnxSchemaRefusalKind {
    match refusal {
        OnnxResolveRefusal::MissingImport { ir } => OnnxSchemaRefusalKind::MissingImport { ir },
        OnnxResolveRefusal::UnregisteredDomain => OnnxSchemaRefusalKind::UnregisteredDomain {
            domain: domain.to_owned(),
            op_type: op_type.to_owned(),
        },
        OnnxResolveRefusal::ImportOutOfRange { import } => {
            OnnxSchemaRefusalKind::ImportOutOfRange {
                import,
                max: tenta_ir::onnx_schema::ONNX_SPEC_MAX_OPSET,
            }
        }
        OnnxResolveRefusal::UnregisteredOperator => OnnxSchemaRefusalKind::UnregisteredOperator {
            op_type: op_type.to_owned(),
        },
        OnnxResolveRefusal::NoVersionAtImport { import } => {
            OnnxSchemaRefusalKind::NoVersionAtImport {
                op_type: op_type.to_owned(),
                import,
            }
        }
        OnnxResolveRefusal::UnregisteredVersion { since, import } => {
            OnnxSchemaRefusalKind::UnregisteredVersion {
                op_type: op_type.to_owned(),
                since,
                import,
            }
        }
    }
}

/// The lowest table that names every node's operator: the compile table when a node of the default domain is one of
/// the fold-only entries (Gather, Shape, Unsqueeze), else the profile that first holds the node's operator (version 2
/// for Concat, Mul and Slice, and so on), else profile 1. The head's own profile is chosen later, from the nodes the
/// folding keeps.
fn lowest_profile(nodes: &[NodeDocument<'_>]) -> u32 {
    // Gather and Shape (fold-only), and Squeeze and Unsqueeze, whose opset 13 forms (`axes` an input) only the compile table holds
    let folds = |node: &NodeDocument<'_>| {
        canonical(node.domain()).is_empty()
            && (ONNX_SCHEMA_TABLE_FOLD_ONLY
                .iter()
                .chain(ONNX_SCHEMA_TABLE_COMPILE_ONLY.iter())
                .any(|entry| entry.op_type == node.op_type())
                // Gather is a version 7 entry (the embedding) and still folds a shape: the compile table holds both
                || node.op_type() == "Gather")
    };
    if nodes.iter().any(folds) {
        ONNX_COMPILE_PROFILE_FOLD
    } else {
        nodes
            .iter()
            .filter(|node| canonical(node.domain()).is_empty())
            .map(|node| op_type_profile(node.op_type()))
            .max()
            .unwrap_or(1)
            .max(1)
    }
}

/// The canonical domain: `""` for both spellings of `ai.onnx`.
fn canonical(domain: &str) -> &str {
    if domain == "ai.onnx" { "" } else { domain }
}

/// Phase `Schema` on one node: the four events in order, each charged before its work (charge
/// table section 2), and the node's record retained in the partial on success.
fn schema_node(
    target: &mut Target<'_, '_>,
    materialized: &mut Materialized,
    profile: u32,
    ir: u64,
    opsets: &[(&str, u64)],
    index: u64,
    node: &NodeDocument<'_>,
) -> Result<(), ModelLoadInterrupted> {
    use ConstructionChargeEvent as Event;
    let op_type = node.op_type();
    let domain = canonical(node.domain());
    let q = count(op_type.len());
    let delta = count(domain.len());
    let versions = operator_versions(profile, op_type).map_or(0, <[u64]>::len);

    // ResolveNode: (2, q + δ, text_probe(N, q) + probe(V), 0).
    charge(
        target,
        Event::ResolveNode,
        index,
        [
            ChargeAmount::of(2),
            q + delta,
            ChargeAmount::text_probe(ChargeAmount::of(table_names(profile)), q)
                + ChargeAmount::probe(count(versions)),
            ChargeAmount::ZERO,
        ],
    )?;
    let import = opsets
        .iter()
        .find(|(imported, _)| canonical(imported) == domain)
        .map(|(_, version)| *version);
    let entry = match resolve(profile, ir, domain, import, op_type) {
        // Every table below version 6 holds the narrow Conv-11; a node is admitted against the wider one and the head names the narrow
        // one again when the node is within it (ADR-0045 amendment of 2026-11-01, 1-D, dilated and depthwise Conv)
        Ok(entry) if entry.op_type == "Conv" && !tenta_ir::onnx_schema::is_conv_s2(entry) => {
            tenta_ir::onnx_schema::conv_s2_entry()
        }
        // Every table below version 8 holds the narrow Resize-11; a node is admitted against the wider one and the head names the
        // narrow one again unless a kept Resize is linear (ADR-0045 amendment of 2026-12-01, the linear Resize)
        Ok(entry) if entry.op_type == "Resize" && !tenta_ir::onnx_schema::is_resize_wide(entry) => {
            tenta_ir::onnx_schema::resize_s2_entry()
        }
        Ok(entry) => entry,
        Err(refusal) => {
            return Err(refuse(
                target,
                index,
                resolve_refusal(refusal, domain, op_type),
            ));
        }
    };
    // Resize-13 made `roi` optional (an empty name stands for no regions of interest, which Resize-11's admitted subset has anyway)
    let named_roi = ["_roi"];
    let relaxed: Vec<&str>;
    let inputs = if op_type == "Resize"
        && import.is_some_and(|import| import >= 13)
        && node.inputs().get(1).is_some_and(|name| name.is_empty())
    {
        relaxed = node
            .inputs()
            .iter()
            .enumerate()
            .map(|(at, name)| if at == 1 { named_roi[0] } else { *name })
            .collect();
        relaxed.as_slice()
    } else {
        node.inputs()
    };
    if let Err(refusal) = check_operands(entry.inputs, inputs) {
        return Err(refuse(
            target,
            index,
            OnnxSchemaRefusalKind::InputArity {
                op_type: op_type.to_owned(),
                refusal,
            },
        ));
    }
    if let Err(refusal) = check_operands(entry.outputs, node.outputs()) {
        return Err(refuse(
            target,
            index,
            OnnxSchemaRefusalKind::OutputArity {
                op_type: op_type.to_owned(),
                refusal,
            },
        ));
    }

    // CheckAttribute, once per present attribute in node order:
    // (1, q + a, text_probe(A, a) + 1 + n, 0).
    let defined = count(entry.attributes.len());
    let mut present = Vec::with_capacity(node.attributes().len());
    let mut copied = 0usize;
    for attribute in node.attributes() {
        let name = attribute.name();
        let a = count(name.len());
        charge(
            target,
            Event::CheckAttribute,
            index,
            [
                ChargeAmount::of(1),
                q + a,
                ChargeAmount::text_probe(defined, a)
                    + ChargeAmount::of(1)
                    + count(elements(attribute)),
                ChargeAmount::ZERO,
            ],
        )?;
        let Some(position) = entry.attribute_index(name) else {
            // an attribute a later version added, stated at its default: the entry's behaviour (version aliases)
            if import
                .zip(decode(attribute, OnnxAttributeKind::Int))
                .is_some_and(|(import, value)| {
                    matches!(
                        value,
                        OnnxAttributeInput::Int(stated)
                            if tenta_ir::onnx_schema::alias_attribute_default(op_type, name, import) == Some(stated)
                    )
                })
            {
                continue;
            }
            return Err(refuse(
                target,
                index,
                OnnxSchemaRefusalKind::UnknownAttribute {
                    op_type: op_type.to_owned(),
                    attribute: name.to_owned(),
                },
            ));
        };
        if !kind_matches(entry, position, attribute.kind()) {
            return Err(refuse(
                target,
                index,
                OnnxSchemaRefusalKind::AttributeType {
                    op_type: op_type.to_owned(),
                    attribute: name.to_owned(),
                },
            ));
        }
        let Some(kind) = entry.attributes.get(position).map(|schema| schema.kind) else {
            return Err(refuse(
                target,
                index,
                OnnxSchemaRefusalKind::UnknownAttribute {
                    op_type: op_type.to_owned(),
                    attribute: name.to_owned(),
                },
            ));
        };
        let value = match decode(attribute, kind) {
            Some(value) => value,
            None => match materialize_ints(attribute, materialized) {
                Ok(values) => {
                    copied += values.len();
                    OnnxAttributeInput::Ints(values)
                }
                Err(refusal) => {
                    let (op_type, attribute) = (op_type.to_owned(), name.to_owned());
                    let kind = match refusal {
                        IntsRefusal::Allowance => {
                            OnnxSchemaRefusalKind::MaterializedBytes { op_type, attribute }
                        }
                        IntsRefusal::Allocation(cause) => {
                            OnnxSchemaRefusalKind::AttributeAllocation {
                                op_type,
                                attribute,
                                cause,
                            }
                        }
                    };
                    return Err(refuse(target, index, kind));
                }
            },
        };
        present.push((position, value));
    }

    // NormalizeAttributes: (A + R, R·(q + r), A + Σlist, 0).
    let required = u64::from(entry.has_required_attribute());
    charge(
        target,
        Event::NormalizeAttributes,
        index,
        [
            defined + ChargeAmount::of(required),
            (q + ChargeAmount::of(entry.longest_required_name())) * required,
            defined + count(copied),
            ChargeAmount::ZERO,
        ],
    )?;
    let record = match normalize(entry, present) {
        Ok(record) => record,
        Err(missing) => {
            let attribute = entry
                .attributes
                .get(missing)
                .map_or("", |schema| schema.name);
            return Err(refuse(
                target,
                index,
                OnnxSchemaRefusalKind::MissingRequiredAttribute {
                    op_type: op_type.to_owned(),
                    attribute: attribute.to_owned(),
                },
            ));
        }
    };

    // AdmitSubset: (1, q + m, c + Σlist, 0), or (0, 0, 1, 0) for an entry with no admission rule.
    let bundle = match entry.admission_name_width {
        Some(m) => [
            ChargeAmount::of(1),
            q + ChargeAmount::of(m),
            ChargeAmount::of(entry.admission_cost) + count(copied),
            ChargeAmount::ZERO,
        ],
        None => [
            ChargeAmount::ZERO,
            ChargeAmount::ZERO,
            ChargeAmount::of(1),
            ChargeAmount::ZERO,
        ],
    };
    charge(target, Event::AdmitSubset, index, bundle)?;
    if let Err(refusal) = admit(entry, &record, node.inputs(), node.outputs()) {
        let kind = match refusal {
            OnnxAdmitRefusal::Value { attribute } => OnnxSchemaRefusalKind::AttributeValue {
                op_type: op_type.to_owned(),
                attribute: attribute.to_owned(),
            },
            OnnxAdmitRefusal::NotAdmitted { attribute } => {
                OnnxSchemaRefusalKind::AttributeNotAdmitted {
                    op_type: op_type.to_owned(),
                    attribute: attribute.to_owned(),
                }
            }
            OnnxAdmitRefusal::InputNotAdmitted { input } => {
                OnnxSchemaRefusalKind::InputNotAdmitted {
                    op_type: op_type.to_owned(),
                    input: input.to_owned(),
                }
            }
            OnnxAdmitRefusal::OutputNotAdmitted { output } => {
                OnnxSchemaRefusalKind::OutputNotAdmitted {
                    op_type: op_type.to_owned(),
                    output: output.to_owned(),
                }
            }
        };
        return Err(refuse(target, index, kind));
    }
    target
        .partial()
        .schema
        .nodes
        .push(OnnxNodeSchema { entry, record });
    Ok(())
}

/// A stop of the nested B1 association builder: its typed refusal (a `Copy` value owning no text)
/// becomes this builder's refusal, so the construction's first-cause rule (R6) finds it in the
/// outer slot; the nested slot keeps the same value with the rest of the nested partial.
fn forward_association_stop(
    target: &mut Target<'_, '_>,
    marker: ModelLoadInterrupted,
) -> ModelLoadInterrupted {
    if let Some(refusal) = target.partial().association_refusal {
        target.deposit_refusal(OnnxSchemaBuildRefusal::Association(refusal));
    }
    marker
}

impl<'source> ModelGraphBuilder for OnnxSchemaBuilder<'source> {
    type Source = OnnxSourceConstruction<'source>;
    type Partial = OnnxSchemaBuildPartial<'source>;
    type Graph = OnnxSchemaGraph<'source>;
    type Refusal = OnnxSchemaBuildRefusal;

    fn build(
        &mut self,
        input: ModelGraphBuildInput<'_, Self::Source>,
        target: &mut Target<'_, 'source>,
    ) -> Result<(), ModelLoadInterrupted> {
        let document = input.source().document();
        // Phase SourceAssociations: the B1 builder, unchanged, on the nested destinations.
        let associated = {
            let mut nested = target.nested(|partial| {
                (
                    &mut partial.associations,
                    &mut partial.association_result,
                    &mut partial.association_refusal,
                )
            });
            self.associations.build(input, &mut nested)
        };
        if let Err(marker) = associated {
            return Err(forward_association_stop(target, marker));
        }

        // Phase Schema, node by node in document order; the first refusal is the load's.
        let ir = document.ir_version();
        let opsets = document.opsets();
        // The lowest profile whose table holds every operator the document names: a document that names none of the
        // entries version 2 adds resolves, and is charged, against version 1's table exactly as before.
        let profile = lowest_profile(document.graph().nodes());
        for (index, node) in document.graph().nodes().iter().enumerate() {
            let index = u64::try_from(index).unwrap_or(u64::MAX);
            schema_node(
                target,
                &mut self.materialized,
                profile,
                ir,
                opsets,
                index,
                node,
            )?;
        }

        let partial = target.partial();
        let Some(associations) = partial.association_result.take() else {
            // The association builder returned without its result: a broken contract, reported as
            // the build stage's own protocol stop by the construction.
            return Ok(());
        };
        let schema = OnnxSchemaResolution {
            nodes: std::mem::take(&mut partial.schema.nodes),
        };
        target.deposit_result(OnnxSchemaGraph {
            associations,
            schema,
            profile,
        });
        Ok(())
    }
}

/// The first refusal of a load stays its cause: a second deposit through the same target changes
/// nothing (B1 rule, which phase `Schema` relies on through `refuse`).
#[cfg(test)]
mod first_cause_tests {
    use super::{
        OnnxSchemaBuildPartial, OnnxSchemaBuildRefusal, OnnxSchemaGraph, OnnxSchemaRefusal,
        OnnxSchemaRefusalKind, forward_association_stop, refuse,
    };
    use crate::error::ModelLoadInterrupted;
    use crate::weights::OnnxAssociationRefusal;
    use crate::weights::load::{ModelGraphBuildTarget, ModelLoadBudget};
    use tenta_graph::ConstructionChargeEvent;
    use tenta_graph::{ConstructionBudget, ConstructionPhase};

    #[test]
    fn a_second_refusal_does_not_replace_the_first() {
        let mut partial = OnnxSchemaBuildPartial::new();
        let mut result: Option<OnnxSchemaGraph<'_>> = None;
        let mut refusal = None;
        let mut charges = ModelLoadBudget::new(ConstructionBudget::DEFAULT_LIMITS);
        let mut target =
            ModelGraphBuildTarget::lent(&mut partial, &mut result, &mut refusal, &mut charges);
        let first = OnnxSchemaRefusalKind::UnregisteredOperator {
            op_type: "Foo".to_owned(),
        };
        let marker = refuse(&mut target, 0, first.clone());
        assert_eq!(
            marker,
            ModelLoadInterrupted::Builder {
                phase: ConstructionPhase::Schema
            }
        );
        let _ = refuse(
            &mut target,
            1,
            OnnxSchemaRefusalKind::MissingImport { ir: 2 },
        );
        assert_eq!(
            refusal,
            Some(OnnxSchemaBuildRefusal::Schema(OnnxSchemaRefusal {
                node: 0,
                kind: first
            }))
        );
    }

    /// A B1 association refusal (unreachable through `read_model`, whose SSA checks refuse first)
    /// reaches the outer slot with the B1 marker unchanged, and stays in the nested slot.
    #[test]
    fn a_nested_association_refusal_becomes_the_builders_refusal() {
        let mut partial = OnnxSchemaBuildPartial::new();
        let b1 = OnnxAssociationRefusal::UnresolvedName {
            event: ConstructionChargeEvent::BindNode,
            item: 0,
            slot: 1,
        };
        partial.association_refusal = Some(b1);
        let mut result: Option<OnnxSchemaGraph<'_>> = None;
        let mut refusal = None;
        let mut charges = ModelLoadBudget::new(ConstructionBudget::DEFAULT_LIMITS);
        let mut target =
            ModelGraphBuildTarget::lent(&mut partial, &mut result, &mut refusal, &mut charges);
        let marker = ModelLoadInterrupted::Builder {
            phase: ConstructionPhase::SourceAssociations,
        };
        assert_eq!(forward_association_stop(&mut target, marker), marker);
        assert_eq!(refusal, Some(OnnxSchemaBuildRefusal::Association(b1)));
        assert_eq!(partial.association_refusal, Some(b1));

        // A nested stop with no refusal (a budget stop) deposits nothing.
        let mut partial = OnnxSchemaBuildPartial::new();
        let mut refusal = None;
        let mut target =
            ModelGraphBuildTarget::lent(&mut partial, &mut result, &mut refusal, &mut charges);
        let budget = ModelLoadInterrupted::Budget {
            phase: ConstructionPhase::SourceAssociations,
        };
        assert_eq!(forward_association_stop(&mut target, budget), budget);
        assert!(refusal.is_none());
    }
}
