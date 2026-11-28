// =============================================================================
// File: lib.rs
// Description: Structural, shape, dtype, and state-effect verification for P01 High and Core graphs,
//              and the one logical construction budget every model-load helper charges.
// Example: ValidatedHighGraph::new(&mut HighGraphConstruction::holding(nodes), &mut budget)
// =============================================================================
#![forbid(unsafe_code)]

//! Two things live here.
//!
//! **The construction budget.** [`ConstructionBudget`] is the only implementation of the B1 charge
//! arithmetic (ADR-0012, original model-load stage ownership; the charge contract and table of
//! `evidence/TF-P02-023/onnx-b1-charge-corpus-readiness-20261003/`). Every helper of one load
//! borrows one lender as `&mut dyn ConstructionCharges` and requests a charge immediately before the
//! work it pays for. A charge checks Objects, TextBytes, Work and ShapeSlots in that order, commits
//! nothing when any of them fails, and stores the first refusal, which never changes afterwards.
//! The count is logical: it grants no allocation, funding or device authority.
//!
//! **Graph validation.** [`ValidatedHighGraph::new`] and [`ValidatedCoreGraph::new`] run the original
//! eight validation passes on the raw nodes a [`HighGraphConstruction`] / [`CoreGraphConstruction`]
//! already owns, and keep every scratch collection in that construction, keyed by node id and node
//! position (never by reference). A refusal, a budget stop or a panic leaves the raw nodes, the
//! scratch, the typed `GraphError` or the raw panic payload in the construction; only a complete
//! success moves the raw nodes into the validated child.

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::{Add, Mul};
use std::panic::{AssertUnwindSafe, catch_unwind};
use tenta_ir::{
    CoreNode, CoreOperation, ElementType, HighNode, HighOperation, NodeId, StateEffect, StateKind,
    TensorSpec,
};

// =================================================================================================
// The charge vocabulary and the one lender
// =================================================================================================

/// One of the four independent counters of a construction budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstructionChargeCategory {
    Objects,
    TextBytes,
    Work,
    ShapeSlots,
}

/// Four numbers: a requested bundle, a usage snapshot or a limits snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConstructionCharge {
    pub objects: u64,
    pub text_bytes: u64,
    pub work: u64,
    pub shape_slots: u64,
}

impl ConstructionCharge {
    /// The bundle as `(objects, text_bytes, work, shape_slots)`, the order every table uses.
    pub const fn new(objects: u64, text_bytes: u64, work: u64, shape_slots: u64) -> Self {
        Self {
            objects,
            text_bytes,
            work,
            shape_slots,
        }
    }

    fn component(self, category: ConstructionChargeCategory) -> u64 {
        match category {
            ConstructionChargeCategory::Objects => self.objects,
            ConstructionChargeCategory::TextBytes => self.text_bytes,
            ConstructionChargeCategory::Work => self.work,
            ConstructionChargeCategory::ShapeSlots => self.shape_slots,
        }
    }
}

/// The fixed order in which a charge examines its categories.
const CATEGORY_ORDER: [ConstructionChargeCategory; 4] = [
    ConstructionChargeCategory::Objects,
    ConstructionChargeCategory::TextBytes,
    ConstructionChargeCategory::Work,
    ConstructionChargeCategory::ShapeSlots,
];

/// A named stage of loading a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstructionPhase {
    Artifact,
    Bind,
    Registry,
    Mapping,
    Build,
    SourceAssociations,
    /// B2 of an ONNX Graph-purpose load: the schema table resolves, checks, normalizes and admits
    /// every top-level node (TF-P02-080 S1). The ONNX path visits no later phase.
    Schema,
    /// B3 of an ONNX Graph-purpose load, first phase: specialisation of the request inputs,
    /// `Identity`/`Constant` elimination, shape-operand folding and static inference over every
    /// remaining node, declared-type checks and output binding (TF-P02-080 S2).
    Inference,
    /// B3, second phase: the canonical `onnx-graph` v1 head, section by section, the weights' tree
    /// leaves, the producer's own parse of the head and its identity (TF-P02-080 S2). Named apart
    /// from [`Self::Artifact`], the artifact-read stage every load starts with.
    GraphArtifact,
    /// The host's steps after B3 in the same construction (TF-P02-080 S3, charge table §2): the
    /// registry's realization check per head operation and the load's demand.
    GraphLoad,
    Architecture,
    HighGraph,
    HighValidation,
    CoreLowering,
    CoreValidation,
}

/// The closed list of charge events; one variant per row of the charge table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstructionChargeEvent {
    // Artifact, Bind, Registry, Mapping
    ArtifactRead,
    BindChecks,
    RegistryStart,
    CopyArtifactFacts,
    DigestArtifactFacts,
    SortArtifactFacts,
    ArtifactLengths,
    RegisterTensor,
    IndexTensorName,
    SidecarTables,
    SidecarEdges,
    ReadyInit,
    ReleaseTensor,
    RegistryFinish,
    DeriveEntry,
    ResolveLookup,
    ResolveEntry,
    ResolveCoverage,
    ResolveFinish,
    // SourceAssociations
    AssociationSizing,
    IndexInitializer,
    BindInput,
    BindInitializer,
    BindNode,
    BindOutput,
    // Schema (TF-P02-080 S1 charge table)
    ResolveNode,
    CheckAttribute,
    NormalizeAttributes,
    AdmitSubset,
    // Inference (TF-P02-080 S2 charge table); `BindOutput` is shared with B1's row and told apart
    // by the phase
    AdmitInterface,
    SpecialiseInput,
    EliminateNode,
    FoldOperand,
    InferNode,
    CheckDeclared,
    // GraphArtifact (TF-P02-080 S2 charge table)
    EncodeSection,
    HashWeight,
    CheckHead,
    IdentifyArtifact,
    // GraphLoad (TF-P02-080 S3 charge table)
    ResolveRealization,
    PlanLoad,
    // Architecture
    ProfileSizing,
    ProfileCall,
    MetadataLookup,
    ReserveLayers,
    LayerBase,
    TensorLookup,
    PushLayer,
    // HighGraph
    MakeShape,
    PushNode,
    // HighValidation and CoreValidation
    CollectId,
    DependencyEntry,
    CheckInputsExist,
    VisitEntry,
    VisitExpand,
    PositionEntry,
    CheckOrder,
    OutputEntry,
    CheckNode,
    // CoreLowering
    LoweringStart,
    LowerNode,
    EmitNode,
    EmitConvolution,
    EmitRecurrence,
}

/// Where one event happens: the phase, the event kind and the item it processes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConstructionChargeSite {
    pub phase: ConstructionPhase,
    pub event: ConstructionChargeEvent,
    /// A node position, a node id, a tensor index, a layer number or a lookup ordinal; the charge
    /// table says which for every event.
    pub item: u64,
}

impl ConstructionChargeSite {
    pub const fn new(phase: ConstructionPhase, event: ConstructionChargeEvent, item: u64) -> Self {
        Self { phase, event, item }
    }
}

/// One charge request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstructionChargeRequest {
    /// The bundle, computed without overflow.
    Units(ConstructionCharge),
    /// Computing the bundle overflowed `u64`; `category` is the first component, in the fixed order
    /// Objects, TextBytes, Work, ShapeSlots, whose computation overflowed.
    CalculationOverflow {
        category: ConstructionChargeCategory,
    },
}

impl ConstructionChargeRequest {
    /// Builds a request from four checked amounts, given in the order Objects, TextBytes, Work,
    /// ShapeSlots. The first overflowed amount in that order names the `CalculationOverflow`.
    pub fn bundle(
        objects: ChargeAmount,
        text_bytes: ChargeAmount,
        work: ChargeAmount,
        shape_slots: ChargeAmount,
    ) -> Self {
        let amounts = [objects, text_bytes, work, shape_slots];
        let mut units = [0_u64; 4];
        for ((category, amount), unit) in CATEGORY_ORDER.into_iter().zip(amounts).zip(&mut units) {
            match amount.units() {
                Some(value) => *unit = value,
                None => return Self::CalculationOverflow { category },
            }
        }
        let [objects, text_bytes, work, shape_slots] = units;
        Self::Units(ConstructionCharge::new(
            objects,
            text_bytes,
            work,
            shape_slots,
        ))
    }
}

/// The first refusal a lender stores. Deliberately not `Copy`: the lender owns the one value and
/// every reader borrows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConstructionChargeRefusal {
    RequestOverflow {
        site: ConstructionChargeSite,
        category: ConstructionChargeCategory,
    },
    CounterOverflow {
        site: ConstructionChargeSite,
        category: ConstructionChargeCategory,
        used: u64,
        requested: u64,
    },
    LimitExceeded {
        site: ConstructionChargeSite,
        category: ConstructionChargeCategory,
        used: u64,
        requested: u64,
        limit: u64,
    },
}

impl ConstructionChargeRefusal {
    /// The site of the refused request.
    pub const fn site(&self) -> ConstructionChargeSite {
        match self {
            Self::RequestOverflow { site, .. }
            | Self::CounterOverflow { site, .. }
            | Self::LimitExceeded { site, .. } => *site,
        }
    }

    /// The category that refused.
    pub const fn category(&self) -> ConstructionChargeCategory {
        match self {
            Self::RequestOverflow { category, .. }
            | Self::CounterOverflow { category, .. }
            | Self::LimitExceeded { category, .. } => *category,
        }
    }
}

/// What a helper returns when it stops: the phase and the kind of stop, owning nothing. The cause
/// stays with its owner: a typed error or a raw panic payload in the helper's construction, a
/// budget refusal in the lender.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstructionInterrupted {
    /// The construction holds an original typed refusal.
    Semantic { phase: ConstructionPhase },
    /// The lender holds a `ConstructionChargeRefusal`.
    Budget { phase: ConstructionPhase },
    /// The construction (or the nested construction of `phase`) holds a raw panic payload.
    Panic { phase: ConstructionPhase },
    /// The construction was not in a state to be entered (already entered, or a child missing).
    Protocol { phase: ConstructionPhase },
}

impl ConstructionInterrupted {
    pub const fn phase(self) -> ConstructionPhase {
        match self {
            Self::Semantic { phase }
            | Self::Budget { phase }
            | Self::Panic { phase }
            | Self::Protocol { phase } => phase,
        }
    }
}

/// The minimal lender a helper borrows. Implemented by [`ConstructionBudget`] and, in
/// model-runtime, by the load's one cumulative budget, which forwards to a `ConstructionBudget`.
pub trait ConstructionCharges {
    /// Returns `Ok(())`, or `Err(ConstructionInterrupted::Budget { phase: site.phase })` only after
    /// the lender holds its first cause. No other variant is returned.
    fn charge(
        &mut self,
        site: ConstructionChargeSite,
        request: ConstructionChargeRequest,
    ) -> Result<(), ConstructionInterrupted>;
    fn usage(&self) -> ConstructionCharge;
    fn limits(&self) -> ConstructionCharge;
    fn cause(&self) -> Option<&ConstructionChargeRefusal>;
}

/// The one implementation of the charge arithmetic. Neither `Clone` nor `Copy`.
#[derive(Debug)]
pub struct ConstructionBudget {
    usage: ConstructionCharge,
    limits: ConstructionCharge,
    cause: Option<ConstructionChargeRefusal>,
}

impl ConstructionBudget {
    /// The ADR defaults: objects 1,000,000; text 64 MiB; work 20,000,000; shape slots 1,000,000.
    pub const DEFAULT_LIMITS: ConstructionCharge = ConstructionCharge {
        objects: 1_000_000,
        text_bytes: 64 << 20,
        work: 20_000_000,
        shape_slots: 1_000_000,
    };

    /// A budget with zero usage, no cause and these limits, which never change afterwards.
    pub const fn new(limits: ConstructionCharge) -> Self {
        Self {
            usage: ConstructionCharge::new(0, 0, 0, 0),
            limits,
            cause: None,
        }
    }
}

impl ConstructionCharges for ConstructionBudget {
    fn charge(
        &mut self,
        site: ConstructionChargeSite,
        request: ConstructionChargeRequest,
    ) -> Result<(), ConstructionInterrupted> {
        let stop = ConstructionInterrupted::Budget { phase: site.phase };
        if self.cause.is_some() {
            return Err(stop);
        }
        let requested = match request {
            ConstructionChargeRequest::CalculationOverflow { category } => {
                self.cause = Some(ConstructionChargeRefusal::RequestOverflow { site, category });
                return Err(stop);
            }
            ConstructionChargeRequest::Units(requested) => requested,
        };
        let mut next = [0_u64; 4];
        for (category, slot) in CATEGORY_ORDER.into_iter().zip(&mut next) {
            let used = self.usage.component(category);
            let wanted = requested.component(category);
            let limit = self.limits.component(category);
            let Some(sum) = used.checked_add(wanted) else {
                self.cause = Some(ConstructionChargeRefusal::CounterOverflow {
                    site,
                    category,
                    used,
                    requested: wanted,
                });
                return Err(stop);
            };
            if sum > limit {
                self.cause = Some(ConstructionChargeRefusal::LimitExceeded {
                    site,
                    category,
                    used,
                    requested: wanted,
                    limit,
                });
                return Err(stop);
            }
            *slot = sum;
        }
        let [objects, text_bytes, work, shape_slots] = next;
        self.usage = ConstructionCharge::new(objects, text_bytes, work, shape_slots);
        Ok(())
    }

    fn usage(&self) -> ConstructionCharge {
        self.usage
    }

    fn limits(&self) -> ConstructionCharge {
        self.limits
    }

    fn cause(&self) -> Option<&ConstructionChargeRefusal> {
        self.cause.as_ref()
    }
}

/// A checked charge amount: a `u64`, or the record that computing it overflowed. Every cost formula
/// of the charge contract is evaluated in this type, so no helper can send a wrapped value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChargeAmount(Option<u64>);

impl ChargeAmount {
    pub const ZERO: Self = Self(Some(0));

    pub const fn of(units: u64) -> Self {
        Self(Some(units))
    }

    /// The length of a collection or string in hand.
    pub fn count(length: usize) -> Self {
        Self(u64::try_from(length).ok())
    }

    /// The value, or `None` if its computation overflowed.
    pub const fn units(self) -> Option<u64> {
        self.0
    }

    /// `L(n)`: the number of significant bits of `n` (`L(0) = 0`).
    pub fn bits(self) -> Self {
        Self(self.0.map(|n| u64::from(u64::BITS - n.leading_zeros())))
    }

    /// `probe(n) = 1 + L(n)`: one lookup, insert or remove in an ordered collection keyed by an
    /// integer or enum, holding at most `n` entries. A declared proportional cost (decision D1).
    pub fn probe(n: Self) -> Self {
        Self::of(1) + n.bits()
    }

    /// `text_probe(n, q) = (1 + L(n))·(1 + q)`: the same with a text key of `q` bytes.
    pub fn text_probe(n: Self, q: Self) -> Self {
        Self::probe(n) * (Self::of(1) + q)
    }

    /// `scan(n, q) = 1 + n·(1 + q)`: a linear search for a `q`-byte key through `n` entries.
    pub fn scan(n: Self, q: Self) -> Self {
        Self::of(1) + n * (Self::of(1) + q)
    }

    /// `equal(a, b) = 1 + min(a, b)`: one explicit text equality.
    pub fn equal(a: Self, b: Self) -> Self {
        match (a.0, b.0) {
            (Some(a), Some(b)) => Self::of(1) + Self::of(a.min(b)),
            _ => Self(None),
        }
    }
}

impl Add for ChargeAmount {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self(self.0.zip(other.0).and_then(|(a, b)| a.checked_add(b)))
    }
}

impl Add<u64> for ChargeAmount {
    type Output = Self;

    fn add(self, other: u64) -> Self {
        self + Self::of(other)
    }
}

impl Mul for ChargeAmount {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        Self(self.0.zip(other.0).and_then(|(a, b)| a.checked_mul(b)))
    }
}

impl Mul<u64> for ChargeAmount {
    type Output = Self;

    fn mul(self, other: u64) -> Self {
        self * Self::of(other)
    }
}

/// Records the site into the helper's progress slot first, then requests the charge (charge
/// contract section 5, steps 1 and 3).
pub fn charge_at(
    progress: &mut Option<ConstructionChargeSite>,
    charges: &mut dyn ConstructionCharges,
    site: ConstructionChargeSite,
    request: ConstructionChargeRequest,
) -> Result<(), ConstructionInterrupted> {
    *progress = Some(site);
    charges.charge(site, request)
}

/// A caught panic payload, retained whole by the construction that caught it and lent out opaquely.
///
/// The payload stays in its construction (ADR-0012, original model-load stage ownership); this view
/// only borrows it. It does not hand the payload out as `&(dyn Any + Send)`, because a public
/// erased position is one a `MeasuredPathToken` could inhabit and be recovered from by `downcast`
/// (TF-P02-042, TF-P02-076). The same contract as `tenta_model_formats::RetainedPanicView`, defined
/// here because the graph layer does not depend on the file-format crate. It offers no downcast at
/// all: [`Self::address`] identifies the retained allocation without recovering its value.
#[derive(Clone, Copy)]
pub struct RetainedPanicView<'a> {
    payload: &'a (dyn Any + Send),
}

impl<'a> RetainedPanicView<'a> {
    /// Lends a payload the caller itself retains.
    #[must_use]
    pub const fn new(payload: &'a (dyn Any + Send)) -> Self {
        Self { payload }
    }

    /// The data address of the retained payload allocation. A test that raised the panic with a
    /// box whose address it recorded proves the construction kept that very allocation; the value
    /// itself cannot be read back through this view.
    #[must_use]
    pub fn address(&self) -> usize {
        std::ptr::from_ref(self.payload).cast::<()>() as usize
    }
}

impl fmt::Debug for RetainedPanicView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RetainedPanicView")
    }
}

// =================================================================================================
// Validated graphs and their retained constructions
// =================================================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidatedHighGraph {
    nodes: Vec<HighNode>,
}

impl ValidatedHighGraph {
    /// Validates the raw nodes `original` owns, charging `charges`. On success the raw nodes move
    /// into the completed child; on any stop they stay in `original` with the scratch and the cause.
    #[expect(
        clippy::new_ret_no_self,
        reason = "ADR-0012 (2026-10-03) fixes this signature: the validated graph is installed in the retained construction."
    )]
    pub fn new(
        original: &mut HighGraphConstruction,
        charges: &mut dyn ConstructionCharges,
    ) -> Result<(), ConstructionInterrupted> {
        if original.completed.is_some() {
            return Err(ConstructionInterrupted::Protocol {
                phase: ConstructionPhase::HighValidation,
            });
        }
        original.body.run(charges)?;
        let nodes = std::mem::take(&mut original.body.nodes);
        original.completed = Some(Self { nodes });
        Ok(())
    }

    pub fn nodes(&self) -> &[HighNode] {
        &self.nodes
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidatedCoreGraph {
    nodes: Vec<CoreNode>,
}

impl ValidatedCoreGraph {
    /// The Core counterpart of [`ValidatedHighGraph::new`], phase `CoreValidation`.
    #[expect(
        clippy::new_ret_no_self,
        reason = "ADR-0012 (2026-10-03) fixes this signature: the validated graph is installed in the retained construction."
    )]
    pub fn new(
        original: &mut CoreGraphConstruction,
        charges: &mut dyn ConstructionCharges,
    ) -> Result<(), ConstructionInterrupted> {
        if original.completed.is_some() {
            return Err(ConstructionInterrupted::Protocol {
                phase: ConstructionPhase::CoreValidation,
            });
        }
        original.body.run(charges)?;
        let nodes = std::mem::take(&mut original.body.nodes);
        original.completed = Some(Self { nodes });
        Ok(())
    }

    pub fn nodes(&self) -> &[CoreNode] {
        &self.nodes
    }
}

/// The retained scratch of the eight validation passes. Every collection is keyed by node id or
/// node position; operation-scoped views resolve through the construction's own raw nodes.
#[derive(Debug, Default)]
pub struct GraphValidationScratch {
    ids: BTreeSet<NodeId>,
    dependencies: BTreeMap<NodeId, usize>,
    visiting: BTreeSet<NodeId>,
    visited: BTreeSet<NodeId>,
    positions: BTreeMap<NodeId, usize>,
    outputs: BTreeMap<NodeId, usize>,
    current_inputs: Vec<usize>,
    current_effects: Vec<StateKind>,
}

impl GraphValidationScratch {
    /// Pass A: the id set.
    pub fn ids(&self) -> &BTreeSet<NodeId> {
        &self.ids
    }

    /// Pass B: node id → the position of the node whose inputs are its dependencies.
    pub fn dependencies(&self) -> &BTreeMap<NodeId, usize> {
        &self.dependencies
    }

    /// Pass D: the ids on the current DFS path.
    pub fn visiting(&self) -> &BTreeSet<NodeId> {
        &self.visiting
    }

    /// Pass D: the ids whose DFS has finished.
    pub fn visited(&self) -> &BTreeSet<NodeId> {
        &self.visited
    }

    /// Pass E: node id → node position.
    pub fn positions(&self) -> &BTreeMap<NodeId, usize> {
        &self.positions
    }

    /// Pass G: node id → the position of the node whose output it is.
    pub fn outputs(&self) -> &BTreeMap<NodeId, usize> {
        &self.outputs
    }

    /// Pass H: the positions of the current node's input producers.
    pub fn current_inputs(&self) -> &[usize] {
        &self.current_inputs
    }

    /// Pass H: the state-effect kinds of the current node, as `require_effects` compares them.
    pub fn current_effects(&self) -> &[StateKind] {
        &self.current_effects
    }
}

/// The retained destination of [`ValidatedHighGraph::new`]. Neither `Clone` nor `Copy`.
#[derive(Debug)]
pub struct HighGraphConstruction {
    body: GraphBody<HighNode>,
    completed: Option<ValidatedHighGraph>,
}

impl HighGraphConstruction {
    /// Owns the raw nodes before validation starts.
    pub fn holding(nodes: Vec<HighNode>) -> Self {
        Self {
            body: GraphBody::holding(nodes, ConstructionPhase::HighValidation),
            completed: None,
        }
    }

    /// The raw nodes, or after success the nodes of the completed child.
    pub fn nodes(&self) -> &[HighNode] {
        match &self.completed {
            Some(graph) => graph.nodes(),
            None => &self.body.nodes,
        }
    }

    pub fn scratch(&self) -> &GraphValidationScratch {
        &self.body.scratch
    }

    /// The site of the last event this construction requested.
    pub fn progress(&self) -> Option<ConstructionChargeSite> {
        self.body.progress
    }

    pub fn interruption(&self) -> Option<ConstructionInterrupted> {
        self.body.stop
    }

    pub fn refusal(&self) -> Option<&GraphError> {
        self.body.refusal.as_ref()
    }

    pub fn panic_payload(&self) -> Option<RetainedPanicView<'_>> {
        self.body.panic.as_deref().map(RetainedPanicView::new)
    }

    pub fn validated(&self) -> Option<&ValidatedHighGraph> {
        self.completed.as_ref()
    }

    /// Moves the completed child out, or returns the whole construction when there is none.
    #[expect(
        clippy::result_large_err,
        reason = "The whole original construction returns intact when there is no completed child."
    )]
    pub fn into_validated(self) -> Result<ValidatedHighGraph, Self> {
        match self.completed {
            Some(graph) => Ok(graph),
            None => Err(self),
        }
    }
}

/// The retained destination of [`ValidatedCoreGraph::new`]. Neither `Clone` nor `Copy`.
#[derive(Debug)]
pub struct CoreGraphConstruction {
    body: GraphBody<CoreNode>,
    completed: Option<ValidatedCoreGraph>,
}

impl CoreGraphConstruction {
    /// Owns the raw nodes before validation starts.
    pub fn holding(nodes: Vec<CoreNode>) -> Self {
        Self {
            body: GraphBody::holding(nodes, ConstructionPhase::CoreValidation),
            completed: None,
        }
    }

    /// The raw nodes, or after success the nodes of the completed child.
    pub fn nodes(&self) -> &[CoreNode] {
        match &self.completed {
            Some(graph) => graph.nodes(),
            None => &self.body.nodes,
        }
    }

    pub fn scratch(&self) -> &GraphValidationScratch {
        &self.body.scratch
    }

    /// The site of the last event this construction requested.
    pub fn progress(&self) -> Option<ConstructionChargeSite> {
        self.body.progress
    }

    pub fn interruption(&self) -> Option<ConstructionInterrupted> {
        self.body.stop
    }

    pub fn refusal(&self) -> Option<&GraphError> {
        self.body.refusal.as_ref()
    }

    pub fn panic_payload(&self) -> Option<RetainedPanicView<'_>> {
        self.body.panic.as_deref().map(RetainedPanicView::new)
    }

    pub fn validated(&self) -> Option<&ValidatedCoreGraph> {
        self.completed.as_ref()
    }

    /// Moves the completed child out, or returns the whole construction when there is none.
    #[expect(
        clippy::result_large_err,
        reason = "The whole original construction returns intact when there is no completed child."
    )]
    pub fn into_validated(self) -> Result<ValidatedCoreGraph, Self> {
        match self.completed {
            Some(graph) => Ok(graph),
            None => Err(self),
        }
    }
}

/// What the validation passes need from a node. Private: the two public constructions are the
/// only instantiations.
trait GraphNode: Sized {
    fn id(&self) -> NodeId;
    fn inputs(&self) -> &[NodeId];
    fn output(&self) -> &TensorSpec;
    fn effects(&self) -> &[StateEffect];
    fn required_inputs(&self) -> usize;
    /// `c` of the charge table: the shape/dtype check calls of this node's operation.
    fn check_calls(&self) -> u64;
    fn check(
        &self,
        inputs: &[usize],
        nodes: &[Self],
        effects: &mut Vec<StateKind>,
    ) -> Result<(), GraphError>;
}

impl GraphNode for HighNode {
    fn id(&self) -> NodeId {
        self.id
    }

    fn inputs(&self) -> &[NodeId] {
        &self.inputs
    }

    fn output(&self) -> &TensorSpec {
        &self.output
    }

    fn effects(&self) -> &[StateEffect] {
        &self.state_effects
    }

    fn required_inputs(&self) -> usize {
        self.operation.required_inputs()
    }

    fn check_calls(&self) -> u64 {
        match self.operation {
            HighOperation::TokenInput => 1,
            HighOperation::TokenEmbedding { .. }
            | HighOperation::Projection { .. }
            | HighOperation::LogitsProjection { .. } => 3,
            HighOperation::CausalAttention { .. } => 7,
            HighOperation::ResidualAdd
            | HighOperation::GatedDeltaNet { .. }
            | HighOperation::RmsNorm
            | HighOperation::Rotary { .. }
            | HighOperation::GatedSiluMlp { .. } => 2,
        }
    }

    fn check(
        &self,
        inputs: &[usize],
        nodes: &[Self],
        effects: &mut Vec<StateKind>,
    ) -> Result<(), GraphError> {
        validate_high_node(self, inputs, nodes, effects)
    }
}

impl GraphNode for CoreNode {
    fn id(&self) -> NodeId {
        self.id
    }

    fn inputs(&self) -> &[NodeId] {
        &self.inputs
    }

    fn output(&self) -> &TensorSpec {
        &self.output
    }

    fn effects(&self) -> &[StateEffect] {
        &self.state_effects
    }

    fn required_inputs(&self) -> usize {
        self.operation.required_inputs()
    }

    fn check_calls(&self) -> u64 {
        match self.operation {
            CoreOperation::TokenInput => 1,
            CoreOperation::EmbeddingGather { .. }
            | CoreOperation::QuantizedProjection { .. }
            | CoreOperation::LogitsProjection { .. } => 3,
            CoreOperation::KvCausalAttention { .. } => 7,
            CoreOperation::Add
            | CoreOperation::DeltaConvolution
            | CoreOperation::DeltaRecurrentUpdate { .. }
            | CoreOperation::RmsNorm
            | CoreOperation::Rotary { .. }
            | CoreOperation::GatedSilu { .. } => 2,
        }
    }

    fn check(
        &self,
        inputs: &[usize],
        nodes: &[Self],
        effects: &mut Vec<StateKind>,
    ) -> Result<(), GraphError> {
        validate_core_node(self, inputs, nodes, effects)
    }
}

/// Why a validation pass stopped.
enum Halt {
    Charge(ConstructionInterrupted),
    Refused(GraphError),
}

impl From<ConstructionInterrupted> for Halt {
    fn from(stop: ConstructionInterrupted) -> Self {
        Self::Charge(stop)
    }
}

impl From<GraphError> for Halt {
    fn from(error: GraphError) -> Self {
        Self::Refused(error)
    }
}

#[derive(Debug)]
struct GraphBody<N> {
    nodes: Vec<N>,
    phase: ConstructionPhase,
    scratch: GraphValidationScratch,
    progress: Option<ConstructionChargeSite>,
    entered: bool,
    stop: Option<ConstructionInterrupted>,
    refusal: Option<GraphError>,
    panic: Option<Box<dyn Any + Send>>,
}

impl<N: GraphNode> GraphBody<N> {
    fn holding(nodes: Vec<N>, phase: ConstructionPhase) -> Self {
        Self {
            nodes,
            phase,
            scratch: GraphValidationScratch::default(),
            progress: None,
            entered: false,
            stop: None,
            refusal: None,
            panic: None,
        }
    }

    /// Runs the passes once, inside the effects guard. Every destination exists before the guard.
    fn run(
        &mut self,
        charges: &mut dyn ConstructionCharges,
    ) -> Result<(), ConstructionInterrupted> {
        let phase = self.phase;
        if self.entered {
            return Err(ConstructionInterrupted::Protocol { phase });
        }
        self.entered = true;
        let nodes = &self.nodes;
        let scratch = &mut self.scratch;
        let progress = &mut self.progress;
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            validate(nodes, scratch, progress, charges, phase)
        }));
        let stop = match outcome {
            Ok(Ok(())) => return Ok(()),
            Ok(Err(Halt::Charge(stop))) => stop,
            Ok(Err(Halt::Refused(error))) => {
                self.refusal = Some(error);
                ConstructionInterrupted::Semantic { phase }
            }
            Err(payload) => {
                self.panic = Some(payload);
                ConstructionInterrupted::Panic { phase }
            }
        };
        self.stop = Some(stop);
        Err(stop)
    }
}

/// The original eight passes, in their original order, each event charged before its operations.
fn validate<N: GraphNode>(
    nodes: &[N],
    scratch: &mut GraphValidationScratch,
    progress: &mut Option<ConstructionChargeSite>,
    charges: &mut dyn ConstructionCharges,
    phase: ConstructionPhase,
) -> Result<(), Halt> {
    use ConstructionChargeEvent as Event;
    let n = ChargeAmount::count(nodes.len());
    let p = ChargeAmount::probe(n);
    let units = |objects: u64, work: ChargeAmount| {
        ConstructionChargeRequest::bundle(
            ChargeAmount::of(objects),
            ChargeAmount::ZERO,
            work,
            ChargeAmount::ZERO,
        )
    };
    let mut event = |progress: &mut Option<ConstructionChargeSite>,
                     kind: ConstructionChargeEvent,
                     item: u64,
                     request: ConstructionChargeRequest|
     -> Result<(), Halt> {
        charge_at(
            progress,
            charges,
            ConstructionChargeSite::new(phase, kind, item),
            request,
        )
        .map_err(Halt::Charge)
    };

    // A: collect_nodes.
    for (position, node) in nodes.iter().enumerate() {
        event(progress, Event::CollectId, item(position), units(1, p))?;
        if !scratch.ids.insert(node.id()) {
            return Err(GraphError::DuplicateNode(node.id()).into());
        }
    }
    if scratch.ids.is_empty() {
        return Err(GraphError::EmptyGraph.into());
    }
    // B: the dependency map.
    for (position, node) in nodes.iter().enumerate() {
        event(
            progress,
            Event::DependencyEntry,
            item(position),
            units(1, p),
        )?;
        scratch.dependencies.insert(node.id(), position);
    }
    // C: every input exists, walked in ascending id order.
    for (id, position) in &scratch.dependencies {
        let inputs = nodes.get(*position).map(GraphNode::inputs).unwrap_or(&[]);
        let k = ChargeAmount::count(inputs.len());
        event(
            progress,
            Event::CheckInputsExist,
            u64::from(id.0),
            units(0, k * p + 1),
        )?;
        for input in inputs {
            if !scratch.ids.contains(input) {
                return Err(GraphError::MissingInput {
                    node: *id,
                    input: *input,
                }
                .into());
            }
        }
    }
    // D: the recursive DFS, top-level calls in ascending id order.
    for id in &scratch.ids {
        visit(
            *id,
            nodes,
            &scratch.dependencies,
            &mut scratch.visiting,
            &mut scratch.visited,
            &mut |kind, item, request| event(progress, kind, item, request),
            p,
        )?;
    }
    // E: the position map.
    for (position, node) in nodes.iter().enumerate() {
        event(progress, Event::PositionEntry, item(position), units(1, p))?;
        scratch.positions.insert(node.id(), position);
    }
    // F: every input precedes its consumer.
    for (position, node) in nodes.iter().enumerate() {
        let k = ChargeAmount::count(node.inputs().len());
        event(
            progress,
            Event::CheckOrder,
            item(position),
            units(0, (k + 1) * p + 1),
        )?;
        let node_position = scratch.positions[&node.id()];
        for input in node.inputs() {
            if scratch.positions[input] >= node_position {
                return Err(GraphError::NonTopologicalInput {
                    node: node.id(),
                    input: *input,
                }
                .into());
            }
        }
    }
    // G: the output map.
    for (position, node) in nodes.iter().enumerate() {
        event(progress, Event::OutputEntry, item(position), units(1, p))?;
        scratch.outputs.insert(node.id(), position);
    }
    // H: per node, the tensor, the input count, input_specs and the operation's own checks.
    for (position, node) in nodes.iter().enumerate() {
        let k = ChargeAmount::count(node.inputs().len());
        let e = ChargeAmount::count(node.effects().len());
        let c = ChargeAmount::of(node.check_calls());
        event(
            progress,
            Event::CheckNode,
            item(position),
            ConstructionChargeRequest::bundle(
                k + e,
                ChargeAmount::ZERO,
                ChargeAmount::of(7) + k * (p + 1) + c * 5 + e * 2,
                ChargeAmount::ZERO,
            ),
        )?;
        node.output()
            .validate()
            .map_err(GraphError::InvalidTensor)?;
        if node.inputs().len() != node.required_inputs() {
            return Err(GraphError::WrongInputCount(node.id()).into());
        }
        input_specs(&scratch.outputs, node.inputs(), &mut scratch.current_inputs)?;
        node.check(&scratch.current_inputs, nodes, &mut scratch.current_effects)?;
    }
    Ok(())
}

fn item(position: usize) -> u64 {
    u64::try_from(position).unwrap_or(u64::MAX)
}

fn visit<N: GraphNode>(
    id: NodeId,
    nodes: &[N],
    dependencies: &BTreeMap<NodeId, usize>,
    visiting: &mut BTreeSet<NodeId>,
    visited: &mut BTreeSet<NodeId>,
    event: &mut dyn FnMut(
        ConstructionChargeEvent,
        u64,
        ConstructionChargeRequest,
    ) -> Result<(), Halt>,
    p: ChargeAmount,
) -> Result<(), Halt> {
    let item = u64::from(id.0);
    event(
        ConstructionChargeEvent::VisitEntry,
        item,
        ConstructionChargeRequest::bundle(
            ChargeAmount::ZERO,
            ChargeAmount::ZERO,
            p,
            ChargeAmount::ZERO,
        ),
    )?;
    if visited.contains(&id) {
        return Ok(());
    }
    event(
        ConstructionChargeEvent::VisitExpand,
        item,
        ConstructionChargeRequest::bundle(
            ChargeAmount::of(2),
            ChargeAmount::ZERO,
            p * 4,
            ChargeAmount::ZERO,
        ),
    )?;
    if !visiting.insert(id) {
        return Err(GraphError::Cycle(id).into());
    }
    let inputs = dependencies
        .get(&id)
        .and_then(|position| nodes.get(*position))
        .map(GraphNode::inputs)
        .unwrap_or_default();
    for input in inputs {
        visit(*input, nodes, dependencies, visiting, visited, event, p)?;
    }
    visiting.remove(&id);
    visited.insert(id);
    Ok(())
}

fn input_specs(
    outputs: &BTreeMap<NodeId, usize>,
    inputs: &[NodeId],
    current: &mut Vec<usize>,
) -> Result<(), GraphError> {
    current.clear();
    for id in inputs {
        let position = outputs.get(id).copied().ok_or(GraphError::MissingInput {
            node: NodeId(u32::MAX),
            input: *id,
        })?;
        current.push(position);
    }
    Ok(())
}

fn validate_high_node(
    node: &HighNode,
    inputs: &[usize],
    nodes: &[HighNode],
    effects: &mut Vec<StateKind>,
) -> Result<(), GraphError> {
    let input = |index: usize| &nodes[inputs[index]].output;
    match node.operation {
        HighOperation::TokenInput => require(&node.output, ElementType::U32, 2, node.id)?,
        HighOperation::TokenEmbedding { .. } => {
            require(input(0), ElementType::U32, 2, node.id)?;
            require(&node.output, ElementType::F32, 3, node.id)?;
            require_prefix(input(0), &node.output, 2, node.id)?;
        }
        HighOperation::LogitsProjection { .. } => {
            require(input(0), ElementType::F32, 3, node.id)?;
            require(&node.output, ElementType::F32, 3, node.id)?;
            require_prefix(input(0), &node.output, 2, node.id)?;
        }
        HighOperation::ResidualAdd => {
            require_same(input(0), input(1), node.id)?;
            require_same(input(0), &node.output, node.id)?;
        }
        HighOperation::CausalAttention { .. } => {
            for index in 0..inputs.len() {
                require(input(index), ElementType::F32, 3, node.id)?;
                require_prefix(input(0), input(index), 2, node.id)?;
            }
            require_same(input(0), &node.output, node.id)?;
            require_effects(node.id, &node.state_effects, &[StateKind::KvCache], effects)?;
            return Ok(());
        }
        HighOperation::GatedDeltaNet { .. } => {
            require_passthrough(input(0), &node.output, node.id)?;
            require_effects(
                node.id,
                &node.state_effects,
                &[StateKind::Convolution, StateKind::Recurrent],
                effects,
            )?;
            return Ok(());
        }
        HighOperation::Projection { .. } => {
            require(input(0), ElementType::F32, 3, node.id)?;
            require(&node.output, ElementType::F32, 3, node.id)?;
            require_prefix(input(0), &node.output, 2, node.id)?;
        }
        HighOperation::RmsNorm
        | HighOperation::Rotary { .. }
        | HighOperation::GatedSiluMlp { .. } => {
            require_passthrough(input(0), &node.output, node.id)?;
        }
    }
    require_effects(node.id, &node.state_effects, &[], effects)
}

fn validate_core_node(
    node: &CoreNode,
    inputs: &[usize],
    nodes: &[CoreNode],
    effects: &mut Vec<StateKind>,
) -> Result<(), GraphError> {
    let input = |index: usize| &nodes[inputs[index]].output;
    match node.operation {
        CoreOperation::TokenInput => require(&node.output, ElementType::U32, 2, node.id)?,
        CoreOperation::EmbeddingGather { .. } => {
            require(input(0), ElementType::U32, 2, node.id)?;
            require(&node.output, ElementType::F32, 3, node.id)?;
            require_prefix(input(0), &node.output, 2, node.id)?;
        }
        CoreOperation::LogitsProjection { .. } => {
            require(input(0), ElementType::F32, 3, node.id)?;
            require(&node.output, ElementType::F32, 3, node.id)?;
            require_prefix(input(0), &node.output, 2, node.id)?;
        }
        CoreOperation::Add => {
            require_same(input(0), input(1), node.id)?;
            require_same(input(0), &node.output, node.id)?;
        }
        CoreOperation::KvCausalAttention { .. } => {
            for index in 0..inputs.len() {
                require(input(index), ElementType::F32, 3, node.id)?;
                require_prefix(input(0), input(index), 2, node.id)?;
            }
            require_same(input(0), &node.output, node.id)?;
            require_effects(node.id, &node.state_effects, &[StateKind::KvCache], effects)?;
            return Ok(());
        }
        CoreOperation::DeltaConvolution => {
            require_passthrough(input(0), &node.output, node.id)?;
            require_effects(
                node.id,
                &node.state_effects,
                &[StateKind::Convolution],
                effects,
            )?;
            return Ok(());
        }
        CoreOperation::DeltaRecurrentUpdate { .. } => {
            require_passthrough(input(0), &node.output, node.id)?;
            require_effects(
                node.id,
                &node.state_effects,
                &[StateKind::Recurrent],
                effects,
            )?;
            return Ok(());
        }
        CoreOperation::QuantizedProjection { .. } => {
            require(input(0), ElementType::F32, 3, node.id)?;
            require(&node.output, ElementType::F32, 3, node.id)?;
            require_prefix(input(0), &node.output, 2, node.id)?;
        }
        CoreOperation::RmsNorm | CoreOperation::Rotary { .. } | CoreOperation::GatedSilu { .. } => {
            require_passthrough(input(0), &node.output, node.id)?;
        }
    }
    require_effects(node.id, &node.state_effects, &[], effects)
}

fn require(
    tensor: &TensorSpec,
    element_type: ElementType,
    rank: usize,
    node: NodeId,
) -> Result<(), GraphError> {
    if tensor.element_type != element_type || tensor.dimensions.len() != rank {
        return Err(GraphError::IllegalTensor(node));
    }
    Ok(())
}

fn require_prefix(
    input: &TensorSpec,
    output: &TensorSpec,
    dimensions: usize,
    node: NodeId,
) -> Result<(), GraphError> {
    if input.dimensions[..dimensions] != output.dimensions[..dimensions] {
        return Err(GraphError::ShapeMismatch(node));
    }
    Ok(())
}

fn require_same(left: &TensorSpec, right: &TensorSpec, node: NodeId) -> Result<(), GraphError> {
    if left != right {
        return Err(GraphError::ShapeMismatch(node));
    }
    Ok(())
}

fn require_passthrough(
    input: &TensorSpec,
    output: &TensorSpec,
    node: NodeId,
) -> Result<(), GraphError> {
    require(input, ElementType::F32, 3, node)?;
    require_same(input, output, node)
}

/// Builds the actual effect kinds into the retained scratch vector, then compares.
fn require_effects(
    node: NodeId,
    actual: &[StateEffect],
    expected: &[StateKind],
    effects: &mut Vec<StateKind>,
) -> Result<(), GraphError> {
    effects.clear();
    effects.extend(actual.iter().map(|effect| effect.kind));
    if effects.as_slice() != expected {
        return Err(GraphError::IllegalStateEffects(node));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphError {
    EmptyGraph,
    DuplicateNode(NodeId),
    MissingInput { node: NodeId, input: NodeId },
    Cycle(NodeId),
    NonTopologicalInput { node: NodeId, input: NodeId },
    WrongInputCount(NodeId),
    InvalidTensor(tenta_ir::IrError),
    IllegalTensor(NodeId),
    ShapeMismatch(NodeId),
    IllegalStateEffects(NodeId),
}

impl fmt::Display for GraphError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for GraphError {}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_ir::{StateKind, state_effect};

    fn tokens(id: u32) -> HighNode {
        HighNode {
            id: NodeId(id),
            operation: HighOperation::TokenInput,
            inputs: Vec::new(),
            output: TensorSpec::new(ElementType::U32, vec![1, 4]).expect("token shape"),
            state_effects: Vec::new(),
        }
    }

    fn embedding(id: u32, input: u32) -> HighNode {
        HighNode {
            id: NodeId(id),
            operation: HighOperation::TokenEmbedding {
                weights: tenta_ir::WeightEncoding::Q4K,
            },
            inputs: vec![NodeId(input)],
            output: TensorSpec::new(ElementType::F32, vec![1, 4, 16]).expect("embedding shape"),
            state_effects: Vec::new(),
        }
    }

    /// The original call shape: validate with a fresh default budget and return the original
    /// `GraphError` when the construction holds one.
    fn validate_high(nodes: Vec<HighNode>) -> Result<ValidatedHighGraph, GraphError> {
        let mut budget = ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS);
        let mut original = HighGraphConstruction::holding(nodes);
        match ValidatedHighGraph::new(&mut original, &mut budget) {
            Ok(()) => Ok(original.into_validated().expect("completed child")),
            Err(ConstructionInterrupted::Semantic { .. }) => {
                Err(*original.refusal().expect("a deposited refusal"))
            }
            Err(other) => panic!("unexpected stop {other:?}"),
        }
    }

    #[test]
    fn valid_typed_graph_passes() {
        let graph = validate_high(vec![tokens(0), embedding(1, 0)]).expect("valid graph");
        assert_eq!(graph.nodes().len(), 2);
    }

    #[test]
    fn forward_reference_fails_closed() {
        assert_eq!(
            validate_high(vec![embedding(1, 0), tokens(0)]),
            Err(GraphError::NonTopologicalInput {
                node: NodeId(1),
                input: NodeId(0),
            })
        );
    }

    #[test]
    fn cycles_missing_inputs_and_wrong_dtypes_fail_closed() {
        let mut cyclic = embedding(1, 1);
        cyclic.inputs = vec![NodeId(1)];
        assert!(matches!(
            validate_high(vec![cyclic]),
            Err(GraphError::Cycle(NodeId(1)))
        ));

        assert!(matches!(
            validate_high(vec![embedding(1, 9)]),
            Err(GraphError::MissingInput { .. })
        ));

        let mut wrong = tokens(0);
        wrong.output.element_type = ElementType::F32;
        assert_eq!(
            validate_high(vec![wrong]),
            Err(GraphError::IllegalTensor(NodeId(0)))
        );
    }

    #[test]
    fn state_effects_are_exact() {
        let shape = TensorSpec::new(ElementType::F32, vec![1, 4, 16]).expect("shape");
        let attention = HighNode {
            id: NodeId(2),
            operation: HighOperation::CausalAttention { gate: None },
            inputs: vec![NodeId(1), NodeId(1), NodeId(1)],
            output: shape,
            state_effects: vec![state_effect(StateKind::Convolution)],
        };
        assert_eq!(
            validate_high(vec![tokens(0), embedding(1, 0), attention]),
            Err(GraphError::IllegalStateEffects(NodeId(2)))
        );
    }

    // ---- lender arithmetic, corpus.md section 4.1 ----------------------------------------------

    const SITE: ConstructionChargeSite = ConstructionChargeSite::new(
        ConstructionPhase::HighValidation,
        ConstructionChargeEvent::CheckNode,
        0,
    );

    fn units(objects: u64, text: u64, work: u64, shape: u64) -> ConstructionChargeRequest {
        ConstructionChargeRequest::Units(ConstructionCharge::new(objects, text, work, shape))
    }

    fn budget(objects: u64, text: u64, work: u64, shape: u64) -> ConstructionBudget {
        ConstructionBudget::new(ConstructionCharge::new(objects, text, work, shape))
    }

    const STOP: ConstructionInterrupted = ConstructionInterrupted::Budget {
        phase: ConstructionPhase::HighValidation,
    };

    #[test]
    fn p01_exact_fit_commits_all_four() {
        let mut lender = budget(1, 1, 1, 1);
        assert_eq!(lender.charge(SITE, units(1, 1, 1, 1)), Ok(()));
        assert_eq!(lender.usage(), ConstructionCharge::new(1, 1, 1, 1));
        assert_eq!(lender.cause(), None);
    }

    #[test]
    fn p02_one_over_is_limit_exceeded_and_p07_p08_the_cause_is_sticky() {
        let mut lender = budget(1, 1, 1, 1);
        lender.charge(SITE, units(1, 1, 1, 1)).expect("exact fit");
        assert_eq!(lender.charge(SITE, units(0, 0, 1, 0)), Err(STOP));
        let first = ConstructionChargeRefusal::LimitExceeded {
            site: SITE,
            category: ConstructionChargeCategory::Work,
            used: 1,
            requested: 1,
            limit: 1,
        };
        assert_eq!(lender.cause(), Some(&first));
        assert_eq!(lender.usage(), ConstructionCharge::new(1, 1, 1, 1));
        let stored: *const ConstructionChargeRefusal = lender.cause().expect("cause");
        // P07: a zero bundle and a fitting-looking bundle are both refused; nothing changes.
        assert_eq!(lender.charge(SITE, units(0, 0, 0, 0)), Err(STOP));
        assert_eq!(lender.charge(SITE, units(1, 0, 0, 0)), Err(STOP));
        // P08: an overflowed request does not replace the stored cause either.
        assert_eq!(
            lender.charge(
                SITE,
                ConstructionChargeRequest::CalculationOverflow {
                    category: ConstructionChargeCategory::Objects
                }
            ),
            Err(STOP)
        );
        assert_eq!(lender.cause(), Some(&first));
        assert!(std::ptr::eq(stored, lender.cause().expect("cause")));
        assert_eq!(lender.usage(), ConstructionCharge::new(1, 1, 1, 1));
    }

    #[test]
    fn p03_a_refused_bundle_commits_no_category() {
        let mut lender = budget(10, 10, 5, 10);
        assert_eq!(lender.charge(SITE, units(1, 1, 6, 1)), Err(STOP));
        assert_eq!(
            lender.cause(),
            Some(&ConstructionChargeRefusal::LimitExceeded {
                site: SITE,
                category: ConstructionChargeCategory::Work,
                used: 0,
                requested: 6,
                limit: 5,
            })
        );
        assert_eq!(lender.usage(), ConstructionCharge::default());
    }

    #[test]
    fn p04_categories_are_checked_in_the_fixed_order() {
        let mut lender = budget(0, 0, 0, 0);
        assert_eq!(lender.charge(SITE, units(1, 1, 1, 1)), Err(STOP));
        assert_eq!(
            lender.cause().map(ConstructionChargeRefusal::category),
            Some(ConstructionChargeCategory::Objects)
        );
    }

    #[test]
    fn p05_counter_overflow_is_distinct_from_exhaustion() {
        let mut lender = budget(u64::MAX, u64::MAX, u64::MAX, u64::MAX);
        lender
            .charge(SITE, units(0, 0, u64::MAX - 1, 0))
            .expect("fits");
        assert_eq!(lender.charge(SITE, units(0, 0, 2, 0)), Err(STOP));
        assert_eq!(
            lender.cause(),
            Some(&ConstructionChargeRefusal::CounterOverflow {
                site: SITE,
                category: ConstructionChargeCategory::Work,
                used: u64::MAX - 1,
                requested: 2,
            })
        );
        assert_eq!(lender.usage().work, u64::MAX - 1);
    }

    #[test]
    fn p06_request_overflow_is_stored_at_its_site() {
        let mut lender = ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS);
        assert_eq!(
            lender.charge(
                SITE,
                ConstructionChargeRequest::CalculationOverflow {
                    category: ConstructionChargeCategory::ShapeSlots
                }
            ),
            Err(STOP)
        );
        assert_eq!(
            lender.cause(),
            Some(&ConstructionChargeRefusal::RequestOverflow {
                site: SITE,
                category: ConstructionChargeCategory::ShapeSlots,
            })
        );
        assert_eq!(lender.usage(), ConstructionCharge::default());
    }

    #[test]
    fn p09_a_zero_bundle_changes_nothing() {
        let mut lender = ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS);
        assert_eq!(lender.charge(SITE, units(0, 0, 0, 0)), Ok(()));
        assert_eq!(lender.usage(), ConstructionCharge::default());
        assert_eq!(lender.cause(), None);
        assert_eq!(lender.limits(), ConstructionBudget::DEFAULT_LIMITS);
    }

    #[test]
    fn p10_the_marker_carries_the_site_phase() {
        let mut lender = budget(0, 0, 0, 0);
        let site = ConstructionChargeSite::new(
            ConstructionPhase::Registry,
            ConstructionChargeEvent::RegistryStart,
            0,
        );
        assert_eq!(
            lender.charge(site, units(1, 0, 0, 0)),
            Err(ConstructionInterrupted::Budget {
                phase: ConstructionPhase::Registry
            })
        );
    }

    #[test]
    fn p11_formulas() {
        let of = ChargeAmount::of;
        assert_eq!(ChargeAmount::text_probe(of(2), of(5)), of(18));
        assert_eq!(ChargeAmount::text_probe(of(0), of(5)), of(6));
        assert_eq!(ChargeAmount::probe(of(0)), of(1));
        assert_eq!(ChargeAmount::probe(of(4)), of(4));
        assert_eq!(ChargeAmount::probe(of(7)), of(4));
        assert_eq!(ChargeAmount::scan(of(3), of(2)), of(10));
        assert_eq!(ChargeAmount::equal(of(5), of(6)), of(6));
    }

    #[test]
    fn p12_formula_overflow_is_sent_never_wrapped() {
        let request = ConstructionChargeRequest::bundle(
            ChargeAmount::of(1),
            ChargeAmount::ZERO,
            ChargeAmount::text_probe(ChargeAmount::of(3), ChargeAmount::of(u64::MAX)),
            ChargeAmount::ZERO,
        );
        assert_eq!(
            request,
            ConstructionChargeRequest::CalculationOverflow {
                category: ConstructionChargeCategory::Work
            }
        );
    }

    #[test]
    fn p12b_the_first_overflowed_category_is_named_in_the_fixed_order() {
        // RegisterTensor's TextBytes is `2q + text(d)` and its work contains `2·text_probe(n, q)`;
        // with q = u64::MAX / 2 + 1 both overflow, and TextBytes is computed first.
        let q = ChargeAmount::of(u64::MAX / 2 + 1);
        let request = ConstructionChargeRequest::bundle(
            ChargeAmount::of(3),
            q * 2 + ChargeAmount::of(10),
            ChargeAmount::text_probe(ChargeAmount::of(2), q) * 2,
            ChargeAmount::of(1),
        );
        assert_eq!(
            request,
            ConstructionChargeRequest::CalculationOverflow {
                category: ConstructionChargeCategory::TextBytes
            }
        );
    }
}
