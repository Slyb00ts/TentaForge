// =============================================================================
// File: module.rs
// Description: The graph itself: values and their types, operations with their payloads, regions,
//              the module, and the explicit limits that make an untrusted graph safe to walk.
// Example: Module { dialect: Dialect::Core, body: region, ..Module::empty(Dialect::Core) }
// =============================================================================

use crate::check::CheckClass;
use crate::effect::EffectSet;
use crate::execution::{
    CollectiveParticipation, CommunicatorMembership, EdgeExactness, MidDecisions, ShardingSpec,
};
use crate::high::{CustomOperationId, HighSemanticSpec};
use crate::identity::{
    Dialect, DialectLevel, DomainDialect, OpId, RegionId, TargetDialect, TokenId, ValueId,
};
use crate::refusal::{Location, Refusal, RefusalKind, RefusalSet, SpecificationDefect};
use crate::state::{StateAccessContract, StateRepresentation, StateTranscode};
use std::collections::BTreeSet;
use tenta_quant::{BackendId, ElementType, NumericRegistry, RngStreamId};
use tenta_tensor::{DimExpr, LogicalLayout, ShapeClassId, ShapeExpr, TensorType, TensorTypeDraft};

/// The type of one SSA value.
///
/// A thin frame around [`TensorType`], holding the element and the logical layout the draft
/// declared beside the validated type. `tenta-tensor` keeps both private and exposes neither, so
/// without this the verifier could compare whole types and never say *which* half differed. There
/// is exactly one constructor and it takes one draft, so the two copies cannot drift: they are the
/// same draft read twice, not two declarations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValueType {
    tensor_type: TensorType,
    element: ElementType,
    layout: LogicalLayout,
}

impl ValueType {
    /// Validates a draft against the registry and keeps what the validated type does not expose.
    ///
    /// The element is resolved here, which is where an unregistered `Custom` element stops.
    pub fn new(draft: TensorTypeDraft, registry: &NumericRegistry) -> Result<Self, Refusal> {
        let element = draft.element.clone();
        let layout = draft.logical_layout.clone();
        let tensor_type = TensorType::validate(draft, registry).map_err(|defect| {
            Refusal::at(
                CheckClass::TypesShapesLayouts,
                Location::Specification,
                RefusalKind::MalformedValueType {
                    defect: Box::new(defect),
                },
            )
        })?;
        Ok(Self {
            tensor_type,
            element,
            layout,
        })
    }

    #[must_use]
    pub const fn tensor_type(&self) -> &TensorType {
        &self.tensor_type
    }

    #[must_use]
    pub const fn element(&self) -> &ElementType {
        &self.element
    }

    #[must_use]
    pub const fn layout(&self) -> &LogicalLayout {
        &self.layout
    }

    #[must_use]
    pub const fn shape(&self) -> &ShapeExpr {
        self.tensor_type.shape()
    }

    #[must_use]
    pub fn rank(&self) -> usize {
        self.tensor_type.shape().rank()
    }

    /// Whether the shape has an axis that is not known at graph construction.
    #[must_use]
    pub fn dynamic_dims(&self) -> Vec<&DimExpr> {
        match self.tensor_type.shape() {
            ShapeExpr::Static(_) | ShapeExpr::Ragged(_) => Vec::new(),
            ShapeExpr::Symbolic(dims) => dims
                .iter()
                .filter(|dim| !matches!(dim, DimExpr::Static(_)))
                .collect(),
        }
    }

    #[must_use]
    pub const fn is_ragged(&self) -> bool {
        matches!(self.tensor_type.shape(), ShapeExpr::Ragged(_))
    }

    /// The static extent of one axis, when the shape has one there.
    #[must_use]
    pub fn static_extent(&self, axis: usize) -> Option<u64> {
        match self.tensor_type.shape() {
            ShapeExpr::Static(shape) => shape.dims().get(axis).copied(),
            ShapeExpr::Symbolic(dims) => match dims.get(axis) {
                Some(DimExpr::Static(extent)) => Some(*extent),
                Some(DimExpr::Symbolic(_) | DimExpr::Bounded { .. }) | None => None,
            },
            ShapeExpr::Ragged(_) => None,
        }
    }
}

/// One SSA value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Value {
    pub id: ValueId,
    pub value_type: ValueType,
    /// The shape class a dynamic value is specialized against. A dynamic axis without one is a
    /// refusal: there is nothing to key a plan by and nothing to bound the specialization.
    pub shape_class: Option<ShapeClassId>,
}

impl Value {
    #[must_use]
    pub const fn new(id: ValueId, value_type: ValueType) -> Self {
        Self {
            id,
            value_type,
            shape_class: None,
        }
    }

    #[must_use]
    pub fn in_shape_class(mut self, class: ShapeClassId) -> Self {
        self.shape_class = Some(class);
        self
    }
}

/// A `Custom` operation a backend implements as a native region rather than by decomposition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CustomBackendOperation {
    pub operation: CustomOperationId,
    pub backend: BackendId,
}

/// What a high-level operation carries.
#[derive(Clone, Debug, PartialEq)]
pub struct HighPayload {
    pub domain: DomainDialect,
    /// The typed model semantics, for the operations that carry one.
    pub spec: Option<HighSemanticSpec>,
    /// Set when this operation is a backend's native region rather than a portable one.
    pub custom_backend: Option<CustomBackendOperation>,
}

/// Which shape of control flow an operation is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ControlFlowKind {
    Conditional,
    Loop,
}

/// A draw from a stream of randomness.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RngDraw {
    pub stream: RngStreamId,
}

/// Logical communication with a peer, at the level where the peer is a participant and not an
/// address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum CommunicationKind {
    Send,
    Receive,
}

/// What a Core operation carries.
///
/// A closed list of *categories*, which is what chapter 9.2 enumerates. Which tensor operation a
/// `Tensor` is remains a registry identity, so the set of operators is open.
///
/// Deliberately **not** `#[non_exhaustive]`, and every match on it in the verifier is exhaustive
/// with no wildcard arm. A ninth category would otherwise slip past the effect check and the state
/// check in silence, which is exactly the failure this list exists to prevent.
#[derive(Clone, Debug, PartialEq)]
pub enum CorePayload {
    /// A portable tensor computation.
    Tensor,
    /// A read of, an append to or an overwrite of a state slot.
    StateAccess(StateAccessContract),
    /// The explicit edge that changes a slot's phase or encoding.
    StateTranscode(StateTranscode),
    ControlFlow(ControlFlowKind),
    Rng(RngDraw),
    Collective(CollectiveParticipation),
    Communication(CommunicationKind),
}

/// Whether an operation is a region the scheduler may place as a whole.
///
/// Chapter 9.3 lists schedulable regions beside layouts, sharding, placement hints, quantization
/// lowering, fusion boundaries and cache/recompute decisions as the decisions the Mid level makes
/// explicit. It lives on the operation rather than inside `MidDecisions` only because
/// `MidDecisions` is built by struct literal outside this crate today; the verifier refuses the
/// decision on any operation that is not at the Mid level, so it remains a Mid-level decision.
///
/// Closed, and there is no `Default`: `Op::new` writes the conservative half explicitly, because
/// an operation nobody has decided about is sequenced where it stands and never freely placeable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RegionScheduling {
    /// The operation and everything in its regions may be placed as one unit.
    SchedulableRegion,
    /// The operation stays where the graph puts it.
    Sequenced,
}

/// What a target-dialect operation carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetPayload {
    pub family: TargetDialect,
}

/// The payload of an operation, one variant per dialect level.
///
/// Closed, because it is [`DialectLevel`] with data attached and that list is closed. Every match
/// on it in the verifier is exhaustive.
#[derive(Clone, Debug, PartialEq)]
pub enum OperationPayload {
    High(Box<HighPayload>),
    Core(Box<CorePayload>),
    Mid(Box<MidDecisions>),
    Target(TargetPayload),
}

impl OperationPayload {
    /// The Core payload, when this is one.
    ///
    /// Not a `TryFrom` and not a panic: an operation of another level is an ordinary answer here,
    /// because most checks are interested in one level and have nothing to say about the others.
    #[must_use]
    pub const fn as_core(&self) -> Option<&CorePayload> {
        match self {
            Self::Core(payload) => Some(payload),
            Self::High(_) | Self::Mid(_) | Self::Target(_) => None,
        }
    }

    #[must_use]
    pub const fn level(&self) -> DialectLevel {
        match self {
            Self::High(_) => DialectLevel::High,
            Self::Core(_) => DialectLevel::Core,
            Self::Mid(_) => DialectLevel::Mid,
            Self::Target(_) => DialectLevel::Target,
        }
    }
}

/// One operation.
///
/// The fields are public because a graph is data a builder assembles and a verifier reads; hiding
/// them behind setters would buy nothing, since nothing here is an invariant a constructor could
/// keep. What cannot be assembled by hand is the *verified* module, and that is in the verifier
/// crate.
#[derive(Clone, Debug, PartialEq)]
pub struct Op {
    pub id: OpId,
    /// Which registered semantics this operation is. Not a name and not a variant: the set of
    /// operations grows by registering, which is what invariant 10 needs.
    pub semantics: tenta_quant::RegisteredSemanticId,
    pub payload: OperationPayload,
    pub operands: Vec<ValueId>,
    pub results: Vec<Value>,
    pub regions: Vec<Region>,
    pub effects: EffectSet,
    /// The completions this operation waits for.
    pub awaits: BTreeSet<TokenId>,
    /// The completion this operation publishes, when it finishes asynchronously.
    pub completion: Option<TokenId>,
    pub sharding: Option<ShardingSpec>,
    pub exactness: EdgeExactness,
    /// Whether this operation is a schedulable region (chapter 9.3). Only a Mid-level operation
    /// may declare one.
    pub scheduling: RegionScheduling,
    /// The row metadata a ragged operand needs. The row lengths are the shape, so an operation over
    /// a ragged operand without them is operating on a shape it does not have.
    pub ragged_metadata: Option<ValueId>,
}

impl Op {
    /// An operation with no operands, no results and no effects.
    #[must_use]
    pub fn new(
        id: OpId,
        semantics: tenta_quant::RegisteredSemanticId,
        payload: OperationPayload,
    ) -> Self {
        Self {
            id,
            semantics,
            payload,
            operands: Vec::new(),
            results: Vec::new(),
            regions: Vec::new(),
            effects: EffectSet::pure(),
            awaits: BTreeSet::new(),
            completion: None,
            sharding: None,
            exactness: EdgeExactness::Exact,
            scheduling: RegionScheduling::Sequenced,
            ragged_metadata: None,
        }
    }

    #[must_use]
    pub fn with_operands(mut self, operands: Vec<ValueId>) -> Self {
        self.operands = operands;
        self
    }

    #[must_use]
    pub fn with_result(mut self, result: Value) -> Self {
        self.results.push(result);
        self
    }

    #[must_use]
    pub fn with_effects(mut self, effects: EffectSet) -> Self {
        self.effects = effects;
        self
    }

    #[must_use]
    pub const fn with_scheduling(mut self, scheduling: RegionScheduling) -> Self {
        self.scheduling = scheduling;
        self
    }
}

/// A region: a scope with its own arguments, its own operations and its own results.
#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    pub id: RegionId,
    pub arguments: Vec<Value>,
    pub ops: Vec<Op>,
    pub results: Vec<ValueId>,
    /// The completions this region publishes. An asynchronous operation whose completion no output
    /// token can reach may still be running when the region is considered finished.
    pub result_tokens: BTreeSet<TokenId>,
}

impl Region {
    #[must_use]
    pub fn new(id: RegionId) -> Self {
        Self {
            id,
            arguments: Vec::new(),
            ops: Vec::new(),
            results: Vec::new(),
            result_tokens: BTreeSet::new(),
        }
    }

    #[must_use]
    pub fn with_ops(mut self, ops: Vec<Op>) -> Self {
        self.ops = ops;
        self
    }
}

/// One module in one dialect.
#[derive(Clone, Debug, PartialEq)]
pub struct Module {
    pub dialect: Dialect,
    /// Values that exist before the body runs: weights, request inputs, region arguments of the
    /// caller.
    pub inputs: Vec<Value>,
    pub body: Region,
    /// The phase and encoding each state slot is in where the module begins.
    pub state: Vec<StateRepresentation>,
    /// The memberships collectives in this module execute against.
    pub communicators: Vec<CommunicatorMembership>,
}

impl Module {
    #[must_use]
    pub fn empty(dialect: Dialect) -> Self {
        Self {
            dialect,
            inputs: Vec::new(),
            body: Region::new(RegionId::new(0)),
            state: Vec::new(),
            communicators: Vec::new(),
        }
    }

    /// Every operation in the module in pre-order, bounded by the limits, without recursion.
    ///
    /// Three properties matter here and each is a deliberate choice.
    ///
    /// The walk is **iterative**. A region tree arriving from outside the process is untrusted, and
    /// recursion over it puts its depth on the call stack before any limit has been checked; a
    /// twenty-thousand-deep graph would abort the process rather than be refused by it.
    ///
    /// The walk is **bounded as it goes**. The limits are not checked afterwards on a vector that
    /// has already been allocated: the traversal stops at the first breach, so a graph claiming a
    /// billion operations costs the bound, not the billion.
    ///
    /// The walk is **pre-order**, so a state slot's representation can be tracked by reading the
    /// entries in the order they come back.
    pub fn walk_bounded(&self, limits: GraphLimits) -> Result<Vec<WalkEntry<'_>>, RefusalSet> {
        struct Frame<'module> {
            region: &'module Region,
            index: usize,
            depth: usize,
            enclosing: Vec<RegionId>,
        }

        let mut entries: Vec<WalkEntry<'_>> = Vec::new();
        let mut values = self.inputs.len();
        let mut stack: Vec<Frame<'_>> = vec![Frame {
            region: &self.body,
            index: 0,
            depth: 0,
            enclosing: Vec::new(),
        }];
        if values > limits.max_values() {
            return Err(RefusalSet::one(Refusal::at(
                CheckClass::GraphBounds,
                Location::Module,
                RefusalKind::ValueLimitExceeded {
                    limit: limits.max_values(),
                    found: values,
                },
            )));
        }

        while let Some(frame) = stack.last_mut() {
            let region = frame.region;
            let depth = frame.depth;
            let index = frame.index;
            if depth > limits.max_region_depth() {
                return Err(RefusalSet::one(Refusal::at(
                    CheckClass::GraphBounds,
                    Location::Region(region.id),
                    RefusalKind::RegionDepthLimitExceeded {
                        limit: limits.max_region_depth(),
                        found: depth,
                    },
                )));
            }
            let Some(op) = region.ops.get(index) else {
                stack.pop();
                continue;
            };
            frame.index = index.saturating_add(1);
            let mut enclosing = frame.enclosing.clone();
            enclosing.push(region.id);

            if entries.len() >= limits.max_operations() {
                return Err(RefusalSet::one(Refusal::at(
                    CheckClass::GraphBounds,
                    Location::Module,
                    RefusalKind::OperationLimitExceeded {
                        limit: limits.max_operations(),
                        found: entries.len().saturating_add(1),
                    },
                )));
            }
            if op.operands.len() > limits.max_operands() {
                return Err(RefusalSet::one(Refusal::at(
                    CheckClass::GraphBounds,
                    Location::Op(op.id),
                    RefusalKind::OperandLimitExceeded {
                        limit: limits.max_operands(),
                        found: op.operands.len(),
                    },
                )));
            }
            values = values.saturating_add(op.results.len());
            if index == 0 {
                values = values.saturating_add(region.arguments.len());
            }
            if values > limits.max_values() {
                return Err(RefusalSet::one(Refusal::at(
                    CheckClass::GraphBounds,
                    Location::Op(op.id),
                    RefusalKind::ValueLimitExceeded {
                        limit: limits.max_values(),
                        found: values,
                    },
                )));
            }

            entries.push(WalkEntry {
                op,
                region,
                index,
                depth,
                enclosing: enclosing.clone(),
            });
            for nested in op.regions.iter().rev() {
                stack.push(Frame {
                    region: nested,
                    index: 0,
                    depth: depth.saturating_add(1),
                    enclosing: enclosing.clone(),
                });
            }
        }
        Ok(entries)
    }
}

/// One operation as the walk sees it: which region holds it, how deep, and the chain of regions
/// enclosing it — which is exactly what a dominance check needs.
#[derive(Clone, Debug)]
pub struct WalkEntry<'module> {
    pub op: &'module Op,
    pub region: &'module Region,
    /// The operation's position inside its region. Textual order is what separates a misordering a
    /// topological sort could fix from a cycle no order can.
    pub index: usize,
    pub depth: usize,
    /// Outermost first, ending with the region holding the operation.
    pub enclosing: Vec<RegionId>,
}

/// The explicit bounds a graph is checked against before anything walks it.
///
/// The card's contract is blunt: a graph is untrusted data, and recursion, node count, arity and
/// region depth have declared limits. Without them a verifier is a denial-of-service surface with
/// good intentions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphLimits {
    max_operations: usize,
    max_values: usize,
    max_operands: usize,
    max_region_depth: usize,
}

impl GraphLimits {
    /// The limits this workspace verifies with.
    ///
    /// Not a `Default`: which limits apply is a decision a caller makes, and a silently applied
    /// default is how a limit stops being one.
    pub const STRICT: Self = Self {
        max_operations: 1 << 20,
        max_values: 1 << 21,
        max_operands: 1 << 10,
        max_region_depth: 64,
    };

    /// Builds limits, refusing a zero.
    pub fn new(
        max_operations: usize,
        max_values: usize,
        max_operands: usize,
        max_region_depth: usize,
    ) -> Result<Self, Refusal> {
        if max_operations == 0 || max_values == 0 || max_operands == 0 || max_region_depth == 0 {
            return Err(Refusal::malformed_specification(
                SpecificationDefect::ZeroLimit,
            ));
        }
        Ok(Self {
            max_operations,
            max_values,
            max_operands,
            max_region_depth,
        })
    }

    #[must_use]
    pub const fn max_operations(&self) -> usize {
        self.max_operations
    }

    #[must_use]
    pub const fn max_values(&self) -> usize {
        self.max_values
    }

    #[must_use]
    pub const fn max_operands(&self) -> usize {
        self.max_operands
    }

    #[must_use]
    pub const fn max_region_depth(&self) -> usize {
        self.max_region_depth
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_refuse_a_zero() {
        assert!(GraphLimits::new(0, 1, 1, 1).is_err());
        assert!(GraphLimits::new(1, 1, 1, 1).is_ok());
        assert_eq!(GraphLimits::STRICT.max_region_depth(), 64);
    }

    #[test]
    fn an_empty_module_walks_to_nothing() {
        let module = Module::empty(Dialect::Core);
        assert_eq!(
            module
                .walk_bounded(GraphLimits::STRICT)
                .map(|ops| ops.len()),
            Ok(0)
        );
    }
}
