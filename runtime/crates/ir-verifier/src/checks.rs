// =============================================================================
// File: checks.rs
// Description: One function per check class of chapter 9.6, each appending every refusal it finds
//              rather than returning the first.
// Example: check_effects_and_aliasing(&entries, &context, &mut refusals)
// =============================================================================

use crate::verify::{
    Definitions, RegionDependencies, VerificationContext, duplicate_definitions,
    duplicate_operation_ids, duplicate_region_ids, group_by_region,
};
use std::collections::{BTreeMap, BTreeSet};
use tenta_ir::{
    AttentionMemorySpec, AttentionWindow, CheckClass, CorePayload, CustomFamily, Dialect,
    DialectLevel, EdgeExactness, EffectSet, ElementConstraint, ExpertCapacityPolicy,
    FusionBoundary, HighSemanticSpec, IndexedSparseDefect, LinearRecurrentAttentionSpec, Location,
    LoweringWitness, Materialization, Module, Op, OpId, OperandConstraint, OperationPayload,
    OperationSemantics, PlanTransform, PositionEncodingSpec, PositionSectionDefect,
    RecomputeObstacle, Refusal, RefusalKind, RegionId, RegionScheduling, ResourceRef,
    SchedulingObstacle, ShapeRelation, SpecificationDefect, StateEncodingPhase, StateSchemaRef,
    StateSlot, TokenId, ValueRole, ValueType, WalkEntry, YarnPositionSpec,
};
use tenta_quant::{RegisteredSemanticId, SemanticVersion};
use tenta_tensor::DimExpr;

fn at(class: CheckClass, op: OpId, kind: RefusalKind) -> Refusal {
    Refusal::at(class, Location::Op(op), kind)
}

/// Resolves an operation's semantics, or `None` when it is not registered.
///
/// The refusal for an unregistered operation is raised once, by `check_registered_semantics`. Every
/// other check reads `None` as "there is nothing to compare against here" and moves on, so one
/// unregistered operation produces one refusal rather than eleven.
fn semantics<'context>(
    op: &Op,
    context: &VerificationContext<'context>,
) -> Option<&'context OperationSemantics> {
    context.registry().resolve_operation(&op.semantics).ok()
}

// ---- value dominance and SSA -----------------------------------------------------------------

pub(crate) fn check_ssa_and_dominance(
    module: &Module,
    entries: &[WalkEntry<'_>],
    definitions: &Definitions<'_>,
    out: &mut Vec<Refusal>,
) {
    // Identity first. Dominance compares region identities and every refusal, dependency edge and
    // lowering step keys on an operation identity, so a repeat does not produce a wrong answer to
    // one question — it makes every later answer meaningless.
    for op in duplicate_operation_ids(entries) {
        out.push(Refusal::at(
            CheckClass::ValueDominanceAndSsa,
            Location::Op(op),
            RefusalKind::DuplicateOperationId { op },
        ));
    }
    for region in duplicate_region_ids(module, entries) {
        out.push(Refusal::at(
            CheckClass::ValueDominanceAndSsa,
            Location::Region(region),
            RefusalKind::DuplicateRegionId { region },
        ));
    }
    if !out.is_empty() {
        // Everything below reads identities as if they meant one thing each.
        return;
    }

    for value in duplicate_definitions(entries, module) {
        out.push(Refusal::at(
            CheckClass::ValueDominanceAndSsa,
            Location::Value(value),
            RefusalKind::DuplicateDefinition { value },
        ));
    }

    for entry in entries {
        for operand in &entry.op.operands {
            let Some(definition) = definitions.get(operand) else {
                out.push(at(
                    CheckClass::ValueDominanceAndSsa,
                    entry.op.id,
                    RefusalKind::UndefinedValue { value: *operand },
                ));
                continue;
            };
            if !entry.enclosing.contains(&definition.region) {
                out.push(at(
                    CheckClass::ValueDominanceAndSsa,
                    entry.op.id,
                    RefusalKind::DominanceViolation {
                        value: *operand,
                        defined_in: definition.region,
                        used_in: entry.region.id,
                    },
                ));
            }
        }
    }

    for (region, group) in group_by_region(entries) {
        let dependencies = RegionDependencies::build(&group, definitions, Some(region));
        let cycle = dependencies.cyclic_members();
        if !cycle.is_empty() {
            out.push(Refusal::at(
                CheckClass::ValueDominanceAndSsa,
                Location::Region(region),
                RefusalKind::CyclicDependency { cycle },
            ));
            // A region whose dataflow does not hold has no meaningful textual order to check
            // against, so the ordering check for it stops here.
            continue;
        }
        for entry in &group {
            for operand in &entry.op.operands {
                let Some(definition) = definitions.get(operand) else {
                    continue;
                };
                if definition.region != region {
                    continue;
                }
                let (Some(producer), Some(order)) = (definition.producer, definition.order) else {
                    continue;
                };
                if order >= entry.index {
                    out.push(at(
                        CheckClass::ValueDominanceAndSsa,
                        entry.op.id,
                        RefusalKind::UseBeforeDefinition {
                            value: *operand,
                            defined_by: producer,
                        },
                    ));
                }
            }
        }
    }
}

// ---- dialect membership ----------------------------------------------------------------------

pub(crate) fn check_dialect_membership(
    module: &Module,
    entries: &[WalkEntry<'_>],
    context: &VerificationContext<'_>,
    out: &mut Vec<Refusal>,
) {
    let level = module.dialect.level();
    for entry in entries {
        if entry.op.payload.level() != level {
            out.push(at(
                CheckClass::DialectLegality,
                entry.op.id,
                RefusalKind::OperationNotInDialect {
                    expected: level,
                    found: entry.op.payload.level(),
                },
            ));
            continue;
        }
        if let Some(semantics) = semantics(entry.op, context)
            && semantics.level() != level
        {
            out.push(at(
                CheckClass::DialectLegality,
                entry.op.id,
                RefusalKind::OperationNotInDialect {
                    expected: level,
                    found: semantics.level(),
                },
            ));
        }
        match (&module.dialect, &entry.op.payload) {
            (Dialect::High(domain), OperationPayload::High(payload)) => {
                let declared = semantics(entry.op, context).and_then(OperationSemantics::domain);
                if payload.domain != *domain {
                    out.push(at(
                        CheckClass::DialectLegality,
                        entry.op.id,
                        RefusalKind::OperationNotInDomain {
                            expected: *domain,
                            found: payload.domain,
                        },
                    ));
                } else if let Some(declared) = declared
                    && declared != payload.domain
                {
                    // The module and the payload agree and the registry says this operation
                    // belongs to another domain. That is a mislabelled node rather than a
                    // mislabelled module, and it needs its own answer.
                    out.push(at(
                        CheckClass::DialectLegality,
                        entry.op.id,
                        RefusalKind::OperationNotInDomain {
                            expected: declared,
                            found: payload.domain,
                        },
                    ));
                }
            }
            (Dialect::Target(family), OperationPayload::Target(payload)) => {
                if payload.family != *family {
                    out.push(at(
                        CheckClass::DialectLegality,
                        entry.op.id,
                        RefusalKind::OperationNotInTargetFamily {
                            expected: *family,
                            found: payload.family,
                        },
                    ));
                } else if *family != context.target().dialect() {
                    out.push(at(
                        CheckClass::DialectLegality,
                        entry.op.id,
                        RefusalKind::OperationNotInTargetFamily {
                            expected: context.target().dialect(),
                            found: *family,
                        },
                    ));
                } else if let Some(declared) =
                    semantics(entry.op, context).and_then(OperationSemantics::target_family)
                    && declared != *family
                {
                    out.push(at(
                        CheckClass::DialectLegality,
                        entry.op.id,
                        RefusalKind::OperationNotInTargetFamily {
                            expected: declared,
                            found: *family,
                        },
                    ));
                }
            }
            // Exhaustive over the legal pairs. The payload's level was compared to the module's
            // above and mismatches `continue`d, so nothing else can reach here — and if a fifth
            // level ever arrives, this stops compiling instead of falling into a wildcard.
            (Dialect::Core, OperationPayload::Core(_))
            | (Dialect::Mid, OperationPayload::Mid(_)) => {}
            (
                Dialect::High(_) | Dialect::Core | Dialect::Mid | Dialect::Target(_),
                OperationPayload::High(_)
                | OperationPayload::Core(_)
                | OperationPayload::Mid(_)
                | OperationPayload::Target(_),
            ) => {}
        }
    }
}

// ---- types, shapes and layouts -----------------------------------------------------------------

pub(crate) fn check_types_shapes_layouts(
    entries: &[WalkEntry<'_>],
    definitions: &Definitions<'_>,
    context: &VerificationContext<'_>,
    out: &mut Vec<Refusal>,
) {
    for definition in definitions.values() {
        if definition.value.shape_class.is_some() {
            continue;
        }
        for dim in definition.value.value_type.dynamic_dims() {
            let symbol = match dim {
                DimExpr::Symbolic(symbol) | DimExpr::Bounded { symbol, .. } => symbol.clone(),
                DimExpr::Static(_) => continue,
            };
            out.push(Refusal::at(
                CheckClass::TypesShapesLayouts,
                Location::Value(definition.value.id),
                RefusalKind::DynamicDimensionWithoutShapeClass { symbol },
            ));
        }
    }

    for entry in entries {
        let operand_types: Vec<Option<&ValueType>> = entry
            .op
            .operands
            .iter()
            .map(|operand| {
                definitions
                    .get(operand)
                    .map(|definition| &definition.value.value_type)
            })
            .collect();

        for (index, value_type) in operand_types.iter().enumerate() {
            if let Some(value_type) = value_type
                && value_type.is_ragged()
                && entry.op.ragged_metadata.is_none()
            {
                out.push(at(
                    CheckClass::TypesShapesLayouts,
                    entry.op.id,
                    RefusalKind::RaggedOperandWithoutMetadata { operand: index },
                ));
            }
        }

        let Some(semantics) = semantics(entry.op, context) else {
            continue;
        };
        let signature = semantics.signature();
        if signature.operands.len() != entry.op.operands.len() {
            out.push(at(
                CheckClass::TypesShapesLayouts,
                entry.op.id,
                RefusalKind::OperandCountMismatch {
                    expected: signature.operands.len(),
                    found: entry.op.operands.len(),
                },
            ));
        }
        if signature.results.len() != entry.op.results.len() {
            out.push(at(
                CheckClass::TypesShapesLayouts,
                entry.op.id,
                RefusalKind::ResultCountMismatch {
                    expected: signature.results.len(),
                    found: entry.op.results.len(),
                },
            ));
        }

        for (index, constraint) in signature.operands.iter().enumerate() {
            if let Some(Some(value_type)) = operand_types.get(index) {
                check_constraint(
                    entry.op.id,
                    ValueRole::Operand,
                    index,
                    constraint,
                    value_type,
                    out,
                );
            }
        }
        // The results are constrained by the same signature and were previously not checked at
        // all, which left half of chapter 9.6's first bullet unenforced: an operation could promise
        // one element type and produce another.
        for (index, constraint) in signature.results.iter().enumerate() {
            if let Some(value) = entry.op.results.get(index) {
                check_constraint(
                    entry.op.id,
                    ValueRole::Result,
                    index,
                    constraint,
                    &value.value_type,
                    out,
                );
            }
        }

        if signature.shape_relation == ShapeRelation::AllOperandsEqual {
            check_operands_agree(entry, &operand_types, out);
        }
    }
}

/// One operand or result against one constraint.
///
/// Hoisted so that operands and results go through the same code: two copies of this would be two
/// places that have to agree about what a signature means.
fn check_constraint(
    op: OpId,
    role: ValueRole,
    index: usize,
    constraint: &OperandConstraint,
    value_type: &ValueType,
    out: &mut Vec<Refusal>,
) {
    if let ElementConstraint::Exact(expected) = &constraint.element
        && value_type.element() != expected.as_ref()
    {
        out.push(at(
            CheckClass::TypesShapesLayouts,
            op,
            RefusalKind::ElementTypeMismatch {
                role,
                index,
                expected: expected.clone(),
                found: Box::new(value_type.element().clone()),
            },
        ));
    }
    if let Some(rank) = constraint.rank
        && value_type.rank() != rank
    {
        out.push(at(
            CheckClass::TypesShapesLayouts,
            op,
            RefusalKind::RankMismatch {
                role,
                index,
                expected: rank,
                found: value_type.rank(),
            },
        ));
    }
    if let Some(layout) = &constraint.layout
        && value_type.layout() != layout
    {
        out.push(at(
            CheckClass::TypesShapesLayouts,
            op,
            RefusalKind::LayoutMismatch {
                role,
                index,
                expected: Box::new(layout.clone()),
                found: Box::new(value_type.layout().clone()),
            },
        ));
    }
}

/// The two shape disagreements chapter 9.6 separates: a different rank, and the same rank with a
/// different extent. They are different defects — one is a wiring mistake, the other is a size
/// mistake — and collapsing them into one refusal would tell a caller nothing about which.
fn check_operands_agree(
    entry: &WalkEntry<'_>,
    operand_types: &[Option<&ValueType>],
    out: &mut Vec<Refusal>,
) {
    let Some(Some(first)) = operand_types.first() else {
        return;
    };
    for (index, value_type) in operand_types.iter().enumerate().skip(1) {
        let Some(value_type) = value_type else {
            continue;
        };
        if value_type.rank() != first.rank() {
            out.push(at(
                CheckClass::TypesShapesLayouts,
                entry.op.id,
                RefusalKind::RankMismatch {
                    role: ValueRole::Operand,
                    index,
                    expected: first.rank(),
                    found: value_type.rank(),
                },
            ));
            continue;
        }
        for axis in 0..first.rank() {
            let (Some(expected), Some(found)) =
                (first.static_extent(axis), value_type.static_extent(axis))
            else {
                continue;
            };
            if expected != found {
                out.push(at(
                    CheckClass::TypesShapesLayouts,
                    entry.op.id,
                    RefusalKind::DimensionMismatch {
                        operand: index,
                        axis,
                        expected,
                        found,
                    },
                ));
            }
        }
    }
}

// ---- effects and aliasing --------------------------------------------------------------------

pub(crate) fn check_effects_and_aliasing(
    entries: &[WalkEntry<'_>],
    context: &VerificationContext<'_>,
    out: &mut Vec<Refusal>,
) {
    for entry in entries {
        // The registry and the payload can each reveal the same understatement. Collecting the
        // kinds first and pushing each once keeps one defect one refusal, which is what the corpus
        // compares against.
        let mut kinds: Vec<RefusalKind> = Vec::new();
        if let Some(semantics) = semantics(entry.op, context) {
            kinds.extend(semantics.understatements(&entry.op.effects));
        }
        if let Some(payload) = entry.op.payload.as_core() {
            let from_payload = match payload {
                CorePayload::StateAccess(contract) => (contract.operation().mutates()
                    && !entry.op.effects.writes_state())
                .then_some(RefusalKind::UnderstatedWrite),
                CorePayload::Rng(_) => {
                    (!entry.op.effects.consumes_rng()).then_some(RefusalKind::UnderstatedRng)
                }
                CorePayload::Collective(_) | CorePayload::Communication(_) => {
                    (!entry.op.effects.communicates())
                        .then_some(RefusalKind::UnderstatedCommunication)
                }
                // Exhaustive, with no wildcard: a ninth Core category has to break this build
                // rather than default to "declares nothing and that is fine".
                CorePayload::Tensor
                | CorePayload::StateTranscode(_)
                | CorePayload::ControlFlow(_) => None,
            };
            if let Some(kind) = from_payload
                && !kinds.contains(&kind)
            {
                kinds.push(kind);
            }
        }
        for kind in kinds {
            out.push(at(CheckClass::EffectsAndAliasing, entry.op.id, kind));
        }
    }

    check_aliasing(entries, out);
}

/// Two writes to one resource with nothing ordering them.
///
/// "Ordering" means one operation is reachable from the other through operands or dependency
/// tokens, or one encloses the other. The comparison is **module-wide**, not per region: a write in
/// a loop body and a write after the loop are two writes to one slot, and stopping at the region
/// edge would have called them ordered by not looking.
///
/// Where two writers sit inside the region tree of one enclosing operation and neither encloses the
/// other, they are treated as unordered. That is conservative — they may be in one straight-line
/// body — and it is the right direction while the IR has no model of which region runs.
fn check_aliasing(entries: &[WalkEntry<'_>], out: &mut Vec<Refusal>) {
    let mut writers: BTreeMap<&ResourceRef, Vec<OpId>> = BTreeMap::new();
    for entry in entries {
        for resource in entry.op.effects.writes() {
            if matches!(resource, ResourceRef::Value(_)) {
                continue;
            }
            writers.entry(resource).or_default().push(entry.op.id);
        }
    }
    if writers.values().all(|ops| ops.len() < 2) {
        return;
    }

    let ordering = ModuleOrdering::build(entries);
    for (resource, ops) in writers {
        if ops.len() < 2 {
            continue;
        }
        for (position, first) in ops.iter().enumerate() {
            for second in ops.iter().skip(position.saturating_add(1)) {
                if !ordering.are_ordered(*first, *second) {
                    out.push(at(
                        CheckClass::EffectsAndAliasing,
                        *first,
                        RefusalKind::AliasingConflict {
                            resource: resource.clone(),
                            other: *second,
                        },
                    ));
                }
            }
        }
    }
}

/// Whether two operations anywhere in the module are ordered relative to each other.
struct ModuleOrdering {
    dependencies: RegionDependencies,
    /// The outermost enclosing operation of each operation, or the operation itself when it is at
    /// the top level.
    outermost: BTreeMap<OpId, OpId>,
    /// The chain of operations enclosing each operation, outermost first.
    enclosing_ops: BTreeMap<OpId, Vec<OpId>>,
}

impl ModuleOrdering {
    fn build(entries: &[WalkEntry<'_>]) -> Self {
        // One graph over the whole module: `None` turns off the region filter rather than
        // pretending every definition lives in one made-up region.
        let mut definitions: Definitions<'_> = Definitions::new();
        for entry in entries {
            for value in &entry.op.results {
                definitions.insert(
                    value.id,
                    crate::verify::Definition {
                        value,
                        region: entry.region.id,
                        producer: Some(entry.op.id),
                        order: Some(entry.index),
                        shards: None,
                    },
                );
            }
        }
        let all: Vec<&WalkEntry<'_>> = entries.iter().collect();
        let dependencies = RegionDependencies::build(&all, &definitions, None);

        let mut region_owner: BTreeMap<RegionId, OpId> = BTreeMap::new();
        for entry in entries {
            for region in &entry.op.regions {
                region_owner.insert(region.id, entry.op.id);
            }
        }
        let mut enclosing_ops: BTreeMap<OpId, Vec<OpId>> = BTreeMap::new();
        let mut outermost: BTreeMap<OpId, OpId> = BTreeMap::new();
        for entry in entries {
            let chain: Vec<OpId> = entry
                .enclosing
                .iter()
                .filter_map(|region| region_owner.get(region).copied())
                .collect();
            outermost.insert(entry.op.id, chain.first().copied().unwrap_or(entry.op.id));
            enclosing_ops.insert(entry.op.id, chain);
        }
        Self {
            dependencies,
            outermost,
            enclosing_ops,
        }
    }

    fn encloses(&self, outer: OpId, inner: OpId) -> bool {
        self.enclosing_ops
            .get(&inner)
            .is_some_and(|chain| chain.contains(&outer))
    }

    fn are_ordered(&self, first: OpId, second: OpId) -> bool {
        if self.encloses(first, second) || self.encloses(second, first) {
            return true;
        }
        let first_top = self.outermost.get(&first).copied().unwrap_or(first);
        let second_top = self.outermost.get(&second).copied().unwrap_or(second);
        if first_top == second_top {
            // One enclosing operation, neither inside the other: two sibling regions, or two
            // operations of one body. Unordered until regions are modelled.
            return false;
        }
        self.dependencies.reaches(first_top, second_top)
            || self.dependencies.reaches(second_top, first_top)
    }
}

// ---- sharding and collectives ------------------------------------------------------------------

pub(crate) fn check_sharding_and_collectives(
    module: &Module,
    entries: &[WalkEntry<'_>],
    definitions: &Definitions<'_>,
    out: &mut Vec<Refusal>,
) {
    let memberships: BTreeMap<_, _> = module
        .communicators
        .iter()
        .map(|membership| (membership.id(), membership.participants()))
        .collect();

    for entry in entries {
        if let Some(sharding) = entry.op.sharding {
            for value in &entry.op.results {
                let rank = value.value_type.rank();
                if sharding.axis() >= rank {
                    out.push(at(
                        CheckClass::ShardingAndCollectives,
                        entry.op.id,
                        RefusalKind::ShardAxisOutOfRange {
                            axis: sharding.axis(),
                            rank,
                        },
                    ));
                    continue;
                }
                match value.value_type.static_extent(sharding.axis()) {
                    Some(extent) if extent % u64::from(sharding.shards()) != 0 => {
                        out.push(at(
                            CheckClass::ShardingAndCollectives,
                            entry.op.id,
                            RefusalKind::ShardAxisNotDivisible {
                                axis: sharding.axis(),
                                extent,
                                shards: sharding.shards(),
                            },
                        ));
                    }
                    Some(_) => {}
                    None => out.push(at(
                        CheckClass::ShardingAndCollectives,
                        entry.op.id,
                        RefusalKind::ShardedDynamicAxis {
                            axis: sharding.axis(),
                        },
                    )),
                }
            }
        }

        let mut expected: Option<u32> = None;
        for (index, operand) in entry.op.operands.iter().enumerate() {
            let Some(shards) = definitions.get(operand).and_then(|def| def.shards) else {
                continue;
            };
            match expected {
                None => expected = Some(shards),
                Some(first) if first != shards => out.push(at(
                    CheckClass::ShardingAndCollectives,
                    entry.op.id,
                    RefusalKind::ShardCountMismatch {
                        operand: index,
                        expected: first,
                        found: shards,
                    },
                )),
                Some(_) => {}
            }
        }

        if let Some(CorePayload::Collective(participation)) = entry.op.payload.as_core() {
            match memberships.get(&participation.communicator) {
                None => out.push(at(
                    CheckClass::ShardingAndCollectives,
                    entry.op.id,
                    RefusalKind::UnknownCommunicator {
                        communicator: participation.communicator,
                    },
                )),
                Some(membership) if **membership != participation.participants => {
                    out.push(at(
                        CheckClass::ShardingAndCollectives,
                        entry.op.id,
                        RefusalKind::CollectiveParticipantMismatch {
                            declared: participation.participants.clone(),
                            membership: (*membership).clone(),
                        },
                    ));
                }
                Some(_) => {}
            }
        }
    }
}

// ---- capabilities -----------------------------------------------------------------------------

pub(crate) fn check_capabilities(
    entries: &[WalkEntry<'_>],
    context: &VerificationContext<'_>,
    out: &mut Vec<Refusal>,
) {
    for entry in entries {
        let Some(semantics) = semantics(entry.op, context) else {
            continue;
        };
        for capability in semantics.required_capabilities() {
            if let Err(unsupported) = context.target().require(capability) {
                out.push(at(
                    CheckClass::RequiredCapabilities,
                    entry.op.id,
                    RefusalKind::MissingCapability {
                        unsupported: Box::new(unsupported),
                    },
                ));
            }
        }
    }
}

// ---- state representation ----------------------------------------------------------------------

pub(crate) fn check_state_representation(
    module: &Module,
    entries: &[WalkEntry<'_>],
    out: &mut Vec<Refusal>,
) {
    let mut current: BTreeMap<StateSlot, (StateEncodingPhase, RegisteredSemanticId)> = module
        .state
        .iter()
        .map(|representation| {
            (
                representation.slot(),
                (representation.phase(), representation.encoding().clone()),
            )
        })
        .collect();

    for entry in entries {
        let Some(payload) = entry.op.payload.as_core() else {
            continue;
        };
        match payload {
            CorePayload::StateAccess(contract) => {
                let Some((phase, encoding)) = current.get(&contract.slot()) else {
                    out.push(at(
                        CheckClass::StateRepresentation,
                        entry.op.id,
                        RefusalKind::UnknownStateSlot {
                            slot: contract.slot(),
                        },
                    ));
                    continue;
                };
                if *phase != contract.required_phase() {
                    out.push(at(
                        CheckClass::StateRepresentation,
                        entry.op.id,
                        RefusalKind::StatePhaseViolation {
                            slot: contract.slot(),
                            required: contract.required_phase(),
                            actual: *phase,
                        },
                    ));
                }
                if encoding != contract.required_encoding() {
                    out.push(at(
                        CheckClass::StateRepresentation,
                        entry.op.id,
                        RefusalKind::ImplicitTranscode {
                            slot: contract.slot(),
                            from: Box::new(encoding.clone()),
                            to: Box::new(contract.required_encoding().clone()),
                        },
                    ));
                }
            }
            CorePayload::StateTranscode(transcode) => {
                // A transcode inside a region is a transcode on a path that may not run. The walk
                // is pre-order and there is no model of which region executes, so accepting one
                // would let every later access be checked against a representation the slot might
                // never reach — invariant 57 and the forbidden implicit transcode, both bypassed by
                // one level of nesting. Refused outright until regions are modelled.
                if entry.depth > 0 {
                    out.push(at(
                        CheckClass::StateRepresentation,
                        entry.op.id,
                        RefusalKind::TranscodeInNestedRegion {
                            slot: transcode.slot(),
                        },
                    ));
                    continue;
                }
                let Some((phase, encoding)) = current.get(&transcode.slot()) else {
                    out.push(at(
                        CheckClass::StateRepresentation,
                        entry.op.id,
                        RefusalKind::UnknownStateSlot {
                            slot: transcode.slot(),
                        },
                    ));
                    continue;
                };
                if *phase != transcode.from().phase || *encoding != transcode.from().encoding {
                    out.push(at(
                        CheckClass::StateRepresentation,
                        entry.op.id,
                        RefusalKind::TranscodeSourceMismatch {
                            slot: transcode.slot(),
                            declared: Box::new(transcode.from().encoding.clone()),
                            actual: Box::new(encoding.clone()),
                        },
                    ));
                }
                // Invariant 6: a change of representation is visible only through a transformation
                // *verified as exact*, and a lossy one needs a pinned error contract and a new
                // lineage. `Op::new` leaves `exactness` at `Exact`, so a transcode between two
                // different encodings that nobody touched would carry invariant 6's strongest
                // claim by default. The claim has to be made, not inherited.
                if transcode.from().encoding != transcode.to().encoding
                    && entry.op.exactness == EdgeExactness::Exact
                {
                    out.push(at(
                        CheckClass::NumericContract,
                        entry.op.id,
                        RefusalKind::TranscodeDeclaredExact {
                            slot: transcode.slot(),
                            from: Box::new(transcode.from().encoding.clone()),
                            to: Box::new(transcode.to().encoding.clone()),
                        },
                    ));
                }
                current.insert(
                    transcode.slot(),
                    (transcode.to().phase, transcode.to().encoding.clone()),
                );
            }
            // Exhaustive, no wildcard: a ninth Core category must not default to "does not touch
            // state".
            CorePayload::Tensor
            | CorePayload::ControlFlow(_)
            | CorePayload::Rng(_)
            | CorePayload::Collective(_)
            | CorePayload::Communication(_) => {}
        }
    }
}

// ---- numeric contract ---------------------------------------------------------------------------

pub(crate) fn check_numeric_contract(entries: &[WalkEntry<'_>], out: &mut Vec<Refusal>) {
    for entry in entries {
        let EdgeExactness::Lossy(edge) = &entry.op.exactness else {
            continue;
        };
        if edge.error_contract.is_none() {
            out.push(at(
                CheckClass::NumericContract,
                entry.op.id,
                RefusalKind::LossyEdgeWithoutErrorContract,
            ));
        }
        if edge.lineage.is_none() {
            out.push(at(
                CheckClass::NumericContract,
                entry.op.id,
                RefusalKind::LossyEdgeWithoutLineage,
            ));
        }
    }
}

// ---- asynchronous dependencies -------------------------------------------------------------------

pub(crate) fn check_async_dependencies(
    entries: &[WalkEntry<'_>],
    definitions: &Definitions<'_>,
    context: &VerificationContext<'_>,
    out: &mut Vec<Refusal>,
) {
    let mut completions: BTreeMap<TokenId, OpId> = BTreeMap::new();
    for entry in entries {
        let Some(token) = entry.op.completion else {
            continue;
        };
        if completions.insert(token, entry.op.id).is_some() {
            out.push(at(
                CheckClass::AsyncDependencyCompleteness,
                entry.op.id,
                RefusalKind::DuplicateCompletionToken { token },
            ));
        }
    }

    let asynchronous: BTreeSet<OpId> = entries
        .iter()
        .filter(|entry| semantics(entry.op, context).is_some_and(OperationSemantics::asynchronous))
        .map(|entry| entry.op.id)
        .collect();

    for entry in entries {
        for token in &entry.op.awaits {
            if !completions.contains_key(token) {
                out.push(at(
                    CheckClass::AsyncDependencyCompleteness,
                    entry.op.id,
                    RefusalKind::UnknownDependencyToken { token: *token },
                ));
            }
        }
        for operand in &entry.op.operands {
            let Some(producer) = definitions.get(operand).and_then(|def| def.producer) else {
                continue;
            };
            if !asynchronous.contains(&producer) {
                continue;
            }
            let awaited = completions
                .iter()
                .any(|(token, op)| *op == producer && entry.op.awaits.contains(token));
            if !awaited {
                out.push(at(
                    CheckClass::AsyncDependencyCompleteness,
                    entry.op.id,
                    RefusalKind::MissingDependencyToken {
                        producer,
                        value: *operand,
                    },
                ));
            }
        }
    }

    for (region, group) in group_by_region(entries) {
        let Some(first) = group.first() else {
            continue;
        };
        let mut reachable: BTreeSet<TokenId> = first.region.result_tokens.clone();
        loop {
            let mut grew = false;
            for entry in &group {
                let Some(token) = entry.op.completion else {
                    continue;
                };
                if !reachable.contains(&token) {
                    continue;
                }
                for awaited in &entry.op.awaits {
                    if reachable.insert(*awaited) {
                        grew = true;
                    }
                }
            }
            if !grew {
                break;
            }
        }
        for entry in &group {
            let Some(token) = entry.op.completion else {
                continue;
            };
            if !reachable.contains(&token) {
                out.push(Refusal::at(
                    CheckClass::AsyncDependencyCompleteness,
                    Location::Region(region),
                    RefusalKind::UnreachableCompletion { token },
                ));
            }
        }
    }
}

// ---- registered semantics -------------------------------------------------------------------------

pub(crate) fn check_registered_semantics(
    module: &Module,
    entries: &[WalkEntry<'_>],
    context: &VerificationContext<'_>,
    out: &mut Vec<Refusal>,
) {
    check_state_encoding_registration(module, entries, context, out);
    for entry in entries {
        if let Err(refusal) = context.registry().resolve_operation(&entry.op.semantics) {
            out.push(Refusal::at(
                refusal.class(),
                Location::Op(entry.op.id),
                refusal.kind().clone(),
            ));
        }
        let OperationPayload::High(payload) = &entry.op.payload else {
            continue;
        };
        if let Some(custom) = &payload.custom_backend
            && let Err(refusal) = context.registry().resolve_custom_family(
                custom.operation.id(),
                CustomFamily::BackendOperation,
                Location::Op(entry.op.id),
            )
        {
            out.push(refusal);
        }
        match &payload.spec {
            Some(HighSemanticSpec::PositionEncoding(layered)) => {
                if let PositionEncodingSpec::Custom(id) = &layered.encoding
                    && let Err(refusal) = context.registry().resolve_custom_family(
                        id.id(),
                        CustomFamily::PositionEncoding,
                        Location::Op(entry.op.id),
                    )
                {
                    out.push(refusal);
                }
            }
            Some(HighSemanticSpec::AttentionMemory(AttentionMemorySpec::Custom(id))) => {
                if let Err(refusal) = context.registry().resolve_custom_family(
                    id.id(),
                    CustomFamily::AttentionMemory,
                    Location::Op(entry.op.id),
                ) {
                    out.push(refusal);
                }
            }
            // Written out rather than left to a wildcard. `HighSemanticSpec` is closed exactly so
            // that a ninth kind of model semantics carrying a `Custom` identity stops this file
            // compiling instead of skipping invariant 76's gate in silence. The identities these
            // arms carry are not `Custom` families; they are plain registry references, and
            // `check_specification_references` resolves every one of them.
            Some(HighSemanticSpec::AttentionMemory(
                AttentionMemorySpec::DenseKv(_)
                | AttentionMemorySpec::LatentCompressed(_)
                | AttentionMemorySpec::IndexedSparse(_)
                | AttentionMemorySpec::Compressive(_),
            ))
            | Some(HighSemanticSpec::LinearRecurrentAttention(_))
            | Some(HighSemanticSpec::GatedDeltaNet(_))
            | Some(HighSemanticSpec::CrossAttention(_))
            | Some(HighSemanticSpec::MoERouting(_))
            | Some(HighSemanticSpec::MultimodalSequenceAssembly(_))
            | Some(HighSemanticSpec::OutputTransforms(_))
            | None => {}
            // `AttentionMemorySpec` is `#[non_exhaustive]` and this arm exists only for that
            // reason. Closing it is a cross-crate change: `tenta-plan`'s encoder matches it with a
            // required wildcard (crates/plan/src/fingerprint.rs:432), which would become an
            // unreachable pattern the moment the enum closed. Routed, not silently left.
            Some(HighSemanticSpec::AttentionMemory(_)) => {}
        }
    }
}

/// Every state-encoding identity the module names, resolved as a `StateEncoding` `Custom`.
///
/// Invariant 76 is about all four families, and the state one used to be the family nobody asked
/// the registry about. The representation check compares encodings with each other — a declaration
/// against a contract, a transcode source against the current representation — and two identities
/// nobody registered compare equal just as well as two that are. An identity registered as a
/// position encoding compares equal to itself too. So both defects passed the gate: the check that
/// exists answers "is this the same encoding", and only this one answers "is this an encoding at
/// all".
///
/// Three sites, because those are the three ways an encoding enters the graph: the representation a
/// slot starts in, the encoding an access demands, and either end of a transcode. A transcode
/// target is its own site — it names an encoding the module never declared, which is exactly the
/// path an unregistered identity would take in.
fn check_state_encoding_registration(
    module: &Module,
    entries: &[WalkEntry<'_>],
    context: &VerificationContext<'_>,
    out: &mut Vec<Refusal>,
) {
    for representation in &module.state {
        resolve_state_encoding(representation.encoding(), Location::Module, context, out);
    }
    for entry in entries {
        let Some(payload) = entry.op.payload.as_core() else {
            continue;
        };
        let at = || Location::Op(entry.op.id);
        match payload {
            CorePayload::StateAccess(contract) => {
                resolve_state_encoding(contract.required_encoding(), at(), context, out);
            }
            CorePayload::StateTranscode(transcode) => {
                resolve_state_encoding(&transcode.from().encoding, at(), context, out);
                resolve_state_encoding(&transcode.to().encoding, at(), context, out);
            }
            // Exhaustive, no wildcard: a Core category that carried a state encoding and defaulted
            // to "nothing to resolve here" would reopen exactly the gap this function closes.
            CorePayload::Tensor
            | CorePayload::ControlFlow(_)
            | CorePayload::Rng(_)
            | CorePayload::Collective(_)
            | CorePayload::Communication(_) => {}
        }
    }
}

fn resolve_state_encoding(
    encoding: &RegisteredSemanticId,
    at: Location,
    context: &VerificationContext<'_>,
    out: &mut Vec<Refusal>,
) {
    if let Err(refusal) =
        context
            .registry()
            .resolve_custom_family(encoding, CustomFamily::StateEncoding, at)
    {
        out.push(refusal);
    }
}

// ---- registry identities inside the typed specifications ---------------------------------------

/// Every registry identity a chapter 9.1 specification names.
///
/// The specifications are full of them — a router's score function, a recurrence's decay rule, a
/// state schema, an output transform — and until this existed every one was a value nobody looked
/// up. "An operation is a registered semantics resolved through a registry" was true of the
/// operation and false of everything the operation carried.
fn specification_references(spec: &HighSemanticSpec) -> Vec<&RegisteredSemanticId> {
    let mut ids: Vec<&RegisteredSemanticId> = Vec::new();
    match spec {
        HighSemanticSpec::PositionEncoding(_) => {}
        HighSemanticSpec::AttentionMemory(memory) => match memory {
            AttentionMemorySpec::DenseKv(_) | AttentionMemorySpec::Custom(_) => {}
            AttentionMemorySpec::LatentCompressed(latent) => {
                ids.push(&latent.projection);
                ids.push(&latent.state_schema.schema);
            }
            AttentionMemorySpec::IndexedSparse(indexed) => {
                ids.push(&indexed.index.builder);
                ids.push(&indexed.state_schema.schema);
            }
            AttentionMemorySpec::Compressive(compressive) => {
                ids.push(&compressive.compressor);
                ids.push(&compressive.state_schema.schema);
            }
            // `AttentionMemorySpec` stays `#[non_exhaustive]`, so this arm is required; it is the
            // one place in this file where a wildcard is unavoidable, and it is over a list whose
            // additions are memory *representations* rather than checks.
            _ => {}
        },
        HighSemanticSpec::LinearRecurrentAttention(linear) => {
            push_linear_recurrence(linear, &mut ids);
        }
        HighSemanticSpec::GatedDeltaNet(delta) => {
            push_linear_recurrence(&delta.linear_attention, &mut ids);
            ids.push(&delta.normalization.normalization);
            ids.push(&delta.update_rule.rule);
        }
        HighSemanticSpec::CrossAttention(cross) => {
            ids.push(&cross.source.schema);
            ids.push(&cross.projection.projection);
        }
        HighSemanticSpec::MoERouting(routing) => {
            ids.push(&routing.score.score);
            ids.push(&routing.normalization.normalization);
        }
        HighSemanticSpec::MultimodalSequenceAssembly(assembly) => {
            for modality in &assembly.modalities {
                ids.push(&modality.encoder);
            }
        }
        HighSemanticSpec::OutputTransforms(pipeline) => {
            for stage in &pipeline.stages {
                ids.push(&stage.transform);
            }
        }
    }
    ids
}

fn push_linear_recurrence<'spec>(
    linear: &'spec tenta_ir::LinearRecurrentAttentionSpec,
    ids: &mut Vec<&'spec RegisteredSemanticId>,
) {
    ids.push(&linear.recurrence.decay);
    ids.push(&linear.gating.gate);
    ids.push(&linear.state_layout.schema.schema);
    if let Some(convolution) = &linear.convolution {
        ids.push(&convolution.schema.schema);
    }
}

pub(crate) fn check_specification_references(
    entries: &[WalkEntry<'_>],
    context: &VerificationContext<'_>,
    out: &mut Vec<Refusal>,
) {
    for entry in entries {
        let mut ids: Vec<&RegisteredSemanticId> = Vec::new();
        match &entry.op.payload {
            OperationPayload::High(payload) => {
                if let Some(spec) = &payload.spec {
                    ids.extend(specification_references(spec));
                }
            }
            OperationPayload::Mid(decisions) => {
                if let Some(quantization) = &decisions.quantization {
                    ids.push(quantization);
                }
            }
            OperationPayload::Core(_) | OperationPayload::Target(_) => {}
        }
        for id in ids {
            if let Err(refusal) = context
                .registry()
                .resolve_referenced_semantics(id, Location::Op(entry.op.id))
            {
                out.push(refusal);
            }
        }
    }
}

// ---- the typed model semantics of chapter 9.1 --------------------------------------------------------

pub(crate) fn check_high_level_semantics(
    entries: &[WalkEntry<'_>],
    context: &VerificationContext<'_>,
    out: &mut Vec<Refusal>,
) {
    for entry in entries {
        let OperationPayload::High(payload) = &entry.op.payload else {
            continue;
        };
        if let Some(semantics) = semantics(entry.op, context)
            && !semantics.has_realization_for(context.target().backend())
        {
            out.push(at(
                CheckClass::DialectLegality,
                entry.op.id,
                RefusalKind::NoRealizationForTarget {
                    backend: context.target().backend().clone(),
                },
            ));
        }
        let Some(spec) = &payload.spec else {
            continue;
        };
        check_specification_fields(entry.op.id, spec, out);
        match spec {
            HighSemanticSpec::PositionEncoding(layered) => {
                if let PositionEncodingSpec::MultiAxisRotary(multi) = &layered.encoding {
                    check_position_sections(entry.op.id, multi, out);
                }
            }
            HighSemanticSpec::AttentionMemory(_) => {}
            HighSemanticSpec::LinearRecurrentAttention(linear) => {
                if linear.chunk_equivalence.is_none() {
                    out.push(at(
                        CheckClass::DialectLegality,
                        entry.op.id,
                        RefusalKind::LinearRecurrentWithoutChunkEquivalence,
                    ));
                }
            }
            HighSemanticSpec::GatedDeltaNet(delta) => {
                if delta.linear_attention.chunk_equivalence.is_none() {
                    out.push(at(
                        CheckClass::DialectLegality,
                        entry.op.id,
                        RefusalKind::LinearRecurrentWithoutChunkEquivalence,
                    ));
                }
            }
            HighSemanticSpec::CrossAttention(cross) => {
                if cross.source.version.is_none() {
                    out.push(at(
                        CheckClass::DialectLegality,
                        entry.op.id,
                        RefusalKind::CrossAttentionEncoderStateUnversioned,
                    ));
                }
                if cross.cache == tenta_ir::CrossAttentionCachePolicy::CacheProjections
                    && !entry.op.effects.writes_state()
                {
                    out.push(at(
                        CheckClass::DialectLegality,
                        entry.op.id,
                        RefusalKind::CrossAttentionCacheWithoutStateWrite,
                    ));
                }
            }
            HighSemanticSpec::MoERouting(routing) => {
                if routing.tie_break.is_none() {
                    out.push(at(
                        CheckClass::DialectLegality,
                        entry.op.id,
                        RefusalKind::MoERoutingWithoutTieBreak,
                    ));
                }
                if routing.overflow.is_none() {
                    out.push(at(
                        CheckClass::DialectLegality,
                        entry.op.id,
                        RefusalKind::MoERoutingWithoutOverflowPolicy,
                    ));
                }
            }
            HighSemanticSpec::MultimodalSequenceAssembly(assembly) => {
                if assembly.placeholders.len() != assembly.modalities.len() {
                    out.push(at(
                        CheckClass::DialectLegality,
                        entry.op.id,
                        RefusalKind::MultimodalPlaceholderMismatch {
                            modalities: assembly.modalities.len(),
                            placeholders: assembly.placeholders.len(),
                        },
                    ));
                }
                let declared: BTreeSet<_> = assembly
                    .modalities
                    .iter()
                    .map(|contract| contract.modality.clone())
                    .collect();
                for placeholder in &assembly.placeholders {
                    if !declared.contains(&placeholder.modality) {
                        out.push(at(
                            CheckClass::DialectLegality,
                            entry.op.id,
                            RefusalKind::MultimodalPlaceholderUnknownModality {
                                modality: placeholder.modality.clone(),
                            },
                        ));
                    }
                }
            }
            HighSemanticSpec::OutputTransforms(pipeline) => {
                check_output_pipeline(entry.op.id, pipeline, out);
            }
        }
    }
}

// ---- the numbers inside chapter 9.1's specifications -------------------------------------------

/// A specification field whose value cannot describe anything, refused where it is used.
///
/// The types whose fields are private validate themselves in their constructor, and an invalid one
/// cannot be built at all — `RotaryPositionSpec`, `PartialRotaryFraction`, `PositionSection`,
/// `PatchLayoutSpec`, `ExpertSelectionSpec` and `ShardingSpec` are all of that shape. The fields
/// below are `pub`, so the value arrives already built and the gate is the only thing that can
/// refuse it.
fn malformed(op: OpId, defect: SpecificationDefect, out: &mut Vec<Refusal>) {
    out.push(at(
        CheckClass::DialectLegality,
        op,
        RefusalKind::MalformedSpecification { defect },
    ));
}

/// A declared version beside an identity that already carries one is two places holding one
/// number. This is the check that makes them one.
fn check_reference_version(
    op: OpId,
    id: &RegisteredSemanticId,
    declared: SemanticVersion,
    out: &mut Vec<Refusal>,
) {
    if id.version() != declared {
        malformed(
            op,
            SpecificationDefect::ReferenceVersionDisagreesWithIdentity,
            out,
        );
    }
}

fn check_state_schema_ref(op: OpId, schema: &StateSchemaRef, out: &mut Vec<Refusal>) {
    check_reference_version(op, &schema.schema, schema.version, out);
}

fn check_attention_window(op: OpId, window: AttentionWindow, out: &mut Vec<Refusal>) {
    // Not a `match`: `AttentionWindow` is `#[non_exhaustive]`, and a wildcard arm here would be a
    // silent default over somebody else's enum.
    if let AttentionWindow::Sliding { width } = window
        && width == 0
    {
        malformed(op, SpecificationDefect::ZeroAttentionWindow, out);
    }
}

fn check_attention_memory_fields(op: OpId, memory: &AttentionMemorySpec, out: &mut Vec<Refusal>) {
    match memory {
        AttentionMemorySpec::DenseKv(dense) => {
            if dense.query_heads == 0 || dense.kv_heads == 0 {
                malformed(op, SpecificationDefect::ZeroAttentionHeadCount, out);
            } else if dense.query_heads % dense.kv_heads != 0 {
                malformed(
                    op,
                    SpecificationDefect::QueryHeadsNotGroupedOverKvHeads,
                    out,
                );
            }
            if dense.head_dim == 0 {
                malformed(op, SpecificationDefect::ZeroHeadDimension, out);
            }
            check_attention_window(op, dense.window, out);
        }
        AttentionMemorySpec::LatentCompressed(latent) => {
            if latent.latent_dim == 0 {
                malformed(op, SpecificationDefect::ZeroLatentDimension, out);
            }
            check_state_schema_ref(op, &latent.state_schema, out);
        }
        AttentionMemorySpec::IndexedSparse(indexed) => {
            if indexed.top_k == 0 {
                malformed(op, SpecificationDefect::ZeroTopK, out);
            }
            check_reference_version(op, &indexed.index.builder, indexed.index.version, out);
            check_state_schema_ref(op, &indexed.state_schema, out);
        }
        AttentionMemorySpec::Compressive(compressive) => {
            check_attention_window(op, compressive.window, out);
            check_state_schema_ref(op, &compressive.state_schema, out);
        }
        AttentionMemorySpec::Custom(_) => {}
        // Required: `AttentionMemorySpec` is `#[non_exhaustive]`. Closing it is a cross-crate
        // change — see the note in `check_registered_semantics`.
        _ => {}
    }
}

fn check_linear_recurrence_fields(
    op: OpId,
    linear: &LinearRecurrentAttentionSpec,
    out: &mut Vec<Refusal>,
) {
    if linear.recurrence.state_dim == 0 {
        malformed(op, SpecificationDefect::ZeroRecurrentStateDimension, out);
    }
    if linear.state_layout.rows == 0 || linear.state_layout.columns == 0 {
        malformed(op, SpecificationDefect::ZeroRecurrentStateExtent, out);
    }
    check_state_schema_ref(op, &linear.state_layout.schema, out);
    if let Some(convolution) = &linear.convolution {
        if convolution.kernel_width == 0 {
            malformed(op, SpecificationDefect::ZeroConvolutionKernelWidth, out);
        }
        if convolution.channels == 0 {
            malformed(op, SpecificationDefect::ZeroConvolutionChannels, out);
        }
        check_state_schema_ref(op, &convolution.schema, out);
    }
}

fn check_yarn_fields(op: OpId, yarn: &YarnPositionSpec, out: &mut Vec<Refusal>) {
    if !yarn.factor.is_finite() || yarn.factor <= 0.0 || !yarn.attention_factor.is_finite() {
        malformed(op, SpecificationDefect::NonPositiveYarnFactor, out);
    }
    if !yarn.beta_fast.is_finite()
        || !yarn.beta_slow.is_finite()
        || yarn.beta_fast <= yarn.beta_slow
    {
        malformed(op, SpecificationDefect::MalformedYarnRamp, out);
    }
}

fn check_position_encoding_fields(
    op: OpId,
    encoding: &PositionEncodingSpec,
    out: &mut Vec<Refusal>,
) {
    match encoding {
        // `RotaryPositionSpec` and `PartialRotaryFraction` keep their fields private behind a
        // validating constructor, so there is no invalid one to find here.
        PositionEncodingSpec::Rotary(_)
        | PositionEncodingSpec::PartialRotary(_)
        | PositionEncodingSpec::None
        | PositionEncodingSpec::Custom(_) => {}
        // The names of the sections and the axis mapping are `check_position_sections`'. The
        // relation between the section widths and the rotary dimension is deliberately NOT checked
        // here: chapter 9.1 does not write it down, and the two conventions in use (widths over
        // coordinates and widths over frequency pairs) differ by a factor of two, so a rule
        // invented here would refuse half the real models. Recorded in evidence as an open
        // relation that needs an architecture sentence before it can be a check.
        PositionEncodingSpec::MultiAxisRotary(_) => {}
        PositionEncodingSpec::Yarn(yarn) => check_yarn_fields(op, yarn, out),
        PositionEncodingSpec::Relative(relative) => {
            if relative.buckets == 0 {
                malformed(op, SpecificationDefect::ZeroRelativePositionBuckets, out);
            }
            if relative.max_distance == 0 {
                malformed(
                    op,
                    SpecificationDefect::ZeroRelativePositionMaxDistance,
                    out,
                );
            }
        }
        // Required: `PositionEncodingSpec` is `#[non_exhaustive]`.
        _ => {}
    }
}

/// Every number a chapter 9.1 specification carries that nothing else validates.
///
/// The card's own mitigation says a typed field either gets a rejection case or does not enter the
/// card. This is where the fields that were carried and unchecked get theirs.
fn check_specification_fields(op: OpId, spec: &HighSemanticSpec, out: &mut Vec<Refusal>) {
    match spec {
        HighSemanticSpec::PositionEncoding(layered) => {
            check_position_encoding_fields(op, &layered.encoding, out);
        }
        HighSemanticSpec::AttentionMemory(memory) => check_attention_memory_fields(op, memory, out),
        HighSemanticSpec::LinearRecurrentAttention(linear) => {
            check_linear_recurrence_fields(op, linear, out);
        }
        HighSemanticSpec::GatedDeltaNet(delta) => {
            check_linear_recurrence_fields(op, &delta.linear_attention, out);
        }
        // Every field of `CrossAttentionSpec` is either a registry identity resolved by
        // `check_specification_references` or a closed enum with no invalid value.
        HighSemanticSpec::CrossAttention(_) => {}
        HighSemanticSpec::MoERouting(routing) => {
            if let ExpertCapacityPolicy::Factor {
                numerator,
                denominator,
            } = routing.capacity
                && (numerator == 0 || denominator == 0)
            {
                malformed(op, SpecificationDefect::ExpertCapacityFactorOutOfRange, out);
            }
        }
        HighSemanticSpec::MultimodalSequenceAssembly(assembly) => {
            if let Some(merge) = assembly.spatial_merge
                && merge.factor == 0
            {
                malformed(op, SpecificationDefect::ZeroSpatialMergeFactor, out);
            }
            if let Some(temporal) = &assembly.temporal_mapping
                && temporal.stride == 0
            {
                malformed(op, SpecificationDefect::ZeroTemporalStride, out);
            }
        }
        // The stages and their order are `check_output_pipeline`'s.
        HighSemanticSpec::OutputTransforms(_) => {}
    }
}

fn check_position_sections(
    op: OpId,
    multi: &tenta_ir::MultiAxisRotaryPositionSpec,
    out: &mut Vec<Refusal>,
) {
    let mut declared: BTreeSet<tenta_quant::SemanticName> = BTreeSet::new();
    for section in &multi.sections {
        if !declared.insert(section.name().clone()) {
            out.push(at(
                CheckClass::DialectLegality,
                op,
                RefusalKind::PositionSectionMismatch {
                    defect: PositionSectionDefect::DuplicateSection(section.name().clone()),
                },
            ));
        }
    }
    let mut mapped: BTreeSet<tenta_quant::SemanticName> = BTreeSet::new();
    for section in multi.axis_mapping.entries().values() {
        mapped.insert(section.clone());
        if !declared.contains(section) {
            out.push(at(
                CheckClass::DialectLegality,
                op,
                RefusalKind::PositionSectionMismatch {
                    defect: PositionSectionDefect::UnknownSection(section.clone()),
                },
            ));
        }
    }
    for section in declared.difference(&mapped) {
        out.push(at(
            CheckClass::DialectLegality,
            op,
            RefusalKind::PositionSectionMismatch {
                defect: PositionSectionDefect::UnmappedSection(section.clone()),
            },
        ));
    }
}

fn check_output_pipeline(
    op: OpId,
    pipeline: &tenta_ir::ModelOutputTransformPipeline,
    out: &mut Vec<Refusal>,
) {
    let Some(version) = pipeline.ordering_version else {
        out.push(at(
            CheckClass::DialectLegality,
            op,
            RefusalKind::OutputPipelineWithoutOrderingVersion,
        ));
        return;
    };
    let Some(order) = version.canonical_order() else {
        out.push(at(
            CheckClass::DialectLegality,
            op,
            RefusalKind::UnknownOutputOrderingVersion { version },
        ));
        return;
    };
    let position = |kind| order.iter().position(|candidate| *candidate == kind);
    let mut previous: Option<usize> = None;
    let found: Vec<_> = pipeline.stages.iter().map(|stage| stage.kind).collect();
    for stage in &found {
        let Some(index) = position(*stage) else {
            continue;
        };
        if previous.is_some_and(|last| index < last) {
            out.push(at(
                CheckClass::DialectLegality,
                op,
                RefusalKind::OutputPipelineOrderMismatch {
                    expected: order.to_vec(),
                    found: found.clone(),
                },
            ));
            return;
        }
        previous = Some(index);
    }
}

// ---- Mid IR decisions -----------------------------------------------------------------------------

pub(crate) fn check_mid_decisions(
    entries: &[WalkEntry<'_>],
    context: &VerificationContext<'_>,
    out: &mut Vec<Refusal>,
) {
    for entry in entries {
        let OperationPayload::Mid(decisions) = &entry.op.payload else {
            continue;
        };
        if decisions.materialization == Materialization::Recompute {
            let obstacle = if entry.op.effects.consumes_rng() {
                Some(RecomputeObstacle::ConsumesRng)
            } else if entry.op.effects.writes_state() {
                Some(RecomputeObstacle::WritesState)
            } else if entry.op.effects.may_fail() {
                Some(RecomputeObstacle::MayFail)
            } else {
                None
            };
            if let Some(obstacle) = obstacle {
                out.push(at(
                    CheckClass::EffectsAndAliasing,
                    entry.op.id,
                    RefusalKind::IllegalRecompute { obstacle },
                ));
            }
        }
        if decisions.fusion == FusionBoundary::Fusable && entry.op.effects.communicates() {
            out.push(at(
                CheckClass::EffectsAndAliasing,
                entry.op.id,
                RefusalKind::IllegalFusionAcrossCommunication,
            ));
        }
        if let Some(hint) = decisions.placement
            && hint.device != context.target().device()
        {
            out.push(at(
                CheckClass::DialectLegality,
                entry.op.id,
                RefusalKind::PlacementOutsideTargetProfile {
                    expected: context.target().device(),
                    found: hint.device,
                },
            ));
        }
    }
}

// ---- schedulable regions (chapter 9.3) ----------------------------------------------------------

/// What makes an operation unschedulable, or `None` when nothing does.
fn scheduling_obstacle(effects: &EffectSet) -> Option<SchedulingObstacle> {
    if effects.communicates() {
        Some(SchedulingObstacle::Communicates)
    } else if effects.may_fail() {
        Some(SchedulingObstacle::MayFail)
    } else {
        None
    }
}

/// Chapter 9.3's schedulable regions.
///
/// A region a scheduler may place as a whole is a region whose placement changes nothing
/// observable outside it. Communication is a rendezvous with a peer and moving one side of it
/// moves a deadlock; a failure inside a freely placed region is a failure whose order against the
/// rest of the graph nobody decided. Both are refused, for the declaring operation itself and for
/// everything in the regions it encloses.
///
/// The decision belongs to the Mid level. An operation at another level claiming one is refused as
/// a decision taken where it is not made.
pub(crate) fn check_schedulable_regions(entries: &[WalkEntry<'_>], out: &mut Vec<Refusal>) {
    let mut declared: BTreeMap<RegionId, OpId> = BTreeMap::new();
    for entry in entries {
        if entry.op.scheduling != RegionScheduling::SchedulableRegion {
            continue;
        }
        let level = entry.op.payload.level();
        if level != DialectLevel::Mid {
            out.push(at(
                CheckClass::DialectLegality,
                entry.op.id,
                RefusalKind::SchedulingDecisionOutsideMid { level },
            ));
            continue;
        }
        if let Some(obstacle) = scheduling_obstacle(&entry.op.effects) {
            out.push(at(
                CheckClass::EffectsAndAliasing,
                entry.op.id,
                RefusalKind::IllegalSchedulableRegion {
                    obstacle,
                    op: entry.op.id,
                },
            ));
        }
        for region in &entry.op.regions {
            declared.insert(region.id, entry.op.id);
        }
    }
    if declared.is_empty() {
        return;
    }
    for entry in entries {
        let Some(owner) = entry
            .enclosing
            .iter()
            .find_map(|region| declared.get(region))
        else {
            continue;
        };
        if let Some(obstacle) = scheduling_obstacle(&entry.op.effects) {
            out.push(at(
                CheckClass::EffectsAndAliasing,
                *owner,
                RefusalKind::IllegalSchedulableRegion {
                    obstacle,
                    op: entry.op.id,
                },
            ));
        }
    }
}

// ---- semantic preservation across a lowering ---------------------------------------------------------

pub(crate) fn check_semantic_preservation(
    source_entries: &[WalkEntry<'_>],
    lowered_entries: &[WalkEntry<'_>],
    witness: &LoweringWitness,
    out: &mut Vec<Refusal>,
) {
    let lowered: BTreeMap<OpId, &Op> = lowered_entries
        .iter()
        .map(|entry| (entry.op.id, entry.op))
        .collect();

    for step in witness.steps() {
        for result in &step.results {
            if !lowered.contains_key(result) {
                out.push(Refusal::at(
                    CheckClass::SemanticPreservation,
                    Location::Op(*result),
                    RefusalKind::LoweringWitnessUnknownOp { op: *result },
                ));
            }
        }
    }

    for entry in source_entries {
        let Some(step) = witness.step(entry.op.id) else {
            out.push(at(
                CheckClass::SemanticPreservation,
                entry.op.id,
                RefusalKind::LoweringWitnessIncomplete {
                    source: entry.op.id,
                },
            ));
            continue;
        };
        let mut produced = tenta_ir::EffectSet::pure();
        for result in &step.results {
            if let Some(op) = lowered.get(result) {
                produced = produced.union(&op.effects);
            }
        }
        for missing in entry.op.effects.effects_missing_from(&produced) {
            if !comparable_across_a_lowering(&missing) {
                continue;
            }
            out.push(at(
                CheckClass::SemanticPreservation,
                entry.op.id,
                RefusalKind::LoweringDroppedEffect {
                    source: entry.op.id,
                    missing,
                },
            ));
        }
        // The other direction. "Each pass preserves the declared semantics" is a two-sided
        // statement, and the side that adds is the dangerous one: a pass that gains a state write,
        // a draw of randomness, a communication or a way to fail has changed what the graph does,
        // and until this existed it was accepted in silence.
        for added in produced.effects_missing_from(&entry.op.effects) {
            if !comparable_across_a_lowering(&added) {
                continue;
            }
            out.push(at(
                CheckClass::SemanticPreservation,
                entry.op.id,
                RefusalKind::LoweringAddedEffect {
                    source: entry.op.id,
                    added,
                },
            ));
        }
        check_indexed_sparse_lowering(entry.op, step, &lowered, out);
    }
}

/// Whether one entry of an effect difference means anything across a lowering boundary.
///
/// SSA value identities are internal to a module and are renumbered by any lowering worth the
/// name, so a read or write of a value is not comparable across the boundary. Everything a plan
/// can observe from outside — state, randomness, communication, allocation, fallibility — is.
///
/// One function, used for both directions, so the exemption cannot be widened on one side only.
fn comparable_across_a_lowering(difference: &tenta_ir::MissingEffect) -> bool {
    !matches!(
        difference,
        tenta_ir::MissingEffect::Read(ResourceRef::Value(_))
            | tenta_ir::MissingEffect::Write(ResourceRef::Value(_))
    )
}

/// Chapter 9.1: `IndexedSparse` may not be lowered to plain dense attention without an explicit
/// plan transformation *and* a matching numeric contract.
///
/// The test is inverted from the obvious one. Asking "did a result become `DenseKv`" only fires for
/// a High-to-High rewrite, and the lowering the chapter is actually about is the one that leaves
/// the High dialect entirely — into Core, Mid or a target dialect, where no `AttentionMemorySpec`
/// survives to be recognized. So the question is the other way round: an `IndexedSparse` source is
/// only allowed to stop being indexed through an index materialization whose numeric contract
/// matches, and a result that still carries `IndexedSparse` is the one case that needs nothing.
fn check_indexed_sparse_lowering(
    source: &Op,
    step: &tenta_ir::LoweringStep,
    lowered: &BTreeMap<OpId, &Op>,
    out: &mut Vec<Refusal>,
) {
    let OperationPayload::High(payload) = &source.payload else {
        return;
    };
    let Some(HighSemanticSpec::AttentionMemory(AttentionMemorySpec::IndexedSparse(indexed))) =
        &payload.spec
    else {
        return;
    };
    let still_indexed = step.results.iter().any(|result| {
        lowered.get(result).is_some_and(|op| {
            let OperationPayload::High(payload) = &op.payload else {
                return false;
            };
            matches!(
                &payload.spec,
                Some(HighSemanticSpec::AttentionMemory(
                    AttentionMemorySpec::IndexedSparse(_)
                ))
            )
        })
    });
    if still_indexed {
        return;
    }
    match &step.transform {
        PlanTransform::IndexMaterialization { numeric_contract } => {
            if *numeric_contract != indexed.numeric_contract {
                out.push(at(
                    CheckClass::DialectLegality,
                    source.id,
                    RefusalKind::IndexedSparseLoweredToDense {
                        defect: IndexedSparseDefect::NumericContractChanged,
                    },
                ));
            }
        }
        PlanTransform::Decomposition
        | PlanTransform::LayoutChange
        | PlanTransform::QuantizationLowering => out.push(at(
            CheckClass::DialectLegality,
            source.id,
            RefusalKind::IndexedSparseLoweredToDense {
                defect: IndexedSparseDefect::NoPlanTransform,
            },
        )),
    }
}
