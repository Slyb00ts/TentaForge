// =============================================================================
// File: verify.rs
// Description: The gate. Three phases — bounds, structure, then everything else — and the verified
//              module only this file can build.
// Example: let verified = verify(&module, &context)?;
// =============================================================================

use crate::checks;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use tenta_ir::{
    CheckClass, GraphLimits, IrRegistry, Location, LoweringWitness, Module, OpId, Refusal,
    RefusalKind, RefusalSet, RegionId, TargetProfile, Value, ValueId, Verdict, WalkEntry,
};

/// Everything a verification is performed against.
///
/// A verification with no target profile would be a verification against nothing: chapter 9.6 asks
/// whether the capabilities an operation requires are *available*, and available has no meaning
/// without something to ask.
#[derive(Clone, Copy, Debug)]
pub struct VerificationContext<'context> {
    registry: &'context IrRegistry,
    target: &'context TargetProfile,
    limits: GraphLimits,
}

impl<'context> VerificationContext<'context> {
    #[must_use]
    pub const fn new(
        registry: &'context IrRegistry,
        target: &'context TargetProfile,
        limits: GraphLimits,
    ) -> Self {
        Self {
            registry,
            target,
            limits,
        }
    }

    #[must_use]
    pub const fn registry(&self) -> &'context IrRegistry {
        self.registry
    }

    #[must_use]
    pub const fn target(&self) -> &'context TargetProfile {
        self.target
    }

    #[must_use]
    pub const fn limits(&self) -> GraphLimits {
        self.limits
    }
}

/// A module that has been through the gate.
///
/// The fields are private and this crate is the only one that can write them, so there is no path
/// from a `Module` to a `VerifiedModule` that does not go through [`verify`] or
/// [`verify_lowering`]. That is invariant 16 expressed as a type: a backend takes this, and the
/// only way to hold one is to have been given one by the verifier.
///
/// It owns its module rather than borrowing it, so nothing can mutate the graph behind a
/// verification that has already been granted.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifiedModule {
    module: Module,
    verified_for: tenta_quant::BackendId,
    classes: &'static [CheckClass],
}

impl VerifiedModule {
    /// Takes the module out for a backend, refusing to hand it to one it was not verified for.
    ///
    /// There is no plain `module()` accessor on purpose. Two of the three things invariant 16 needs
    /// end to end are checks a caller has to remember — that the module was verified for *this*
    /// backend, and that every class of check actually ran — and a caller who has to remember is a
    /// caller who eventually will not. Making the accessor take the backend moves both into the one
    /// call every consumer has to make anyway.
    pub fn take(&self, backend: &tenta_quant::BackendId) -> Result<&Module, Refusal> {
        if self.verified_for != *backend {
            return Err(Refusal::at(
                CheckClass::RequiredCapabilities,
                Location::Module,
                RefusalKind::VerifiedForAnotherBackend {
                    verified_for: self.verified_for.clone(),
                    requested: backend.clone(),
                },
            ));
        }
        Ok(&self.module)
    }

    /// The module, for this crate's own re-verification of a lowering. Not public: see
    /// [`Self::take`].
    pub(crate) const fn module(&self) -> &Module {
        &self.module
    }

    /// Which backend's profile this module was verified against. A module verified for one backend
    /// is not verified for another: the capability check and the realization check both depend on
    /// it.
    #[must_use]
    pub const fn verified_for(&self) -> &tenta_quant::BackendId {
        &self.verified_for
    }

    /// The classes of check that were run. Every one of them, always: a partial verification would
    /// be a `VerifiedModule` that means less than it says.
    #[must_use]
    pub const fn classes(&self) -> &'static [CheckClass] {
        self.classes
    }
}

/// Where a value comes from and what is known about it.
#[derive(Clone, Debug)]
pub struct Definition<'module> {
    pub value: &'module Value,
    pub region: RegionId,
    /// `None` for a module input or a region argument.
    pub producer: Option<OpId>,
    /// The producer's position inside its region.
    pub order: Option<usize>,
    /// The shard count of the producing operation, when it declared one.
    pub shards: Option<u32>,
}

/// Every value the module defines, and where.
pub type Definitions<'module> = BTreeMap<ValueId, Definition<'module>>;

/// Verifies a module against a dialect, a registry and a target profile.
///
/// The verifier does not modify the graph. It takes a shared reference, and the module inside the
/// result is a clone; legalization is a separate operation whose result is verified again.
///
/// It reports **every** defect it finds, not the first. The one exception is deliberate and is what
/// chapter 9.6's first two bullets require of each other: if the structure is broken — a cycle, a
/// value defined twice, a use that nothing dominates — the type analysis does not run, because
/// there is no trustworthy answer to "what type is this operand" in a graph whose dataflow does not
/// hold. A graph with a cycle *and* a type error therefore reports the cycle alone, and a test
/// pins that.
pub fn verify(module: &Module, context: &VerificationContext<'_>) -> Verdict<VerifiedModule> {
    let entries = module.walk_bounded(context.limits())?;

    let definitions = collect_definitions(module, &entries);
    let mut structural = Vec::new();
    checks::check_ssa_and_dominance(module, &entries, &definitions, &mut structural);
    if let Some(refusals) = RefusalSet::new(structural) {
        return Err(refusals);
    }

    let mut refusals = Vec::new();
    checks::check_dialect_membership(module, &entries, context, &mut refusals);
    checks::check_types_shapes_layouts(&entries, &definitions, context, &mut refusals);
    checks::check_effects_and_aliasing(&entries, context, &mut refusals);
    checks::check_sharding_and_collectives(module, &entries, &definitions, &mut refusals);
    checks::check_capabilities(&entries, context, &mut refusals);
    checks::check_state_representation(module, &entries, &mut refusals);
    checks::check_numeric_contract(&entries, &mut refusals);
    checks::check_async_dependencies(&entries, &definitions, context, &mut refusals);
    checks::check_registered_semantics(module, &entries, context, &mut refusals);
    checks::check_specification_references(&entries, context, &mut refusals);
    checks::check_high_level_semantics(&entries, context, &mut refusals);
    checks::check_mid_decisions(&entries, context, &mut refusals);
    checks::check_schedulable_regions(&entries, &mut refusals);

    if let Some(refusals) = RefusalSet::new(refusals) {
        return Err(refusals);
    }
    Ok(VerifiedModule {
        module: module.clone(),
        verified_for: context.target().backend().clone(),
        classes: CheckClass::ALL,
    })
}

/// Verifies the result of a lowering, against the dialect it is now in *and* against the source it
/// came from.
///
/// Two things happen here and both are required by chapter 9.6. The resulting dialect is fully
/// verified — the same [`verify`] every module goes through, not a lighter version. And the pass's
/// own claim about what it did is checked against what it produced: an operation the witness does
/// not account for, and an effect the source declared that the result does not carry, are refusals.
///
/// The source is a [`VerifiedModule`], not a `Module`. Lowering something that was never verified
/// is therefore not expressible.
pub fn verify_lowering(
    source: &VerifiedModule,
    lowered: &Module,
    witness: &LoweringWitness,
    context: &VerificationContext<'_>,
) -> Verdict<VerifiedModule> {
    let mut refusals: Vec<Refusal> = Vec::new();
    let source_entries = source.module().walk_bounded(context.limits())?;
    // Both walks propagate. A bounded-walk failure on the lowered module is a structural refusal
    // about that module, and it is the whole answer: swallowing it and comparing the source
    // against an empty walk would report every non-value effect the source declares as dropped by
    // the pass, which is a fabricated reason standing in front of the true one.
    let lowered_entries = lowered.walk_bounded(context.limits())?;
    checks::check_semantic_preservation(&source_entries, &lowered_entries, witness, &mut refusals);

    // The resulting dialect is verified in full, with the same entry point every module goes
    // through. The two sets of refusals are merged, so a lowering that both dropped an effect and
    // produced an ill-typed result reports both.
    match verify(lowered, context) {
        Ok(verified) => match RefusalSet::new(refusals) {
            Some(set) => Err(set),
            None => Ok(verified),
        },
        Err(set) => {
            refusals.extend(set.iter().cloned());
            Err(RefusalSet::new(refusals).unwrap_or(set))
        }
    }
}

/// Collects every value the module defines.
fn collect_definitions<'module>(
    module: &'module Module,
    entries: &[WalkEntry<'module>],
) -> Definitions<'module> {
    let mut definitions: Definitions<'module> = BTreeMap::new();
    for value in &module.inputs {
        definitions.entry(value.id).or_insert(Definition {
            value,
            region: module.body.id,
            producer: None,
            order: None,
            shards: None,
        });
    }
    let mut seen_regions: BTreeSet<RegionId> = BTreeSet::new();
    for value in &module.body.arguments {
        definitions.entry(value.id).or_insert(Definition {
            value,
            region: module.body.id,
            producer: None,
            order: None,
            shards: None,
        });
    }
    seen_regions.insert(module.body.id);
    for entry in entries {
        if seen_regions.insert(entry.region.id) {
            for value in &entry.region.arguments {
                definitions.entry(value.id).or_insert(Definition {
                    value,
                    region: entry.region.id,
                    producer: None,
                    order: None,
                    shards: None,
                });
            }
        }
        for value in &entry.op.results {
            definitions.entry(value.id).or_insert(Definition {
                value,
                region: entry.region.id,
                producer: Some(entry.op.id),
                order: Some(entry.index),
                shards: entry.op.sharding.map(|sharding| sharding.shards()),
            });
        }
    }
    definitions
}

/// Every operation identity used more than once, in a deterministic order.
pub(crate) fn duplicate_operation_ids(entries: &[WalkEntry<'_>]) -> Vec<OpId> {
    let mut seen: BTreeSet<OpId> = BTreeSet::new();
    let mut duplicates: BTreeSet<OpId> = BTreeSet::new();
    for entry in entries {
        if !seen.insert(entry.op.id) {
            duplicates.insert(entry.op.id);
        }
    }
    duplicates.into_iter().collect()
}

/// Every region identity used more than once, in a deterministic order.
pub(crate) fn duplicate_region_ids(module: &Module, entries: &[WalkEntry<'_>]) -> Vec<RegionId> {
    let mut seen: BTreeSet<RegionId> = BTreeSet::new();
    let mut duplicates: BTreeSet<RegionId> = BTreeSet::new();
    seen.insert(module.body.id);
    for entry in entries {
        for region in &entry.op.regions {
            if !seen.insert(region.id) {
                duplicates.insert(region.id);
            }
        }
    }
    duplicates.into_iter().collect()
}

/// Every value defined more than once, in a deterministic order.
///
/// `collect_definitions` keeps the first, so this pass finds the rest separately rather than
/// letting a later definition silently replace an earlier one.
pub(crate) fn duplicate_definitions(entries: &[WalkEntry<'_>], module: &Module) -> Vec<ValueId> {
    let mut seen: BTreeSet<ValueId> = BTreeSet::new();
    let mut duplicates: BTreeSet<ValueId> = BTreeSet::new();
    let mut note = |id: ValueId, duplicates: &mut BTreeSet<ValueId>| {
        if !seen.insert(id) {
            duplicates.insert(id);
        }
    };
    for value in &module.inputs {
        note(value.id, &mut duplicates);
    }
    for value in &module.body.arguments {
        note(value.id, &mut duplicates);
    }
    let mut seen_regions: BTreeSet<RegionId> = BTreeSet::new();
    seen_regions.insert(module.body.id);
    for entry in entries {
        if seen_regions.insert(entry.region.id) {
            for value in &entry.region.arguments {
                note(value.id, &mut duplicates);
            }
        }
        for value in &entry.op.results {
            note(value.id, &mut duplicates);
        }
    }
    duplicates.into_iter().collect()
}

/// The operations of one region, in order, keyed by region.
pub(crate) fn group_by_region<'a, 'module>(
    entries: &'a [WalkEntry<'module>],
) -> BTreeMap<RegionId, Vec<&'a WalkEntry<'module>>> {
    let mut grouped: BTreeMap<RegionId, Vec<&'a WalkEntry<'module>>> = BTreeMap::new();
    for entry in entries {
        grouped.entry(entry.region.id).or_default().push(entry);
    }
    for group in grouped.values_mut() {
        group.sort_by_key(|entry| entry.index);
    }
    grouped
}

/// Which operations of a region are reachable from which, over operand and token edges.
///
/// Used for two things: finding cycles, and deciding whether two writes to one resource are
/// ordered relative to each other.
pub(crate) struct RegionDependencies {
    successors: BTreeMap<OpId, BTreeSet<OpId>>,
    members: BTreeSet<OpId>,
}

impl RegionDependencies {
    /// Builds the graph over `group`.
    ///
    /// `region` is `Some` to draw operand edges only where the producer's definition sits in that
    /// region — the per-region view the SSA check wants — and `None` to draw them wherever the
    /// producer is, which is the module-wide view the aliasing check wants. A sentinel region
    /// identity would have been a value a real module could collide with.
    pub(crate) fn build(
        group: &[&WalkEntry<'_>],
        definitions: &Definitions<'_>,
        region: Option<RegionId>,
    ) -> Self {
        let members: BTreeSet<OpId> = group.iter().map(|entry| entry.op.id).collect();
        let completions: BTreeMap<tenta_ir::TokenId, OpId> = group
            .iter()
            .filter_map(|entry| entry.op.completion.map(|token| (token, entry.op.id)))
            .collect();
        let mut successors: BTreeMap<OpId, BTreeSet<OpId>> = BTreeMap::new();
        for entry in group {
            for operand in &entry.op.operands {
                if let Some(definition) = definitions.get(operand)
                    && region.is_none_or(|region| definition.region == region)
                    && let Some(producer) = definition.producer
                    && producer != entry.op.id
                {
                    successors.entry(producer).or_default().insert(entry.op.id);
                }
            }
            for token in &entry.op.awaits {
                if let Some(producer) = completions.get(token)
                    && *producer != entry.op.id
                {
                    successors.entry(*producer).or_default().insert(entry.op.id);
                }
            }
        }
        Self {
            successors,
            members,
        }
    }

    /// The operations that a topological order cannot place, which are exactly the ones on a cycle
    /// and the ones downstream of one.
    pub(crate) fn cyclic_members(&self) -> Vec<OpId> {
        let mut in_degree: BTreeMap<OpId, usize> =
            self.members.iter().map(|op| (*op, 0usize)).collect();
        for consumers in self.successors.values() {
            for consumer in consumers {
                if let Some(degree) = in_degree.get_mut(consumer) {
                    *degree = degree.saturating_add(1);
                }
            }
        }
        let mut queue: VecDeque<OpId> = in_degree
            .iter()
            .filter(|(_, degree)| **degree == 0)
            .map(|(op, _)| *op)
            .collect();
        let mut placed: BTreeSet<OpId> = BTreeSet::new();
        while let Some(op) = queue.pop_front() {
            placed.insert(op);
            if let Some(consumers) = self.successors.get(&op) {
                for consumer in consumers {
                    if let Some(degree) = in_degree.get_mut(consumer) {
                        *degree = degree.saturating_sub(1);
                        if *degree == 0 {
                            queue.push_back(*consumer);
                        }
                    }
                }
            }
        }
        self.members
            .iter()
            .filter(|op| !placed.contains(op))
            .copied()
            .collect()
    }

    /// Whether `to` is reachable from `from`.
    pub(crate) fn reaches(&self, from: OpId, to: OpId) -> bool {
        let mut seen: BTreeSet<OpId> = BTreeSet::new();
        let mut queue: VecDeque<OpId> = VecDeque::new();
        queue.push_back(from);
        while let Some(op) = queue.pop_front() {
            if op == to && op != from {
                return true;
            }
            if !seen.insert(op) {
                continue;
            }
            if let Some(consumers) = self.successors.get(&op) {
                for consumer in consumers {
                    if *consumer == to {
                        return true;
                    }
                    queue.push_back(*consumer);
                }
            }
        }
        false
    }
}
