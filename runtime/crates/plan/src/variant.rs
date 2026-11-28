// =============================================================================
// File: variant.rs
// Description: The shape of one reusable plan variant: its Mid IR regions, its placement, its
//              partitioning, its transfer topology and the batch composition running on it.
// Example: PlanVariant::new(..)?.identity()?
// =============================================================================

use crate::canonical::{CanonicalWriter, element_digest, schema};
use crate::constraint::StateRepresentationConstraint;
use crate::cost::RegionCost;
use crate::error::{PlanRefusal, PlanResult, VariantDefect};
use crate::fingerprint::{NumericalLineage, StatefulVariantFingerprint};
use crate::specialization::ShapeClassSpecialization;
use std::collections::{BTreeMap, BTreeSet};
use tenta_core_types::{ContentHash, DeviceId};
use tenta_device::state::StateLayoutClass;
use tenta_ir::{
    FusionBoundary, Materialization, OpId, RegionId, ShardingSpec, StateSlot, TargetDialect,
};
use tenta_quant::{ElementType, ExecutionMode, RegisteredSemanticId};
use tenta_tensor::ShapeClassCacheKey;

/// One schedulable region of the Mid IR.
///
/// Chapter 9.3 says the Mid level is where layouts, fusion boundaries and cache/recompute decisions
/// become explicit, and chapter 10 says the unit of optimization is the region. This is that unit:
/// a set of operations, the boundary drawn around them, and what happens to their values.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PlanRegion {
    id: RegionId,
    ops: BTreeSet<OpId>,
    fusion: FusionBoundary,
    materialization: Materialization,
}

impl PlanRegion {
    /// Builds a region, refusing an empty one. A region with no operation optimizes nothing and
    /// would still be charged a cost.
    pub fn new(
        id: RegionId,
        ops: BTreeSet<OpId>,
        fusion: FusionBoundary,
        materialization: Materialization,
    ) -> PlanResult<Self> {
        if ops.is_empty() {
            return Err(PlanRefusal::MalformedVariant {
                defect: VariantDefect::EmptyRegion,
            });
        }
        Ok(Self {
            id,
            ops,
            fusion,
            materialization,
        })
    }

    #[must_use]
    pub const fn id(&self) -> RegionId {
        self.id
    }

    #[must_use]
    pub const fn ops(&self) -> &BTreeSet<OpId> {
        &self.ops
    }

    #[must_use]
    pub const fn fusion(&self) -> FusionBoundary {
        self.fusion
    }

    #[must_use]
    pub const fn materialization(&self) -> Materialization {
        self.materialization
    }

    fn encode(&self, writer: &mut CanonicalWriter) -> PlanResult<()> {
        writer.u32(self.id.get()).count(self.ops.len());
        for op in &self.ops {
            writer.u32(op.get());
        }
        writer.tag(match self.fusion {
            FusionBoundary::Fusable => 1,
            FusionBoundary::Barrier => 2,
        });
        writer.tag(match self.materialization {
            Materialization::Cache => 1,
            Materialization::Recompute => 2,
        });
        Ok(())
    }
}

/// Which device each region runs on.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PlacementPlan {
    assignments: BTreeMap<RegionId, DeviceId>,
}

impl PlacementPlan {
    /// Builds a placement, refusing one that places nothing.
    pub fn new(assignments: BTreeMap<RegionId, DeviceId>) -> PlanResult<Self> {
        if assignments.is_empty() {
            return Err(PlanRefusal::MalformedVariant {
                defect: VariantDefect::PlacementIsEmpty,
            });
        }
        Ok(Self { assignments })
    }

    #[must_use]
    pub const fn assignments(&self) -> &BTreeMap<RegionId, DeviceId> {
        &self.assignments
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.count(self.assignments.len());
        for (region, device) in &self.assignments {
            writer.u32(region.get()).u64(device.get());
        }
    }
}

/// How each region is split.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct PartitioningPlan {
    shards: BTreeMap<RegionId, ShardingSpec>,
}

impl PartitioningPlan {
    /// A partitioning that splits nothing. Unlike a placement, this is a real answer: not every
    /// plan is sharded, and an empty map says so exactly.
    #[must_use]
    pub fn unsharded() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn new(shards: BTreeMap<RegionId, ShardingSpec>) -> Self {
        Self { shards }
    }

    #[must_use]
    pub const fn shards(&self) -> &BTreeMap<RegionId, ShardingSpec> {
        &self.shards
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.count(self.shards.len());
        for (region, sharding) in &self.shards {
            writer
                .u32(region.get())
                .u64(sharding.axis() as u64)
                .u32(sharding.shards());
        }
    }
}

/// One edge of the transfer topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TransferEdge {
    pub region: RegionId,
    pub from: DeviceId,
    pub to: DeviceId,
}

/// Which transfers a variant performs between devices.
///
/// It is part of the plan and not of the binding: chapter 22 lists a change of transfer topology
/// among the things that publish a new epoch, because a different set of edges is a different set of
/// events for the executor to wait on.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct TransferTopology {
    edges: BTreeSet<TransferEdge>,
}

impl TransferTopology {
    #[must_use]
    pub fn none() -> Self {
        Self::default()
    }

    /// Builds a topology, refusing an edge from a device to itself: that is not a transfer, and
    /// admitting it would let two topologies that move the same data differ in the plan identity.
    pub fn new(edges: BTreeSet<TransferEdge>) -> PlanResult<Self> {
        if edges.iter().any(|edge| edge.from == edge.to) {
            return Err(PlanRefusal::MalformedVariant {
                defect: VariantDefect::TransferFromDeviceToItself,
            });
        }
        Ok(Self { edges })
    }

    #[must_use]
    pub const fn edges(&self) -> &BTreeSet<TransferEdge> {
        &self.edges
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.count(self.edges.len());
        for edge in &self.edges {
            writer
                .u32(edge.region.get())
                .u64(edge.from.get())
                .u64(edge.to.get());
        }
    }
}

/// Which slots of a batch are occupied.
///
/// This is the *only* thing on this page that a change of does not republish the plan. It is here
/// so the classification function has both sides of the distinction in one place; the batch index
/// binding itself, with its leases and zeroization proofs, is TF-P02-017's.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BatchComposition {
    cardinality: u32,
    occupied: BTreeSet<u32>,
}

impl BatchComposition {
    /// Builds a composition, refusing an occupied index outside the batch.
    ///
    /// A slot index the batch does not have is not an empty batch and not a larger one: it is an
    /// active mask that names something the executor cannot address.
    pub fn new(cardinality: u32, occupied: BTreeSet<u32>) -> PlanResult<Self> {
        if cardinality == 0 {
            return Err(PlanRefusal::MalformedVariant {
                defect: VariantDefect::ZeroBatchCardinality,
            });
        }
        if occupied.iter().any(|index| *index >= cardinality) {
            return Err(PlanRefusal::MalformedVariant {
                defect: VariantDefect::OccupiedSlotOutsideBatch,
            });
        }
        Ok(Self {
            cardinality,
            occupied,
        })
    }

    #[must_use]
    pub const fn cardinality(&self) -> u32 {
        self.cardinality
    }

    #[must_use]
    pub const fn occupied(&self) -> &BTreeSet<u32> {
        &self.occupied
    }
}

/// Everything a caller supplies to build a variant.
///
/// A struct rather than fifteen positional arguments, because fifteen positional arguments of which
/// four are content hashes is a call site where two of them can be swapped silently.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanVariantDraft {
    pub fingerprint: StatefulVariantFingerprint,
    /// The hash of the verified High module the compilation started from.
    pub source_graph_hash: ContentHash,
    /// The hash of the target-dialect module the chosen lowering candidate produced. Chapter 10's
    /// box 8: two variants that lower the same Mid IR differently are two variants.
    pub lowered_graph_hash: ContentHash,
    /// Which target dialect family this variant is for.
    pub target: TargetDialect,
    /// Which execution mode it was planned under. A `Deterministic` plan and a `Fast` plan over one
    /// graph are two plans, and a cache that conflated them would answer a determinism request with
    /// a kernel that never promised one.
    pub execution_mode: ExecutionMode,
    /// The element type the shape class is specialized for. It is *in* the plan rather than beside
    /// it so that the shape-class cache key can be derived rather than asserted.
    pub element_type: ElementType,
    pub shape_class: ShapeClassSpecialization,
    pub batch_class: ShapeClassSpecialization,
    pub regions: Vec<PlanRegion>,
    pub region_costs: Vec<RegionCost>,
    /// What the kernel selection stage answered, per region. Chapter 10's box 10.
    pub selected_kernels: BTreeMap<RegionId, RegisteredSemanticId>,
    pub placement: PlacementPlan,
    pub partitioning: PartitioningPlan,
    pub transfers: TransferTopology,
}

/// One reusable plan variant.
///
/// Everything a scheduler may choose between lives here, and nothing a request contributes does.
/// A variant is what chapter 10's last box produces and what invariant 19 says the online scheduler
/// picks among rather than inventing.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanVariant {
    fingerprint: StatefulVariantFingerprint,
    numerical_fingerprint: ContentHash,
    source_graph_hash: ContentHash,
    lowered_graph_hash: ContentHash,
    target: TargetDialect,
    execution_mode: ExecutionMode,
    element_type: ElementType,
    shape_class: ShapeClassSpecialization,
    batch_class: ShapeClassSpecialization,
    regions: Vec<PlanRegion>,
    region_costs: Vec<RegionCost>,
    selected_kernels: BTreeMap<RegionId, RegisteredSemanticId>,
    placement: PlacementPlan,
    partitioning: PartitioningPlan,
    transfers: TransferTopology,
    constraints: BTreeMap<StateSlot, StateRepresentationConstraint>,
}

impl PlanVariant {
    /// Builds a variant from a draft, the lineage it was compiled along and its state constraints.
    ///
    /// Five things are compared here that nothing else in the system would compare:
    ///
    /// - the placement, the partitioning and the transfer topology against the regions the variant
    ///   actually has, so a region dispatched to a device the plan never chose is impossible;
    /// - the selected kernels against those same regions, in both directions, so neither a kernel
    ///   for a region that does not exist nor a region with no kernel survives;
    /// - the fingerprint's numerical lineage root and error contract against the lineage the
    ///   numerical fingerprint is taken from. They are set from the same value by
    ///   `StatefulVariantFingerprint::new`, so a mismatch means somebody assembled the two halves
    ///   separately — which is how a plan comes to carry a root from before a lossy transform and a
    ///   fingerprint from after it;
    /// - the region cost list against the region list;
    /// - the constraint map's keys against the slots the constraints name.
    pub fn new(
        draft: PlanVariantDraft,
        lineage: &NumericalLineage,
        constraints: BTreeMap<StateSlot, StateRepresentationConstraint>,
    ) -> PlanResult<Self> {
        let malformed = |defect| PlanRefusal::MalformedVariant { defect };
        if draft.regions.is_empty() {
            return Err(malformed(VariantDefect::NoRegion));
        }
        if draft.regions.len() != draft.region_costs.len() {
            return Err(malformed(VariantDefect::RegionCostCountMismatch));
        }
        let declared: BTreeSet<RegionId> = draft.regions.iter().map(PlanRegion::id).collect();
        if declared.len() != draft.regions.len() {
            return Err(malformed(VariantDefect::DuplicateRegionId));
        }
        for region in draft.placement.assignments().keys() {
            if !declared.contains(region) {
                return Err(malformed(VariantDefect::PlacementNamesUnknownRegion));
            }
        }
        for region in draft.partitioning.shards().keys() {
            if !declared.contains(region) {
                return Err(malformed(VariantDefect::PartitioningNamesUnknownRegion));
            }
        }
        for edge in draft.transfers.edges() {
            if !declared.contains(&edge.region) {
                return Err(malformed(VariantDefect::TransferNamesUnknownRegion));
            }
        }
        let selected: BTreeSet<RegionId> = draft.selected_kernels.keys().copied().collect();
        if selected != declared {
            return Err(PlanRefusal::SelectedKernelsDoNotCoverRegions);
        }
        for (slot, constraint) in &constraints {
            if constraint.slot() != *slot {
                return Err(malformed(VariantDefect::ConstraintSlotMismatch));
            }
        }
        if draft.fingerprint.numerical_lineage_root() != lineage.root()
            || draft.fingerprint.error_contract() != lineage.error_contract()
        {
            return Err(PlanRefusal::NumericalLineageMismatch);
        }
        Ok(Self {
            numerical_fingerprint: lineage.fingerprint()?,
            fingerprint: draft.fingerprint,
            source_graph_hash: draft.source_graph_hash,
            lowered_graph_hash: draft.lowered_graph_hash,
            target: draft.target,
            execution_mode: draft.execution_mode,
            element_type: draft.element_type,
            shape_class: draft.shape_class,
            batch_class: draft.batch_class,
            regions: draft.regions,
            region_costs: draft.region_costs,
            selected_kernels: draft.selected_kernels,
            placement: draft.placement,
            partitioning: draft.partitioning,
            transfers: draft.transfers,
            constraints,
        })
    }

    #[must_use]
    pub const fn fingerprint(&self) -> &StatefulVariantFingerprint {
        &self.fingerprint
    }

    /// The numerical fingerprint of the path that produced this variant. Two variants differing
    /// only in an admitted lossy transform differ here, because it is derived from the lineage.
    #[must_use]
    pub const fn numerical_fingerprint(&self) -> &ContentHash {
        &self.numerical_fingerprint
    }

    /// The hash of the verified source module this variant was compiled from.
    #[must_use]
    pub const fn source_graph_hash(&self) -> &ContentHash {
        &self.source_graph_hash
    }

    /// The hash of the target-dialect module the chosen lowering produced.
    #[must_use]
    pub const fn lowered_graph_hash(&self) -> &ContentHash {
        &self.lowered_graph_hash
    }

    #[must_use]
    pub const fn target(&self) -> TargetDialect {
        self.target
    }

    #[must_use]
    pub const fn execution_mode(&self) -> ExecutionMode {
        self.execution_mode
    }

    #[must_use]
    pub const fn element_type(&self) -> &ElementType {
        &self.element_type
    }

    #[must_use]
    pub const fn shape_class(&self) -> &ShapeClassSpecialization {
        &self.shape_class
    }

    #[must_use]
    pub const fn batch_class(&self) -> &ShapeClassSpecialization {
        &self.batch_class
    }

    /// The shape-class half of the cache key, derived from the same classification the identity is.
    #[must_use]
    pub fn shape_class_key(&self) -> ShapeClassCacheKey {
        self.shape_class.cache_key()
    }

    /// The batch-class half of the cache key.
    #[must_use]
    pub fn batch_class_key(&self) -> ShapeClassCacheKey {
        self.batch_class.cache_key()
    }

    #[must_use]
    pub fn regions(&self) -> &[PlanRegion] {
        &self.regions
    }

    #[must_use]
    pub fn region_costs(&self) -> &[RegionCost] {
        &self.region_costs
    }

    /// The kernel chosen for each region.
    #[must_use]
    pub const fn selected_kernels(&self) -> &BTreeMap<RegionId, RegisteredSemanticId> {
        &self.selected_kernels
    }

    #[must_use]
    pub const fn placement(&self) -> &PlacementPlan {
        &self.placement
    }

    #[must_use]
    pub const fn partitioning(&self) -> &PartitioningPlan {
        &self.partitioning
    }

    #[must_use]
    pub const fn transfers(&self) -> &TransferTopology {
        &self.transfers
    }

    /// The constraint for one slot, refusing a slot the variant never declared.
    ///
    /// There is no accessor for an exact requirement, because there is no field for one; and no
    /// accessor for the whole map, because every consumer so far asks about a slot it is holding.
    pub fn state_constraint(&self, slot: StateSlot) -> PlanResult<&StateRepresentationConstraint> {
        self.constraints
            .get(&slot)
            .ok_or(PlanRefusal::UndeclaredStateSlot { slot })
    }

    /// Every state layout class this variant's constraints admit, as one set.
    ///
    /// The union rather than the constraint map, because the caller this exists for —
    /// `Pipeline::finish`, resolving the layout vocabulary through the `VariantCatalog` before a
    /// plan is published — asks about the vocabulary and has no business reading the constraints.
    #[must_use]
    pub fn admitted_layout_classes(&self) -> BTreeSet<StateLayoutClass> {
        self.constraints
            .values()
            .flat_map(|constraint| constraint.allowed_layouts().iter().copied())
            .collect()
    }

    /// The identity of this variant, over everything a scheduler could choose differently.
    ///
    /// It folds in every output of chapter 10's boxes that a lookup must not conflate: the semantic
    /// fingerprint, the numerical fingerprint, the source graph, the shape and batch classes, the
    /// target dialect, the execution mode, the element type, the *lowered* graph, the regions, the
    /// selected kernels, the placement, the partitioning, the transfers and the state constraints.
    ///
    /// The lowered graph and the selected kernels are there because of a real defect: the first
    /// version of this hash saw neither, so two runs of the pipeline choosing different target
    /// lowering candidates produced two provably different target modules, one variant identity, and
    /// one cache entry in which the second silently replaced the first.
    pub fn identity(&self) -> PlanResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.digest(&self.fingerprint.identity()?);
        writer.digest(&self.numerical_fingerprint);
        writer.digest(&self.source_graph_hash);
        writer.digest(&self.lowered_graph_hash);
        writer.text(self.target.as_str());
        writer.tag(match self.execution_mode {
            ExecutionMode::Fast => 1,
            ExecutionMode::Deterministic => 2,
            ExecutionMode::Reference => 3,
        });
        writer.digest(&element_digest(&self.element_type)?);
        self.shape_class.encode(&mut writer);
        self.batch_class.encode(&mut writer);
        writer.count(self.regions.len());
        for region in &self.regions {
            region.encode(&mut writer)?;
        }
        writer.count(self.selected_kernels.len());
        for (region, kernel) in &self.selected_kernels {
            writer.u32(region.get());
            writer.text(kernel.namespace().as_str());
            writer.text(kernel.name().as_str());
            writer.u32(kernel.version().get());
            writer.digest(kernel.schema_hash());
        }
        self.placement.encode(&mut writer);
        self.partitioning.encode(&mut writer);
        self.transfers.encode(&mut writer);
        writer.count(self.constraints.len());
        for constraint in self.constraints.values() {
            constraint.encode(&mut writer)?;
        }
        Ok(writer.hash(schema("plan-variant", 1)?))
    }
}
