// =============================================================================
// File: generators.rs
// Description: The candidate generators of chapter 10's sixth and ninth boxes. They enumerate what
//              is legal and choose nothing.
// Example: generator.candidates(&regions)?
// =============================================================================

use crate::candidates::CostedCandidate;
use crate::error::{CompilerRefusal, CompilerResult};
use std::collections::{BTreeMap, BTreeSet};
use tenta_core_types::DeviceId;
use tenta_ir::{FusionBoundary, Materialization, ShardingSpec};
use tenta_plan::{
    CostUnits, PartitioningPlan, PipelineStage, PlacementPlan, PlanRegion, RegionCost,
    TransferEdge, TransferTopology,
};
use tenta_quant::RegisteredSemanticId;

/// One fusion, quantization, layout and sharding choice for a region.
///
/// The four are one candidate rather than four independent ones because they are not independent:
/// a layout that enables a fusion and a quantization that forbids it have to be considered together,
/// which is the same reason chapter 10 prices a region rather than an operator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptimizationCandidate {
    pub fusion: FusionBoundary,
    pub materialization: Materialization,
    /// The quantization the Mid level lowers to, when the candidate lowers one.
    pub quantization: Option<RegisteredSemanticId>,
    /// The sharding this candidate applies, when it shards.
    pub sharding: Option<ShardingSpec>,
    /// The whole-region cost, including the layout transform this candidate's layout implies.
    pub cost: RegionCost,
}

impl CostedCandidate for OptimizationCandidate {
    fn region_cost(&self) -> &RegionCost {
        &self.cost
    }
}

/// A quantization the architecture builder declares legal for these regions.
///
/// Declared rather than derived, for the same reason [`DeclaredPartitioning`] is: which format a
/// region may be lowered to is a property of the registry and of the model's error contract, and
/// choosing one on the compiler's own initiative is exactly the `if model == X` chapter 42 forbids.
/// What the stage owes chapter 10's sixth box is the *alternative*, and that is what this makes
/// expressible.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeclaredQuantization {
    semantics: RegisteredSemanticId,
    /// What lowering to this format saves in compute, in structural units. Not a measurement.
    compute_saving: u64,
}

impl DeclaredQuantization {
    #[must_use]
    pub const fn new(semantics: RegisteredSemanticId, compute_saving: u64) -> Self {
        Self {
            semantics,
            compute_saving,
        }
    }
}

/// Enumerates the fusion, quantization, layout and sharding alternatives of chapter 10's sixth box.
///
/// All four dimensions, because the box names all four and because two of them used to be fields
/// nothing wrote and nothing read: every construction site set `quantization` and `sharding` to
/// `None`, so the stage generated fusion and layout alternatives only while claiming four.
///
/// It always produces the two structural alternatives — fusable with no layout transform, and a
/// barrier that pays for one and computes less — and adds a quantization alternative and a sharding
/// alternative for each one the architecture builder declared legal. The chosen candidate's
/// quantization and sharding are applied by [`crate::passes::MidRegionPass::applying`], so a
/// candidate that wins is a decision that ends up in the Mid graph the verifier re-verifies.
#[derive(Clone, Debug)]
pub struct OptimizationCandidateGenerator {
    /// What the fusable region costs to compute, in structural units. Not a measurement.
    compute: u64,
    /// What drawing a barrier costs in layout transforms, in structural units.
    barrier_layout_transform: u64,
    /// What drawing a barrier saves in compute, in structural units.
    barrier_compute_saving: u64,
    quantization: Option<DeclaredQuantization>,
    sharding: Option<DeclaredPartitioning>,
}

impl OptimizationCandidateGenerator {
    #[must_use]
    pub const fn new(
        compute: u64,
        barrier_layout_transform: u64,
        barrier_compute_saving: u64,
    ) -> Self {
        Self {
            compute,
            barrier_layout_transform,
            barrier_compute_saving,
            quantization: None,
            sharding: None,
        }
    }

    #[must_use]
    pub fn with_quantization(mut self, declared: DeclaredQuantization) -> Self {
        self.quantization = Some(declared);
        self
    }

    #[must_use]
    pub const fn with_sharding(mut self, declared: DeclaredPartitioning) -> Self {
        self.sharding = Some(declared);
        self
    }

    /// The legal candidates. Never empty: the two structural alternatives always exist.
    #[must_use]
    pub fn candidates(&self) -> Vec<OptimizationCandidate> {
        let mut candidates = vec![
            OptimizationCandidate {
                fusion: FusionBoundary::Fusable,
                materialization: Materialization::Cache,
                quantization: None,
                sharding: None,
                cost: RegionCost {
                    layout_transform: CostUnits::ZERO,
                    ..RegionCost::of_compute(CostUnits::new(self.compute))
                },
            },
            OptimizationCandidate {
                fusion: FusionBoundary::Barrier,
                materialization: Materialization::Cache,
                quantization: None,
                sharding: None,
                cost: RegionCost {
                    layout_transform: CostUnits::new(self.barrier_layout_transform),
                    ..RegionCost::of_compute(CostUnits::new(
                        self.compute.saturating_sub(self.barrier_compute_saving),
                    ))
                },
            },
        ];
        if let Some(declared) = &self.quantization {
            candidates.push(OptimizationCandidate {
                fusion: FusionBoundary::Fusable,
                materialization: Materialization::Cache,
                quantization: Some(declared.semantics.clone()),
                sharding: None,
                cost: RegionCost {
                    layout_transform: CostUnits::ZERO,
                    ..RegionCost::of_compute(CostUnits::new(
                        self.compute.saturating_sub(declared.compute_saving),
                    ))
                },
            });
        }
        if let Some(declared) = &self.sharding {
            candidates.push(OptimizationCandidate {
                fusion: FusionBoundary::Fusable,
                materialization: Materialization::Cache,
                quantization: None,
                sharding: Some(declared.sharding),
                cost: RegionCost {
                    synchronization: CostUnits::new(declared.synchronization_cost),
                    ..RegionCost::of_compute(CostUnits::new(self.compute))
                },
            });
        }
        candidates
    }
}

/// One placement and partitioning of the whole plan, with the transfers it implies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlacementCandidate {
    placement: PlacementPlan,
    partitioning: PartitioningPlan,
    transfers: TransferTopology,
    cost: RegionCost,
}

impl PlacementCandidate {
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
}

impl CostedCandidate for PlacementCandidate {
    fn region_cost(&self) -> &RegionCost {
        &self.cost
    }
}

/// A partitioning the architecture builder declares to be legal for these regions.
///
/// The generator does not derive one. Which axis of which value may be split, and into how many
/// pieces, is a property of the graph and of the collective topology; deriving it is TF-P02-026's
/// heterogeneous partitioning, explicitly out of this card's scope. What is in scope is chapter
/// 10's ninth box, whose name has two halves — *placement and partition* candidate generation — so
/// when a partitioning is declared legal, the stage enumerates it as an alternative instead of
/// emitting `PartitioningPlan::unsharded()` for every candidate it builds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeclaredPartitioning {
    sharding: ShardingSpec,
    /// What the collective a shard boundary implies costs, in structural units. Not a measurement.
    synchronization_cost: u64,
}

impl DeclaredPartitioning {
    #[must_use]
    pub const fn new(sharding: ShardingSpec, synchronization_cost: u64) -> Self {
        Self {
            sharding,
            synchronization_cost,
        }
    }

    #[must_use]
    pub const fn sharding(&self) -> &ShardingSpec {
        &self.sharding
    }
}

/// Enumerates the legal placements and partitionings of a set of regions over a set of devices.
///
/// It produces one candidate per device — every region on that device, no transfers — and, when
/// there is more than one device and more than one region, one split candidate that pays for a
/// transfer. When a [`DeclaredPartitioning`] is legal for these regions it produces the split
/// candidate a second time, sharded, so two candidates of one stage differ **only** in their
/// partitioning: without that pair, `PlanChange::Partitioning` could never arise from a
/// compilation, only from a test writing one by hand.
///
/// The point is not the search strategy, which is TF-P02-020's: it is that the stage hands back a
/// *set*, that the losing members of the set are legal, and that the transfer a split implies and
/// the collective a shard implies are both priced rather than assumed free.
#[derive(Clone, Debug)]
pub struct PlacementCandidateGenerator {
    devices: Vec<DeviceId>,
    /// What one region costs to compute, per region, in structural units. Not a measurement.
    per_region_compute: u64,
    /// What one cross-device transfer costs, in structural units. Not a measurement.
    transfer_cost: u64,
    /// The partitioning alternative, when the architecture builder declared one legal.
    partitioning: Option<DeclaredPartitioning>,
}

impl PlacementCandidateGenerator {
    /// A generator that enumerates placements only, for a region set nobody declared shardable.
    #[must_use]
    pub const fn new(devices: Vec<DeviceId>, per_region_compute: u64, transfer_cost: u64) -> Self {
        Self {
            devices,
            per_region_compute,
            transfer_cost,
            partitioning: None,
        }
    }

    /// The same generator, with one declared partitioning alternative.
    #[must_use]
    pub const fn with_partitioning(mut self, declared: DeclaredPartitioning) -> Self {
        self.partitioning = Some(declared);
        self
    }

    /// The legal candidates for these regions.
    pub fn candidates(&self, regions: &[PlanRegion]) -> CompilerResult<Vec<PlacementCandidate>> {
        let stage = PipelineStage::PlacementAndPartitionCandidates;
        if regions.is_empty() || self.devices.is_empty() {
            return Err(CompilerRefusal::NoLegalCandidate { stage });
        }
        let compute = CostUnits::new(
            self.per_region_compute
                .checked_mul(regions.len() as u64)
                .ok_or(CompilerRefusal::NoLegalCandidate { stage })?,
        );
        let mut candidates = Vec::new();
        for device in &self.devices {
            let assignments: BTreeMap<_, _> = regions
                .iter()
                .map(|region| (region.id(), *device))
                .collect();
            candidates.push(PlacementCandidate {
                placement: PlacementPlan::new(assignments).map_err(CompilerRefusal::from)?,
                partitioning: PartitioningPlan::unsharded(),
                transfers: TransferTopology::none(),
                cost: RegionCost::of_compute(compute),
            });
        }
        if let (Some(first), Some(second), true) =
            (self.devices.first(), self.devices.get(1), regions.len() > 1)
        {
            let mut assignments = BTreeMap::new();
            let mut edges = BTreeSet::new();
            for (index, region) in regions.iter().enumerate() {
                let device = if index == 0 { *first } else { *second };
                assignments.insert(region.id(), device);
                if index == 1 {
                    edges.insert(TransferEdge {
                        region: region.id(),
                        from: *first,
                        to: *second,
                    });
                }
            }
            let placement = PlacementPlan::new(assignments).map_err(CompilerRefusal::from)?;
            let transfers = TransferTopology::new(edges).map_err(CompilerRefusal::from)?;
            let split_cost = RegionCost {
                device_transfer: CostUnits::new(self.transfer_cost),
                ..RegionCost::of_compute(compute)
            };
            candidates.push(PlacementCandidate {
                placement: placement.clone(),
                partitioning: PartitioningPlan::unsharded(),
                transfers: transfers.clone(),
                cost: split_cost,
            });
            // The partitioning half of the ninth box. Same placement, same transfers, same compute:
            // the only difference between this candidate and the one above is the partitioning and
            // what the collective it implies costs.
            if let Some(declared) = self.partitioning {
                let shards: BTreeMap<_, _> = regions
                    .iter()
                    .map(|region| (region.id(), declared.sharding))
                    .collect();
                candidates.push(PlacementCandidate {
                    placement,
                    partitioning: PartitioningPlan::new(shards),
                    transfers,
                    cost: RegionCost {
                        synchronization: CostUnits::new(declared.synchronization_cost),
                        ..split_cost
                    },
                });
            }
        }
        Ok(candidates)
    }
}
