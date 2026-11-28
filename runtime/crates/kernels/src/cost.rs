// =============================================================================
// File: cost.rs
// Description: Chapter 13's thirteen cost components, the region account that folds them together
//              with the neighbourhood cost the compiler computed, and the projection down to the
//              six components a plan can carry.
// Example: KernelCostModel::uniform().evaluate(&estimate)?
// =============================================================================

//! Chapter 13 lists thirteen components. `tenta_plan::RegionCost` has six, five of which map, and
//! it is the only cost type that crosses the selection boundary. That is a real gap and it is
//! handled here in the open: [`CostComponent::plan_site`] is a total function saying, for each of
//! the thirteen, whether a plan can hold it, and [`RegionCostAccount`] keeps the whole thirteen
//! beside the projected six so nothing is quietly summed into a field it does not belong in.
//!
//! Every number here is a *structural* unit, the same ones `tenta-plan` deals in. Nothing here is a
//! measurement and nothing here is calibrated; the moment a weight is fitted to a measurement,
//! `ADR-0003` governs it and `tenta-autotune` is where that happens.

use crate::error::{KernelRefusal, KernelResult};
use std::fmt;
use tenta_plan::{CostUnits, RegionCost, RegionCostModel};

/// One of chapter 13's thirteen cost components.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum CostComponent {
    /// Arithmetic the region performs.
    Compute,
    /// Traffic to and from memory inside the region.
    Memory,
    /// Rewriting a value from one element type or layout into another.
    Conversion,
    /// Moving bytes that are not being transformed — staging, packing, device-to-device copies.
    Copy,
    /// Barriers and events the region's shape forces.
    Synchronization,
    /// Changing a state slot's encoding or phase (invariant 57's explicit edge).
    StateTranscode,
    /// Pulling a state block up a tier before the region, or pushing it down after.
    TierPrefetchWriteback,
    /// Reads and writes against a persistent tier, with their durability protocol.
    PersistentIo,
    /// Traffic that leaves the host.
    Network,
    /// Time the work spends queued behind other work on the same device.
    Queue,
    /// The traffic a cold cache turns into memory traffic.
    CacheMiss,
    /// Faulting a page in, or migrating one between spaces.
    PageMigration,
    /// The share of a compilation this execution pays for, once it is spread over the executions
    /// that will reuse the artifact.
    CompilationAmortization,
}

/// Where a component lands in a `tenta_plan::RegionCost`, when it lands anywhere.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum PlanCostSite {
    Compute,
    MemoryMovement,
    LayoutTransform,
    DeviceTransfer,
    Synchronization,
}

impl PlanCostSite {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::MemoryMovement => "memory-movement",
            Self::LayoutTransform => "layout-transform",
            Self::DeviceTransfer => "device-transfer",
            Self::Synchronization => "synchronization",
        }
    }
}

impl fmt::Display for PlanCostSite {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl CostComponent {
    pub const ALL: [Self; 13] = [
        Self::Compute,
        Self::Memory,
        Self::Conversion,
        Self::Copy,
        Self::Synchronization,
        Self::StateTranscode,
        Self::TierPrefetchWriteback,
        Self::PersistentIo,
        Self::Network,
        Self::Queue,
        Self::CacheMiss,
        Self::PageMigration,
        Self::CompilationAmortization,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Memory => "memory",
            Self::Conversion => "conversion",
            Self::Copy => "copy",
            Self::Synchronization => "synchronization",
            Self::StateTranscode => "state-transcode",
            Self::TierPrefetchWriteback => "tier-prefetch-writeback",
            Self::PersistentIo => "persistent-io",
            Self::Network => "network",
            Self::Queue => "queue",
            Self::CacheMiss => "cache-miss",
            Self::PageMigration => "page-migration",
            Self::CompilationAmortization => "compilation-amortization",
        }
    }

    /// Which field of a `tenta_plan::RegionCost` this component may be added to, or `None`.
    ///
    /// Total, with no wildcard arm: a fourteenth component added here is a compilation error until
    /// somebody decides where it goes. `None` is a decision too — it says the plan's six-field cost
    /// has no honest home for this quantity, so the projection does not invent one and the account
    /// keeps it.
    #[must_use]
    pub const fn plan_site(self) -> Option<PlanCostSite> {
        match self {
            Self::Compute => Some(PlanCostSite::Compute),
            Self::Memory => Some(PlanCostSite::MemoryMovement),
            Self::Conversion => Some(PlanCostSite::LayoutTransform),
            Self::Copy => Some(PlanCostSite::DeviceTransfer),
            Self::Synchronization => Some(PlanCostSite::Synchronization),
            Self::StateTranscode
            | Self::TierPrefetchWriteback
            | Self::PersistentIo
            | Self::Network
            | Self::Queue
            | Self::CacheMiss
            | Self::PageMigration
            | Self::CompilationAmortization => None,
        }
    }
}

impl fmt::Display for CostComponent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What a kernel costs, component by component.
///
/// Thirteen separate numbers rather than one sum, for the reason `tenta-plan` gives for keeping
/// six: a pre-summed number cannot be asked which half it came from, and a cost model nobody can
/// interrogate is one nobody can debug.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelCostEstimate {
    components: [CostUnits; 13],
}

impl KernelCostEstimate {
    /// Every component at zero. Not a `Default`: a cost nobody stated is a decision, and a silently
    /// applied zero is how an estimate stops being one.
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            components: [CostUnits::ZERO; 13],
        }
    }

    /// The estimate a per-operator choice sees: compute and nothing else.
    #[must_use]
    pub fn of_compute(compute: CostUnits) -> Self {
        Self::zero().with(CostComponent::Compute, compute)
    }

    /// Sets one component, replacing whatever was there.
    #[must_use]
    pub fn with(mut self, component: CostComponent, units: CostUnits) -> Self {
        let index = Self::index(component);
        if let Some(slot) = self.components.get_mut(index) {
            *slot = units;
        }
        self
    }

    #[must_use]
    pub fn component(&self, component: CostComponent) -> CostUnits {
        self.components
            .get(Self::index(component))
            .copied()
            .unwrap_or(CostUnits::ZERO)
    }

    /// Adds two estimates component by component, refusing an overflow and naming where.
    pub fn add(&self, other: &Self) -> KernelResult<Self> {
        let mut sum = Self::zero();
        for component in CostComponent::ALL {
            let left = self.component(component).get();
            let right = other.component(component).get();
            let total = left
                .checked_add(right)
                .ok_or(KernelRefusal::CostOverflow { component })?;
            sum = sum.with(component, CostUnits::new(total));
        }
        Ok(sum)
    }

    const fn index(component: CostComponent) -> usize {
        match component {
            CostComponent::Compute => 0,
            CostComponent::Memory => 1,
            CostComponent::Conversion => 2,
            CostComponent::Copy => 3,
            CostComponent::Synchronization => 4,
            CostComponent::StateTranscode => 5,
            CostComponent::TierPrefetchWriteback => 6,
            CostComponent::PersistentIo => 7,
            CostComponent::Network => 8,
            CostComponent::Queue => 9,
            CostComponent::CacheMiss => 10,
            CostComponent::PageMigration => 11,
            CostComponent::CompilationAmortization => 12,
        }
    }
}

/// The weights a kernel cost model applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelCostWeights {
    weights: [u32; 13],
}

impl KernelCostWeights {
    /// Every component weighted one. Not a `Default`, for `tenta-plan`'s reason: which weights
    /// apply is a decision, and a silently applied default is how a weight stops being one.
    #[must_use]
    pub const fn uniform() -> Self {
        Self { weights: [1; 13] }
    }

    #[must_use]
    pub fn with(mut self, component: CostComponent, weight: u32) -> Self {
        let index = KernelCostEstimate::index(component);
        if let Some(slot) = self.weights.get_mut(index) {
            *slot = weight;
        }
        self
    }

    #[must_use]
    pub fn weight(&self, component: CostComponent) -> u32 {
        self.weights
            .get(KernelCostEstimate::index(component))
            .copied()
            .unwrap_or(0)
    }
}

/// A cost model over the thirteen components.
///
/// There is no method here taking an operation, and none taking a single component's estimate as
/// the answer. The unit is a region and the only total is over an account.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelCostModel {
    weights: KernelCostWeights,
    region: RegionCostModel,
}

impl KernelCostModel {
    #[must_use]
    pub const fn new(weights: KernelCostWeights, region: RegionCostModel) -> Self {
        Self { weights, region }
    }

    #[must_use]
    pub const fn uniform() -> Self {
        Self {
            weights: KernelCostWeights::uniform(),
            region: RegionCostModel::uniform(),
        }
    }

    #[must_use]
    pub const fn weights(&self) -> KernelCostWeights {
        self.weights
    }

    /// The weighted total of a kernel's own thirteen components.
    pub fn evaluate(&self, estimate: &KernelCostEstimate) -> KernelResult<CostUnits> {
        let mut total: u64 = 0;
        for component in CostComponent::ALL {
            let weighted = estimate
                .component(component)
                .get()
                .checked_mul(u64::from(self.weights.weight(component)))
                .ok_or(KernelRefusal::CostOverflow { component })?;
            total = total
                .checked_add(weighted)
                .ok_or(KernelRefusal::CostOverflow { component })?;
        }
        Ok(CostUnits::new(total))
    }

    /// The total of a whole account: the region's neighbourhood plus the kernel's own components.
    ///
    /// This is the only total the selector compares candidates by, and it is why a kernel cannot be
    /// chosen without the cost of the layout transforms, the transfers and the neighbouring
    /// regions: the neighbourhood half comes from the compiler and there is no evaluation that
    /// leaves it out.
    pub fn evaluate_account(&self, account: &RegionCostAccount) -> KernelResult<CostUnits> {
        let neighbourhood = self.region.evaluate(account.neighbourhood())?;
        let kernel = self.evaluate(account.kernel())?;
        neighbourhood
            .get()
            .checked_add(kernel.get())
            .map(CostUnits::new)
            .ok_or(KernelRefusal::CostOverflow {
                component: CostComponent::Compute,
            })
    }
}

/// What one region costs once a kernel has been chosen for it.
///
/// Two halves that are never merged: the *neighbourhood*, which the compiler computed for the whole
/// region including its layout transforms, its memory movement and its transfers, and the
/// *kernel*'s own thirteen components. Keeping them apart is what lets the account say which half a
/// difference came from; summing them at construction would not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegionCostAccount {
    neighbourhood: RegionCost,
    kernel: KernelCostEstimate,
}

impl RegionCostAccount {
    #[must_use]
    pub const fn new(neighbourhood: RegionCost, kernel: KernelCostEstimate) -> Self {
        Self {
            neighbourhood,
            kernel,
        }
    }

    #[must_use]
    pub const fn neighbourhood(&self) -> &RegionCost {
        &self.neighbourhood
    }

    #[must_use]
    pub const fn kernel(&self) -> &KernelCostEstimate {
        &self.kernel
    }

    /// The cost a `SelectedRegion` carries back to the compiler.
    ///
    /// Five of the thirteen have a home in a `tenta_plan::RegionCost` and are added to the
    /// neighbourhood's corresponding field. The other eight have none, and they are **not** folded
    /// into a field that would then mean two things: they stay on the account, where
    /// [`Self::unprojected`] reports them. A plan whose cost silently absorbed a persistent-I/O
    /// number into `memory_movement` would order two candidates by a quantity neither field names.
    pub fn projected(&self) -> KernelResult<RegionCost> {
        let mut cost = self.neighbourhood;
        for component in CostComponent::ALL {
            let Some(site) = component.plan_site() else {
                continue;
            };
            let units = self.kernel.component(component).get();
            let field = match site {
                PlanCostSite::Compute => &mut cost.compute,
                PlanCostSite::MemoryMovement => &mut cost.memory_movement,
                PlanCostSite::LayoutTransform => &mut cost.layout_transform,
                PlanCostSite::DeviceTransfer => &mut cost.device_transfer,
                PlanCostSite::Synchronization => &mut cost.synchronization,
            };
            *field = field
                .get()
                .checked_add(units)
                .map(CostUnits::new)
                .ok_or(KernelRefusal::CostOverflow { component })?;
        }
        Ok(cost)
    }

    /// The components no plan cost can carry, in `CostComponent::ALL` order.
    ///
    /// A report that prints a projected cost without this is printing a cost that is missing eight
    /// of thirteen quantities, and the selector's record keeps both for exactly that reason.
    #[must_use]
    pub fn unprojected(&self) -> Vec<(CostComponent, CostUnits)> {
        CostComponent::ALL
            .into_iter()
            .filter(|component| component.plan_site().is_none())
            .map(|component| (component, self.kernel.component(component)))
            .collect()
    }
}
