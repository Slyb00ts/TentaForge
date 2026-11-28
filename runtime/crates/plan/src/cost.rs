// =============================================================================
// File: cost.rs
// Description: A cost model over a region, with the components chapter 10 says a per-operator
//              choice ignores.
// Example: model.evaluate(&region_cost)?
// =============================================================================

//! Chapter 10 forbids one thing outright: picking the fastest kernel for each operation in
//! isolation. The reason is in the components. A kernel that is faster in isolation can require a
//! layout its neighbours do not produce, and the transform, the extra traffic and the transfer that
//! pay for that are not visible from the operation.
//!
//! So the unit here is a region, and the components are the ones a per-operator choice cannot see:
//! layout transforms, memory movement, device transfers and the fusion that becomes impossible once
//! a boundary is drawn. Every number is a *structural* unit. Nothing here is a measurement and
//! nothing here is calibrated; `ADR-0003` governs the moment any of these is fitted to a
//! measurement, and that moment belongs to TF-P02-010.

use crate::error::{CostSite, PlanRefusal, PlanResult};

/// A cost in structural units.
///
/// Not seconds, not bytes, not joules. A unit here is a number a cost model adds up in order to
/// order two candidate plans; it says nothing about how long either will take, and printing one as
/// if it were a measurement would be a lie the type is trying to prevent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct CostUnits(u64);

impl CostUnits {
    pub const ZERO: Self = Self(0);

    #[must_use]
    pub const fn new(units: u64) -> Self {
        Self(units)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    fn add(self, other: Self, site: CostSite) -> PlanResult<Self> {
        self.0
            .checked_add(other.0)
            .map(Self)
            .ok_or(PlanRefusal::CostOverflow { site })
    }

    fn scale(self, weight: u32, site: CostSite) -> PlanResult<Self> {
        self.0
            .checked_mul(u64::from(weight))
            .map(Self)
            .ok_or(PlanRefusal::CostOverflow { site })
    }
}

/// What one region costs, component by component.
///
/// The components are separate rather than pre-summed because the card's rule is that two plans
/// with equal compute and different movement are *distinguishable*. A pre-summed number cannot be
/// asked which half it came from, and a cost model that cannot be asked is one nobody can debug.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct RegionCost {
    pub compute: CostUnits,
    /// Traffic to and from memory inside the region.
    pub memory_movement: CostUnits,
    /// Rewriting a value from the layout its producer emits into the one its consumer needs.
    pub layout_transform: CostUnits,
    /// Moving a value between devices.
    pub device_transfer: CostUnits,
    /// Barriers and events the region's shape forces.
    pub synchronization: CostUnits,
    /// What fusing the region saves. Subtracted, and saturating: a saving larger than the cost is a
    /// weight nobody should have written, and it must not wrap into an enormous cost.
    pub fusion_saving: CostUnits,
}

impl RegionCost {
    /// A region that costs only compute — the shape a per-operator choice sees.
    #[must_use]
    pub const fn of_compute(compute: CostUnits) -> Self {
        Self {
            compute,
            memory_movement: CostUnits::ZERO,
            layout_transform: CostUnits::ZERO,
            device_transfer: CostUnits::ZERO,
            synchronization: CostUnits::ZERO,
            fusion_saving: CostUnits::ZERO,
        }
    }
}

/// The weights a cost model applies to the components.
///
/// Structural, uncalibrated, and equal to one by default in [`RegionCostModel::uniform`] precisely
/// so that no weight can be mistaken for a measured ratio. Calibrating them is TF-P02-010's, under
/// `ADR-0003`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CostWeights {
    pub compute: u32,
    pub memory_movement: u32,
    pub layout_transform: u32,
    pub device_transfer: u32,
    pub synchronization: u32,
    pub fusion_saving: u32,
}

/// A cost model over regions.
///
/// There is no method here that takes an operation. That is the structural half of chapter 10's
/// prohibition: a caller that wanted the cheapest kernel per node has nothing to call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegionCostModel {
    weights: CostWeights,
}

impl RegionCostModel {
    #[must_use]
    pub const fn new(weights: CostWeights) -> Self {
        Self { weights }
    }

    /// Every component weighted one. Not a `Default`: which weights apply is a decision, and a
    /// silently applied default is how a weight stops being one.
    #[must_use]
    pub const fn uniform() -> Self {
        Self {
            weights: CostWeights {
                compute: 1,
                memory_movement: 1,
                layout_transform: 1,
                device_transfer: 1,
                synchronization: 1,
                fusion_saving: 1,
            },
        }
    }

    #[must_use]
    pub const fn weights(&self) -> CostWeights {
        self.weights
    }

    /// The total for one region.
    ///
    /// The saving is subtracted saturatingly at the end, so a fusion saving larger than everything
    /// it saves gives zero rather than a very large number.
    pub fn evaluate(&self, cost: &RegionCost) -> PlanResult<CostUnits> {
        let mut total = CostUnits::ZERO;
        for (component, weight, site) in [
            (cost.compute, self.weights.compute, CostSite::Compute),
            (
                cost.memory_movement,
                self.weights.memory_movement,
                CostSite::MemoryMovement,
            ),
            (
                cost.layout_transform,
                self.weights.layout_transform,
                CostSite::LayoutTransform,
            ),
            (
                cost.device_transfer,
                self.weights.device_transfer,
                CostSite::DeviceTransfer,
            ),
            (
                cost.synchronization,
                self.weights.synchronization,
                CostSite::Synchronization,
            ),
        ] {
            total = total.add(component.scale(weight, site)?, CostSite::RegionTotal)?;
        }
        let saving = cost
            .fusion_saving
            .scale(self.weights.fusion_saving, CostSite::RegionTotal)?;
        Ok(CostUnits::new(total.get().saturating_sub(saving.get())))
    }

    /// The total over a whole plan's regions.
    pub fn evaluate_all<'cost>(
        &self,
        costs: impl IntoIterator<Item = &'cost RegionCost>,
    ) -> PlanResult<CostUnits> {
        let mut total = CostUnits::ZERO;
        for cost in costs {
            total = total.add(self.evaluate(cost)?, CostSite::RegionTotal)?;
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_compute_and_different_movement_are_different_costs() {
        let model = RegionCostModel::uniform();
        let compute_only = RegionCost::of_compute(CostUnits::new(100));
        let with_movement = RegionCost {
            layout_transform: CostUnits::new(7),
            device_transfer: CostUnits::new(11),
            ..RegionCost::of_compute(CostUnits::new(100))
        };
        assert_eq!(model.evaluate(&compute_only), Ok(CostUnits::new(100)));
        assert_eq!(model.evaluate(&with_movement), Ok(CostUnits::new(118)));
    }

    #[test]
    fn a_saving_larger_than_the_cost_is_zero_and_not_a_wrap() {
        let model = RegionCostModel::uniform();
        let cost = RegionCost {
            fusion_saving: CostUnits::new(1_000),
            ..RegionCost::of_compute(CostUnits::new(10))
        };
        assert_eq!(model.evaluate(&cost), Ok(CostUnits::ZERO));
    }

    #[test]
    fn a_sum_that_does_not_fit_is_a_refusal() {
        let model = RegionCostModel::uniform();
        let cost = RegionCost {
            memory_movement: CostUnits::new(u64::MAX),
            ..RegionCost::of_compute(CostUnits::new(u64::MAX))
        };
        assert_eq!(
            model.evaluate(&cost),
            Err(PlanRefusal::CostOverflow {
                site: CostSite::RegionTotal
            })
        );
    }
}
