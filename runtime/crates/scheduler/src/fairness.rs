// =============================================================================
// File: fairness.rs
// Description: The share each tenant and service class actually got, the deficit that feeds the
//              objective, and the floor below which a tenant is starved.
// Example: let share = ledger.share_of(tenant)?;
// =============================================================================

//! Fairness is one of chapter 23's ten objective dimensions, and a dimension nobody measures is a
//! dimension nobody can regress-test. So there is a ledger, it answers in numbers, and the
//! scheduler's fairness merit is read off it rather than estimated.
//!
//! The mechanism is a deficit. Each tenant's entitlement is its weight over the sum of the weights;
//! the deficit is how many grants it is behind that entitlement *counting the grant about to be
//! made*. A backlogged tenant that is behind therefore has a positive deficit and a tenant that is
//! ahead has none, which under equal weights produces exact alternation rather than an
//! approximation that drifts.
//!
//! The floor is the second half, and it is a hard constraint rather than a weight: the tenants that
//! are below their declared floor *and have work waiting* eliminate candidates from every tenant
//! that is not one of them. This set is the answer, not a single tenant picked out of it — when
//! several tenants are below the floor at once they all remain entitled to the slot and the deficit
//! decides between them. The "and has work waiting" is not a softening — without it a tenant with
//! nothing to run would block the whole scheduler, which is a different way of starving everybody.

use crate::cost::LoadShare;
use crate::error::{OverflowSite, SchedulerRefusal, SchedulerResult};
use crate::work::LatencyClass;
use std::collections::BTreeMap;
use tenta_core_types::TenantId;

/// Who gets what share, and what each is guaranteed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FairnessPolicy {
    weights: BTreeMap<u64, u32>,
    floor: LoadShare,
}

impl FairnessPolicy {
    /// Declares the weights and the floor, refusing a weight of zero.
    ///
    /// A tenant weighted zero is entitled to nothing, which is not a share policy — it is a tenant
    /// that will be starved by construction, written as though it had been configured.
    pub fn declared(weights: &[(TenantId, u32)], floor: LoadShare) -> SchedulerResult<Self> {
        let mut map = BTreeMap::new();
        for (tenant, weight) in weights {
            if *weight == 0 {
                return Err(SchedulerRefusal::FairnessWeightIsZero { tenant: *tenant });
            }
            map.insert(tenant.get(), *weight);
        }
        if map.is_empty() {
            return Err(SchedulerRefusal::FairnessWindowIsEmpty);
        }
        Ok(Self {
            weights: map,
            floor,
        })
    }

    #[must_use]
    pub const fn floor(&self) -> LoadShare {
        self.floor
    }

    pub fn weight_of(&self, tenant: TenantId) -> SchedulerResult<u32> {
        self.weights
            .get(&tenant.get())
            .copied()
            .ok_or(SchedulerRefusal::UnknownTenant { tenant })
    }

    fn total_weight(&self) -> SchedulerResult<u64> {
        let mut total = 0_u64;
        for weight in self.weights.values() {
            total = total
                .checked_add(u64::from(*weight))
                .ok_or(SchedulerRefusal::Overflow {
                    site: OverflowSite::FairnessAccounting,
                })?;
        }
        Ok(total)
    }
}

/// What each tenant and service class actually got.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FairnessLedger {
    policy: FairnessPolicy,
    per_tenant: BTreeMap<u64, u64>,
    per_class: BTreeMap<(u64, LatencyClass), u64>,
    total: u64,
}

impl FairnessLedger {
    #[must_use]
    pub const fn under(policy: FairnessPolicy) -> Self {
        Self {
            policy,
            per_tenant: BTreeMap::new(),
            per_class: BTreeMap::new(),
            total: 0,
        }
    }

    #[must_use]
    pub const fn policy(&self) -> &FairnessPolicy {
        &self.policy
    }

    /// Records that a tenant was granted a step, refusing a tenant nobody declared.
    pub fn record_grant(&mut self, tenant: TenantId, class: LatencyClass) -> SchedulerResult<()> {
        self.policy.weight_of(tenant)?;
        let entry = self.per_tenant.entry(tenant.get()).or_insert(0);
        *entry = entry.checked_add(1).ok_or(SchedulerRefusal::Overflow {
            site: OverflowSite::FairnessAccounting,
        })?;
        let entry = self.per_class.entry((tenant.get(), class)).or_insert(0);
        *entry = entry.checked_add(1).ok_or(SchedulerRefusal::Overflow {
            site: OverflowSite::FairnessAccounting,
        })?;
        self.total = self
            .total
            .checked_add(1)
            .ok_or(SchedulerRefusal::Overflow {
                site: OverflowSite::FairnessAccounting,
            })?;
        Ok(())
    }

    /// How many grants have been recorded in total.
    #[must_use]
    pub const fn grants(&self) -> u64 {
        self.total
    }

    /// How many grants one tenant got.
    pub fn grants_of(&self, tenant: TenantId) -> SchedulerResult<u64> {
        self.policy.weight_of(tenant)?;
        Ok(self.per_tenant.get(&tenant.get()).copied().unwrap_or(0))
    }

    /// The measured share of one tenant, in parts per thousand.
    pub fn share_of(&self, tenant: TenantId) -> SchedulerResult<LoadShare> {
        let granted = self.grants_of(tenant)?;
        Self::share(granted, self.total)
    }

    /// The measured share of one tenant in one service class, as a fraction of every grant.
    ///
    /// Chapter 32 makes the policies per service class, so the metric is per service class too: a
    /// tenant whose interactive traffic is starved while its batch traffic runs is starved, and a
    /// per-tenant number alone would say it was fine.
    pub fn share_of_class(
        &self,
        tenant: TenantId,
        class: LatencyClass,
    ) -> SchedulerResult<LoadShare> {
        self.policy.weight_of(tenant)?;
        let granted = self
            .per_class
            .get(&(tenant.get(), class))
            .copied()
            .unwrap_or(0);
        Self::share(granted, self.total)
    }

    /// The share a tenant is entitled to by its weight.
    pub fn entitlement_of(&self, tenant: TenantId) -> SchedulerResult<LoadShare> {
        let weight = u64::from(self.policy.weight_of(tenant)?);
        let total = self.policy.total_weight()?;
        Self::share(weight, total)
    }

    /// How many grants this tenant is behind its entitlement, counting the grant about to be made.
    ///
    /// This is the objective's fairness merit. It is a benefit, so a tenant that is behind scores
    /// higher, and a tenant that is ahead scores zero rather than negative.
    pub fn deficit_of(&self, tenant: TenantId) -> SchedulerResult<u64> {
        let weight = u64::from(self.policy.weight_of(tenant)?);
        let total_weight = self.policy.total_weight()?;
        let next = self
            .total
            .checked_add(1)
            .ok_or(SchedulerRefusal::Overflow {
                site: OverflowSite::FairnessAccounting,
            })?;
        let entitled_numerator = next.checked_mul(weight).ok_or(SchedulerRefusal::Overflow {
            site: OverflowSite::FairnessAccounting,
        })?;
        // Rounded up: with two equal weights and an odd number of grants, both tenants are entitled
        // to the next one, and the tie is broken by the caller's order rather than by rounding.
        let entitled = entitled_numerator.div_ceil(total_weight);
        Ok(entitled.saturating_sub(self.grants_of(tenant)?))
    }

    /// Every declared tenant that is below the floor and has work waiting.
    ///
    /// `with_work` is the caller's list of tenants that have a runnable candidate right now. A
    /// tenant with nothing to run cannot be starved by a grant to somebody else, and treating it as
    /// though it could would stop the scheduler entirely.
    pub fn starved(&self, with_work: &[TenantId]) -> SchedulerResult<Vec<TenantId>> {
        if self.total == 0 {
            return Ok(Vec::new());
        }
        let mut starved = Vec::new();
        for tenant in with_work {
            if self.share_of(*tenant)? < self.policy.floor() {
                starved.push(*tenant);
            }
        }
        Ok(starved)
    }

    fn share(part: u64, whole: u64) -> SchedulerResult<LoadShare> {
        if whole == 0 {
            return Err(SchedulerRefusal::FairnessWindowIsEmpty);
        }
        let per_mille = part.checked_mul(1_000).ok_or(SchedulerRefusal::Overflow {
            site: OverflowSite::FairnessAccounting,
        })? / whole;
        LoadShare::per_mille(
            u32::try_from(per_mille).map_err(|_| SchedulerRefusal::Overflow {
                site: OverflowSite::FairnessAccounting,
            })?,
        )
    }
}
