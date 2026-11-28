// =============================================================================
// File: scheduler.rs
// Description: The loop that turns candidates into one grant: the fairness deficit, the floor, the
//              objective and the record of what was given.
// Example: let granted = scheduler.grant(&candidates)?;
// =============================================================================

//! This is where chapter 23's objective meets chapter 32's fairness, and the two halves are joined
//! in the order that makes fairness enforceable rather than advisory.
//!
//! 1. The fairness deficit of every candidate's tenant is read off the ledger and becomes that
//!    candidate's fairness merit. A caller cannot supply it — [`PartialMerits`] has no slot for it.
//! 2. Every tenant that is below its declared floor *and has a candidate* is collected. If that set
//!    is not empty, candidates from every tenant *outside* it are eliminated by a hard constraint,
//!    which no weight can outweigh, and the ones inside it compete normally. The floor selects
//!    among the starved rather than for a single one of them: eliminating every candidate whose
//!    tenant is not "the" starved tenant would refuse every candidate the moment two tenants are
//!    below the floor at once, which is the starvation the floor exists to prevent.
//! 3. The priority band narrows what is left: chapter 23 lists *priorities* as a decision of this
//!    level, separate from the objective, so it is a separate step rather than an eleventh weight.
//!    Only the highest priority still standing competes. A priority folded into the weighted sum
//!    would be a priority some other dimension could outbid, which is not what a priority is.
//! 4. The objective picks the best of what survives.
//! 5. The grant is recorded, so the next call sees it.
//!
//! Step 2 is what makes the floor a floor: no weight participates in an eliminated candidate, so no
//! weight can push a tenant below it. Step 1 is the soft half, and it is load-bearing in the other
//! direction — with the fairness weight at zero the deficit contributes nothing and the loud tenant
//! takes every grant, which `fairness_without_its_weight_starves_the_quieter_tenant` shows on
//! purpose. A fairness test that would pass with the mechanism removed proves nothing.
//!
//! ## Where a candidate comes from
//!
//! [`SchedulingCandidate::for_work`] is the only public way to make one, and it takes chapter 23's
//! [`WorkItem`] by reference plus a [`SchedulingContext`] holding the facts that are *not* in the
//! work item — the instant a deadline is compared against, the events the executor has already
//! signalled, the regions the published plan epoch covers, and the device instances that are on
//! offer with the memory each has free.
//!
//! Every field of the work item reaches a decision from there, and each one reaches a *different*
//! one:
//!
//! | field | what it decides |
//! |---|---|
//! | `id` | which work the grant names |
//! | `admission` | the tenant and the security context, which is what the fairness ledger accounts and the floor is measured on — read off the token rather than supplied beside it |
//! | `region` | eliminated when the published plan epoch does not cover it |
//! | `dependencies` | eliminated on the first event that has not been signalled |
//! | `latency_class` | the service class the grant is recorded under, per class |
//! | `deadline` | eliminated when it is already in the past at the named instant |
//! | `priority` | the band: only the highest priority still standing competes |
//! | `placement` | which device instance the grant binds to |
//! | `reservation` | which instances can take it at all, and the elimination when none can |
//!
//! The tenant in particular is *derived*, not accepted: a candidate that carried its own tenant
//! beside a token issued to another one would be a request accounted to somebody it was not
//! authorised as.

use crate::error::{SchedulerRefusal, SchedulerResult};
use crate::fairness::FairnessLedger;
use crate::objective::{
    HardConstraint, ObjectiveCandidate, ObjectiveFunction, PartialMerits, ScoreBreakdown,
};
use crate::work::{LatencyClass, PlacementConstraints, Priority, WorkId, WorkItem};
use std::collections::BTreeSet;
use std::time::Instant;
use tenta_core_types::{DeviceId, SecurityContextId, TenantId};
use tenta_ir::RegionId;
use tenta_memory::EventId;
use tenta_plan::CostUnits;
use tenta_request_runtime::ReservationKind;

/// One device instance the scheduler may bind work to, and what it has free.
///
/// Chapter 23 gives this level "binding to device instances", and an instance is not just an
/// identity: the reason a work item cannot go on a particular one is usually that the memory its
/// reservation asks for is not there. So the two travel together and the binding decision reads
/// both, rather than reading the identity here and the capacity from somewhere that could disagree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceInstance {
    device: DeviceId,
    free_memory: u64,
}

impl DeviceInstance {
    #[must_use]
    pub const fn with_free_memory(device: DeviceId, free_memory: u64) -> Self {
        Self {
            device,
            free_memory,
        }
    }

    #[must_use]
    pub const fn device(self) -> DeviceId {
        self.device
    }

    #[must_use]
    pub const fn free_memory(self) -> u64 {
        self.free_memory
    }
}

/// Everything a grant depends on that is not inside the work item.
///
/// It is a borrow of the runtime's current picture, assembled once per scheduling tick, so every
/// candidate in one tick is judged against the same facts. Nothing here reads a clock: the instant
/// is an argument for the same reason [`WorkItem::deadline_missed_at`]'s is, so a replay of the
/// same inputs gives the same decision.
#[derive(Clone, Copy, Debug)]
pub struct SchedulingContext<'a> {
    now: Instant,
    published_regions: &'a BTreeSet<RegionId>,
    settled_events: &'a BTreeSet<EventId>,
    instances: &'a [DeviceInstance],
}

impl<'a> SchedulingContext<'a> {
    /// Records the tick's facts.
    ///
    /// The instance list is in the caller's preference order — least loaded first, or whatever the
    /// runtime's own ordering is — and the binding takes the first admissible one that can hold the
    /// reservation. Ordering is the caller's business; *deterministic* ordering is this crate's, so
    /// two ticks with the same list bind the same way.
    #[must_use]
    pub const fn at(
        now: Instant,
        published_regions: &'a BTreeSet<RegionId>,
        settled_events: &'a BTreeSet<EventId>,
        instances: &'a [DeviceInstance],
    ) -> Self {
        Self {
            now,
            published_regions,
            settled_events,
            instances,
        }
    }

    #[must_use]
    pub const fn now(self) -> Instant {
        self.now
    }

    #[must_use]
    pub const fn instances(self) -> &'a [DeviceInstance] {
        self.instances
    }

    /// Binds one placement to an instance, or names why nothing could take it.
    ///
    /// Two refusals rather than one, because they are two different problems: nothing this work is
    /// allowed to run on is on offer, or something is and it does not have the memory. A single
    /// "unplaceable" would leave an operator unable to tell which.
    fn bind(
        self,
        placement: &PlacementConstraints,
        memory_needed: u64,
    ) -> Result<DeviceId, HardConstraint> {
        let mut largest_admissible: Option<u64> = None;
        for instance in self.instances {
            if !placement.admits(instance.device()) {
                continue;
            }
            if instance.free_memory() >= memory_needed {
                return Ok(instance.device());
            }
            largest_admissible = Some(match largest_admissible {
                Some(seen) if seen >= instance.free_memory() => seen,
                _ => instance.free_memory(),
            });
        }
        match largest_admissible {
            Some(available) => Err(HardConstraint::MemoryBudgetExceeded {
                requested: memory_needed,
                available,
            }),
            None => Err(HardConstraint::NoAdmissibleDevice),
        }
    }
}

/// One candidate for the next grant.
///
/// There is no public constructor that takes an identifier. A candidate is derived from a
/// [`WorkItem`] by [`SchedulingCandidate::for_work`], which is what makes chapter 23's nine fields
/// reach a decision instead of sitting in a struct nothing reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchedulingCandidate {
    work: WorkId,
    tenant: TenantId,
    security_context: SecurityContextId,
    service_class: LatencyClass,
    priority: Priority,
    /// The instance this candidate would run on, or `None` when nothing on offer could take it —
    /// in which case the candidate also carries the constraint that says so, and is eliminated
    /// before the objective is reached.
    device: Option<DeviceId>,
    merits: PartialMerits,
    violations: Vec<HardConstraint>,
}

impl SchedulingCandidate {
    /// The bare candidate, over an identifier rather than a work item.
    ///
    /// It exists only for this crate's own fairness runs, which measure how grants are distributed
    /// over a long window and not what is in them, and it is compiled only under `cfg(test)` —
    /// there is no way to build a candidate outside a test without chapter 23's work item. A public
    /// constructor over an identifier is exactly the hole this card was re-opened to close: it let
    /// every field of the work item be bypassed, which made the linearity of the admission token a
    /// property of a type no decision read.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn new(
        work: WorkId,
        tenant: TenantId,
        security_context: SecurityContextId,
        service_class: LatencyClass,
        priority: Priority,
        device: DeviceId,
        merits: PartialMerits,
    ) -> Self {
        Self {
            work,
            tenant,
            security_context,
            service_class,
            priority,
            device: Some(device),
            merits,
            violations: Vec::new(),
        }
    }

    /// Derives a candidate from chapter 23's work item and the tick's facts.
    ///
    /// The work item is borrowed and not consumed: the admission token it owns is spent by
    /// dispatching the work, not by considering it. A candidate that consumed the token would
    /// spend an authorisation on a decision that may eliminate it.
    ///
    /// The merits are the caller's nine — throughput, latency, energy and the rest are measurements
    /// this crate does not take. The tenth, fairness, is the ledger's and is completed in
    /// [`OnlineScheduler::grant`]; the tenant it is measured for comes off the token here.
    ///
    /// Every violation the work item has is recorded, not just the first, so a report can name all
    /// of them; the elimination itself uses the first, which is the order below.
    pub fn for_work(
        item: &WorkItem,
        context: SchedulingContext<'_>,
        merits: PartialMerits,
    ) -> SchedulerResult<Self> {
        let mut violations = Vec::new();

        if !context.published_regions.contains(&item.region()) {
            violations.push(HardConstraint::RegionOutsidePublishedPlan {
                region: item.region(),
            });
        }
        if let Some(constraint) = item.deadline_constraint_at(context.now) {
            violations.push(constraint);
        }
        for event in item.dependencies() {
            if !context.settled_events.contains(event) {
                violations.push(HardConstraint::DependencyNotSettled { event: *event });
                break;
            }
        }

        let memory_needed = item.reservation().amount_of(ReservationKind::Memory)?;
        let device = match context.bind(item.placement(), memory_needed) {
            Ok(device) => Some(device),
            Err(constraint) => {
                violations.push(constraint);
                None
            }
        };

        Ok(Self {
            work: item.id(),
            tenant: item.tenant(),
            security_context: item.security_context(),
            service_class: item.latency_class(),
            priority: item.priority(),
            device,
            merits,
            violations,
        })
    }

    /// Records a hard constraint some other part of the scheduler found — a grouping
    /// [`crate::batch::ContinuousBatch::admission_constraint`] refused, a residency
    /// [`crate::admission::ResidencyOutcome::constraint`] could not guarantee, a hot tier
    /// [`crate::admission::HotTierForecast::constraint`] says would drain.
    ///
    /// Public, unlike [`Self::new`], and the asymmetry is deliberate. A constraint only ever
    /// *eliminates* the candidate it is added to, so this cannot be used to win a slot — the worst
    /// a caller can do with it is refuse its own work. A constructor over an identifier is a
    /// different thing: it wins the slot while skipping every field the decision should have read.
    #[must_use]
    pub fn violating(mut self, constraint: HardConstraint) -> Self {
        self.violations.push(constraint);
        self
    }

    #[must_use]
    pub const fn work(&self) -> WorkId {
        self.work
    }

    #[must_use]
    pub const fn tenant(&self) -> TenantId {
        self.tenant
    }

    /// The security context, read off the admission token rather than carried a second time.
    #[must_use]
    pub const fn security_context(&self) -> SecurityContextId {
        self.security_context
    }

    #[must_use]
    pub const fn service_class(&self) -> LatencyClass {
        self.service_class
    }

    #[must_use]
    pub const fn priority(&self) -> Priority {
        self.priority
    }

    /// The instance the binding chose, if one could take this work.
    #[must_use]
    pub const fn device(&self) -> Option<DeviceId> {
        self.device
    }

    #[must_use]
    pub fn violations(&self) -> &[HardConstraint] {
        &self.violations
    }
}

/// What one call to the scheduler decided.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Granted {
    work: WorkId,
    tenant: TenantId,
    security_context: SecurityContextId,
    service_class: LatencyClass,
    priority: Priority,
    device: DeviceId,
    score: ScoreBreakdown,
}

impl Granted {
    #[must_use]
    pub const fn work(&self) -> WorkId {
        self.work
    }

    #[must_use]
    pub const fn tenant(&self) -> TenantId {
        self.tenant
    }

    #[must_use]
    pub const fn security_context(&self) -> SecurityContextId {
        self.security_context
    }

    #[must_use]
    pub const fn service_class(&self) -> LatencyClass {
        self.service_class
    }

    /// The priority band this grant was taken in. Chapter 23 makes priorities a decision of this
    /// level, and a decision nobody can read back is a decision nobody can audit.
    #[must_use]
    pub const fn priority(&self) -> Priority {
        self.priority
    }

    /// The device instance the work is bound to.
    #[must_use]
    pub const fn device(&self) -> DeviceId {
        self.device
    }

    /// The score, broken down per dimension. Chapter 32 asks the scheduler to report which
    /// condition constrained the decision, and a total alone cannot.
    #[must_use]
    pub const fn score(&self) -> &ScoreBreakdown {
        &self.score
    }
}

/// The online scheduler's decision loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnlineScheduler {
    objective: ObjectiveFunction,
    fairness: FairnessLedger,
}

impl OnlineScheduler {
    #[must_use]
    pub const fn new(objective: ObjectiveFunction, fairness: FairnessLedger) -> Self {
        Self {
            objective,
            fairness,
        }
    }

    #[must_use]
    pub const fn fairness(&self) -> &FairnessLedger {
        &self.fairness
    }

    #[must_use]
    pub const fn objective(&self) -> &ObjectiveFunction {
        &self.objective
    }

    /// Picks the next candidate and records the grant.
    ///
    /// The ledger is written only when a candidate is picked. A call that eliminates everything
    /// changes nothing, so a scheduler that refuses does not thereby move anybody's share.
    pub fn grant(&mut self, candidates: &[SchedulingCandidate]) -> SchedulerResult<Granted> {
        if candidates.is_empty() {
            return Err(SchedulerRefusal::NoAdmissibleCandidate);
        }
        let mut with_work: Vec<TenantId> =
            candidates.iter().map(SchedulingCandidate::tenant).collect();
        with_work.sort_by_key(|tenant| tenant.get());
        with_work.dedup();
        let starved = self.fairness.starved(&with_work)?;

        let mut evaluated = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            let deficit = self.fairness.deficit_of(candidate.tenant())?;
            let merits = candidate.merits.complete(CostUnits::new(deficit))?;
            let mut objective_candidate = ObjectiveCandidate::of(merits);
            for constraint in candidate.violations() {
                objective_candidate = objective_candidate.violating(constraint.clone());
            }
            // A tenant that is not starved cannot take a grant while another tenant is. The floor
            // therefore narrows the field to the starved tenants rather than to one of them: a
            // candidate whose own tenant is starved is entitled to the slot no matter who else is
            // also below the floor, and only the tenants that are not starved are eliminated. The
            // constraint names each starved tenant, its floor and its measured share, so a report
            // says exactly which condition constrained the decision.
            if !starved.contains(&candidate.tenant()) {
                for tenant in &starved {
                    objective_candidate =
                        objective_candidate.violating(HardConstraint::FairnessFloorBreached {
                            tenant: *tenant,
                            floor_per_mille: self.fairness.policy().floor().get(),
                            share_per_mille: self.fairness.share_of(*tenant)?.get(),
                        });
                }
            }
            evaluated.push(objective_candidate);
        }

        // The priority band. Chapter 23 names priorities as their own decision at this level, so it
        // is applied as its own step: the highest priority among the candidates that are still
        // standing is found, and everything below it stops competing. It is deliberately *not* an
        // eleventh weight — a weighted priority is one that a large enough throughput merit
        // outbids, and a priority that can be outbid is a preference.
        //
        // It runs after the elimination and after the fairness floor, and that order is the whole
        // of its safety: a high-priority candidate cannot use its priority to take a slot the floor
        // reserved for a starved tenant, because by this point it is already eliminated.
        let band = candidates
            .iter()
            .zip(evaluated.iter())
            .filter(|(_, objective_candidate)| objective_candidate.violations().is_empty())
            .map(|(candidate, _)| candidate.priority())
            .max();

        let mut contenders = Vec::with_capacity(evaluated.len());
        let mut origin = Vec::with_capacity(evaluated.len());
        for (index, (candidate, objective_candidate)) in
            candidates.iter().zip(evaluated).enumerate()
        {
            if let Some(band) = band
                && objective_candidate.violations().is_empty()
                && candidate.priority() < band
            {
                continue;
            }
            origin.push(index);
            contenders.push(objective_candidate);
        }

        let (position, score) = self.objective.select(&contenders)?;
        let index = *origin
            .get(position)
            .ok_or(SchedulerRefusal::NoAdmissibleCandidate)?;
        let chosen = candidates
            .get(index)
            .ok_or(SchedulerRefusal::NoAdmissibleCandidate)?;
        // A candidate with no bound instance always carries the constraint that says so, so it is
        // eliminated before it reaches here. The refusal is what that invariant breaking looks
        // like, rather than an unwrap that would turn it into a panic.
        let device = chosen
            .device()
            .ok_or(SchedulerRefusal::NoAdmissibleCandidate)?;
        self.fairness
            .record_grant(chosen.tenant(), chosen.service_class())?;
        Ok(Granted {
            work: chosen.work(),
            tenant: chosen.tenant(),
            security_context: chosen.security_context(),
            service_class: chosen.service_class(),
            priority: chosen.priority(),
            device,
            score,
        })
    }
}
