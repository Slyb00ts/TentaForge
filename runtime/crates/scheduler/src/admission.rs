// =============================================================================
// File: admission.rs
// Description: Chapter 24's admission: reserve before accepting, and never accept silently when the
//              path to `InUse` or the hot tier is not guaranteed.
// Example: let admitted = control.admit(&proposal, &graph, &contracts)?;
// =============================================================================

//! Chapter 24: *admission reserves these resources before the request is accepted; no guaranteed
//! path to `InUse`, or a risk of emptying the hot tier before the deadline, means a rejection or an
//! explicitly weaker service class.*
//!
//! Three properties, each structural.
//!
//! **Reserving and accepting are one critical section.** [`RequestAdmission`] holds the ledger and
//! the accepted list behind one lock, and [`RequestAdmission::admit`] takes it once. There is no
//! state in which a request is on the accepted list and its reservation is not in the ledger,
//! because the two writes are the same write. `admission_reservation_race` runs two threads at the
//! last unit of a budget and counts both sides afterwards.
//!
//! **"Guaranteed" is a question the transcode graph answers.** [`ResidencyRequirement::resolve`]
//! asks `tenta_state::StateTranscodeGraph` for an *exact* path first. A path that exists only
//! through a lossy edge is not a guaranteed path to the same state, and a graph with no path at all
//! is neither. The three answers are three different admissions, and none of them is silent.
//!
//! **A weaker service class is declared, compared and recorded.** [`ServiceClassReduction::declared`]
//! refuses a "reduction" that does not reduce anything, so a degradation that quietly kept the
//! promise it was breaking has no representation. Each trigger is weighed against the class the
//! request asked for and every one of them is kept, so two triggers on one proposal produce two
//! recorded reductions rather than a refusal for a class that was compared against itself.

use crate::error::{SchedulerRefusal, SchedulerResult};
use crate::objective::HardConstraint;
use crate::reservation::{BudgetLedger, BudgetRequest, ReservationTicket, ResourceReservation};
use crate::work::{LatencyClass, WorkId};
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Mutex;
use tenta_device::state::StateEncodingPhase;
use tenta_request_runtime::ReservationKind;
use tenta_state::StateRefusal;
use tenta_state::encoding::{StateErrorContract, StateErrorContractId};
use tenta_state::transcode::{StateEncodingNode, StateTranscodeGraph, TranscodePlan};

/// Where the request's state is now and where a kernel needs it.
///
/// The target is checked to be `InUse` at construction, because this type answers exactly one
/// question — chapter 24's — and a caller that named another phase is asking a different one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidencyRequirement {
    from: StateEncodingNode,
    to: StateEncodingNode,
}

impl ResidencyRequirement {
    /// Declares the requirement, refusing a target that is not the in-use phase.
    pub fn to_in_use(from: StateEncodingNode, to: StateEncodingNode) -> SchedulerResult<Self> {
        if to.phase() != StateEncodingPhase::InUse {
            return Err(SchedulerRefusal::ResidencyTargetIsNotInUse);
        }
        Ok(Self { from, to })
    }

    #[must_use]
    pub const fn from(&self) -> &StateEncodingNode {
        &self.from
    }

    #[must_use]
    pub const fn to(&self) -> &StateEncodingNode {
        &self.to
    }

    /// Asks the declared transcode graph what path exists.
    ///
    /// The exact plan is asked for first. `TF-P02-013`'s `exact_plan` walks only edges that lose
    /// nothing, so an answer from it is a guarantee that the state a kernel reads is the state that
    /// was committed. Falling back to `plan` admits lossy edges — with their contracts and quality
    /// profiles, which that function checks — and the result is a different answer, not the same one
    /// with a caveat.
    pub fn resolve(
        &self,
        graph: &StateTranscodeGraph,
        contracts: &BTreeMap<StateErrorContractId, StateErrorContract>,
    ) -> SchedulerResult<ResidencyOutcome> {
        match graph.exact_plan(&self.from, &self.to) {
            Ok(plan) => return Ok(ResidencyOutcome::Exact(Box::new(plan))),
            Err(StateRefusal::NoTranscodePath) => {}
            Err(refusal) => return Err(SchedulerRefusal::from(refusal)),
        }
        match graph.plan(&self.from, &self.to, contracts) {
            Ok(plan) => Ok(ResidencyOutcome::LossyOnly(Box::new(plan))),
            Err(StateRefusal::NoTranscodePath) => Ok(ResidencyOutcome::Unreachable),
            Err(refusal) => Err(SchedulerRefusal::from(refusal)),
        }
    }
}

/// What the transcode graph answered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResidencyOutcome {
    /// A path that loses nothing.
    Exact(Box<TranscodePlan>),
    /// A path exists, and it passes through at least one lossy edge.
    LossyOnly(Box<TranscodePlan>),
    /// No declared path reaches the in-use node at all.
    Unreachable,
}

impl ResidencyOutcome {
    /// The hard constraint this answer puts on a candidate, if any.
    ///
    /// Only `Unreachable` is a constraint. A lossy-only path is a *policy* question — reject or
    /// admit at a weaker class — and turning it into a constraint here would take that decision
    /// away from the policy that is supposed to make it.
    #[must_use]
    pub const fn constraint(&self) -> Option<HardConstraint> {
        match self {
            Self::Exact(_) | Self::LossyOnly(_) => None,
            Self::Unreachable => Some(HardConstraint::NoGuaranteedPathToInUse),
        }
    }
}

/// What the hot tier will look like before the deadline.
///
/// Both numbers are counted in blocks, which is the unit `TF-P02-015`'s geometry lays the cache out
/// in, so a forecast and a capacity are the same kind of number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HotTierForecast {
    free_blocks: u64,
    projected_blocks: u64,
}

impl HotTierForecast {
    #[must_use]
    pub const fn of(free_blocks: u64, projected_blocks: u64) -> Self {
        Self {
            free_blocks,
            projected_blocks,
        }
    }

    #[must_use]
    pub const fn free_blocks(self) -> u64 {
        self.free_blocks
    }

    #[must_use]
    pub const fn projected_blocks(self) -> u64 {
        self.projected_blocks
    }

    /// Whether the projected demand is more than the tier has free.
    #[must_use]
    pub const fn would_drain(self) -> bool {
        self.projected_blocks > self.free_blocks
    }

    /// The hard constraint this forecast puts on a candidate, if any.
    #[must_use]
    pub const fn constraint(self) -> Option<HardConstraint> {
        if self.would_drain() {
            return Some(HardConstraint::HotTierWouldDrain {
                free_blocks: self.free_blocks,
                projected_blocks: self.projected_blocks,
            });
        }
        None
    }
}

/// What made the service class weaker.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DegradationTrigger {
    /// Only a lossy path reaches the in-use profile.
    LossyResidencyPathOnly,
    /// The hot tier would be emptied before the deadline.
    HotTierWouldDrain,
}

impl DegradationTrigger {
    pub const ALL: &'static [Self] = &[Self::LossyResidencyPathOnly, Self::HotTierWouldDrain];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LossyResidencyPathOnly => "lossy-residency-path-only",
            Self::HotTierWouldDrain => "hot-tier-would-drain",
        }
    }
}

impl fmt::Display for DegradationTrigger {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What the operator decided should happen when a trigger fires.
///
/// Two answers, which are chapter 24's two: reject, or admit at an explicitly weaker class. There
/// is no third that means "admit anyway", because that is the silent acceptance the sentence exists
/// to forbid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceDegradationPolicy {
    Refuse,
    ReduceTo(LatencyClass),
}

/// A service class that was reduced, with the trigger that reduced it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServiceClassReduction {
    from: LatencyClass,
    to: LatencyClass,
    trigger: DegradationTrigger,
}

impl ServiceClassReduction {
    /// Records the reduction, refusing one that does not reduce.
    ///
    /// A "reduction" to the same or a stronger class is a promise that was not lowered, recorded as
    /// though it had been. The comparison is [`LatencyClass::strength`], so it is a fact rather
    /// than a claim.
    pub fn declared(
        from: LatencyClass,
        to: LatencyClass,
        trigger: DegradationTrigger,
    ) -> SchedulerResult<Self> {
        if to.strength() >= from.strength() {
            return Err(SchedulerRefusal::ServiceClassNotReduced { from, to });
        }
        Ok(Self { from, to, trigger })
    }

    #[must_use]
    pub const fn from(self) -> LatencyClass {
        self.from
    }

    #[must_use]
    pub const fn to(self) -> LatencyClass {
        self.to
    }

    #[must_use]
    pub const fn trigger(self) -> DegradationTrigger {
        self.trigger
    }
}

/// What a request asks admission for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmissionProposal {
    work: WorkId,
    requested: BudgetRequest,
    service_class: LatencyClass,
    residency: ResidencyRequirement,
    hot_tier: HotTierForecast,
    policy: ServiceDegradationPolicy,
}

impl AdmissionProposal {
    #[must_use]
    pub const fn new(
        work: WorkId,
        requested: BudgetRequest,
        service_class: LatencyClass,
        residency: ResidencyRequirement,
        hot_tier: HotTierForecast,
        policy: ServiceDegradationPolicy,
    ) -> Self {
        Self {
            work,
            requested,
            service_class,
            residency,
            hot_tier,
            policy,
        }
    }

    #[must_use]
    pub const fn work(&self) -> WorkId {
        self.work
    }

    #[must_use]
    pub const fn service_class(&self) -> LatencyClass {
        self.service_class
    }
}

/// A request that was accepted, and the terms it was accepted on.
#[derive(Debug, PartialEq, Eq)]
pub struct Admitted {
    work: WorkId,
    reservation: ResourceReservation,
    service_class: LatencyClass,
    reductions: Vec<ServiceClassReduction>,
    residency: ResidencyOutcome,
}

impl Admitted {
    #[must_use]
    pub const fn work(&self) -> WorkId {
        self.work
    }

    /// The class the request was actually admitted at. If it was reduced, this is the weakest class
    /// any trigger produced and [`Self::reductions`] says what reduced it.
    #[must_use]
    pub const fn service_class(&self) -> LatencyClass {
        self.service_class
    }

    /// Every reduction that was applied, in the order the triggers were evaluated. Empty when the
    /// request was admitted at the class it asked for.
    ///
    /// It is a chain rather than one entry because more than one trigger can fire on one proposal,
    /// and a record that kept only the last of them would say the hot tier weakened a request whose
    /// residency path was lossy too.
    #[must_use]
    pub fn reductions(&self) -> &[ServiceClassReduction] {
        &self.reductions
    }

    #[must_use]
    pub const fn residency(&self) -> &ResidencyOutcome {
        &self.residency
    }

    #[must_use]
    pub const fn reservation(&self) -> &ResourceReservation {
        &self.reservation
    }

    /// Takes the reservation out, which is what handing the work on does.
    #[must_use]
    pub fn into_reservation(self) -> ResourceReservation {
        self.reservation
    }
}

/// One line of the accepted list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcceptedRecord {
    work: WorkId,
    ticket: ReservationTicket,
    service_class: LatencyClass,
}

impl AcceptedRecord {
    #[must_use]
    pub const fn work(self) -> WorkId {
        self.work
    }

    #[must_use]
    pub const fn ticket(self) -> ReservationTicket {
        self.ticket
    }

    #[must_use]
    pub const fn service_class(self) -> LatencyClass {
        self.service_class
    }
}

#[derive(Debug)]
struct AdmissionInner {
    ledger: BudgetLedger,
    accepted: Vec<AcceptedRecord>,
}

/// Admission control: the budgets, the accepted list, and one lock over both.
#[derive(Debug)]
pub struct RequestAdmission {
    inner: Mutex<AdmissionInner>,
}

impl RequestAdmission {
    #[must_use]
    pub fn over(ledger: BudgetLedger) -> Self {
        Self {
            inner: Mutex::new(AdmissionInner {
                ledger,
                accepted: Vec::new(),
            }),
        }
    }

    /// Accepts a request, or refuses it.
    ///
    /// The residency and the hot tier are decided before the lock is taken, because neither reads
    /// the ledger. Everything that does — the check against the budgets, the write that takes them,
    /// and the line on the accepted list — happens inside one `lock`, so no other thread can see a
    /// budget that has been checked and not yet taken.
    pub fn admit(
        &self,
        proposal: &AdmissionProposal,
        graph: &StateTranscodeGraph,
        contracts: &BTreeMap<StateErrorContractId, StateErrorContract>,
    ) -> SchedulerResult<Admitted> {
        let residency = proposal.residency.resolve(graph, contracts)?;
        let mut reductions = Vec::new();

        if matches!(residency, ResidencyOutcome::Unreachable) {
            // Nothing weakens into a path that does not exist.
            return Err(SchedulerRefusal::NoGuaranteedPathToInUse);
        }
        // Every trigger is weighed against the class the request *asked for*, never against a class
        // an earlier trigger already reduced it to. Weighing the second against the first's result
        // would ask `ServiceClassReduction::declared` for a reduction from a class to itself, and
        // that is a refusal — so a request that fired both triggers would be rejected for a
        // condition that never happened, and the first trigger would be dropped from the record if
        // it were not.
        if matches!(residency, ResidencyOutcome::LossyOnly(_)) {
            reductions.push(Self::degrade(
                proposal.service_class,
                proposal.policy,
                DegradationTrigger::LossyResidencyPathOnly,
                SchedulerRefusal::NoGuaranteedPathToInUse,
            )?);
        }
        if proposal.hot_tier.would_drain() {
            reductions.push(Self::degrade(
                proposal.service_class,
                proposal.policy,
                DegradationTrigger::HotTierWouldDrain,
                SchedulerRefusal::HotTierWouldDrain {
                    free_blocks: proposal.hot_tier.free_blocks(),
                    projected_blocks: proposal.hot_tier.projected_blocks(),
                },
            )?);
        }
        // The declared policy names one weaker class, so every reduction lands on it; the class the
        // request is admitted at is the weakest one any trigger produced.
        let service_class = reductions
            .iter()
            .map(|reduction| reduction.to())
            .min_by_key(|class| class.strength())
            .unwrap_or(proposal.service_class);

        let mut inner = self
            .inner
            .lock()
            .map_err(|_| SchedulerRefusal::BudgetLedgerPoisoned)?;
        let reservation = inner.ledger.reserve(&proposal.requested)?;
        inner.accepted.push(AcceptedRecord {
            work: proposal.work,
            ticket: reservation.ticket(),
            service_class,
        });
        drop(inner);

        Ok(Admitted {
            work: proposal.work,
            reservation,
            service_class,
            reductions,
            residency,
        })
    }

    /// Gives a reservation back and takes its line off the accepted list.
    pub fn release(&self, reservation: ResourceReservation) -> SchedulerResult<()> {
        let ticket = reservation.ticket();
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| SchedulerRefusal::BudgetLedgerPoisoned)?;
        inner.ledger.release(reservation)?;
        inner.accepted.retain(|record| record.ticket() != ticket);
        Ok(())
    }

    /// Every request that was accepted, in the order it was accepted.
    ///
    /// The race test compares its length against the ledger's outstanding reservations: the two are
    /// written under one lock, so they cannot disagree.
    pub fn accepted(&self) -> SchedulerResult<Vec<AcceptedRecord>> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| SchedulerRefusal::BudgetLedgerPoisoned)?;
        Ok(inner.accepted.clone())
    }

    /// How many reservations the ledger has out.
    pub fn outstanding(&self) -> SchedulerResult<usize> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| SchedulerRefusal::BudgetLedgerPoisoned)?;
        Ok(inner.ledger.outstanding())
    }

    /// What one budget still has free.
    pub fn available(&self, kind: ReservationKind) -> SchedulerResult<u64> {
        let inner = self
            .inner
            .lock()
            .map_err(|_| SchedulerRefusal::BudgetLedgerPoisoned)?;
        inner.ledger.available(kind)
    }

    /// Applies the declared policy to one trigger.
    ///
    /// `refusal` is the refusal the `Refuse` policy produces, so the rejection names the condition
    /// rather than the policy.
    fn degrade(
        from: LatencyClass,
        policy: ServiceDegradationPolicy,
        trigger: DegradationTrigger,
        refusal: SchedulerRefusal,
    ) -> SchedulerResult<ServiceClassReduction> {
        match policy {
            ServiceDegradationPolicy::Refuse => Err(refusal),
            ServiceDegradationPolicy::ReduceTo(to) => {
                ServiceClassReduction::declared(from, to, trigger)
            }
        }
    }
}
