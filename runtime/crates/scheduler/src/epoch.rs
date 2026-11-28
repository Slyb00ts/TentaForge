// =============================================================================
// File: epoch.rs
// Description: Chapter 23.1's epoch protocol: which changes take it, the drain that must finish
//              first, and the publication that cannot happen without either.
// Example: protocol.begin_change(&commit, &change)?
// =============================================================================

//! Chapter 23.1 partitions every change of a running plan into three, and the partition is not
//! this crate's to restate. `tenta_plan::change::classify` is the one classifier — five kinds
//! publish a new [`tenta_core_types::PlanEpoch`], a change of batch composition advances only the
//! [`tenta_core_types::BindingGeneration`], and an exact replica or tier relocation moves neither.
//! [`route`] is a total match over that crate's answer, with no wildcard arm, so a kind added there
//! and not routed here does not compile.
//!
//! What is this crate's is the protocol the chapter draws:
//!
//! ```text
//! CommittedSafePoint
//!   → close the current PlanEpoch (drain in-flight work)
//!   → the scheduler picks another existing plan variant
//!   → rebind resources / migrate state representations
//!   → publish the new PlanEpoch
//!   → resume
//! ```
//!
//! Every arrow is a method, in that order, and the phase machine refuses them out of order. Three
//! of the steps carry a rule worth stating as the failure it prevents.
//!
//! **The safe point is a `StepCommit`, not a flag — and it is attested, not named.**
//! [`EpochProtocol::begin_change`] takes `&tenta_request_runtime::StepCommit`, which only the
//! request runtime can produce, and reads both the safe point and the commit's checksum off it.
//! There is no entry point that opens an epoch change from a boolean, and no way for the two to
//! belong to different commits. Since `TF-P02-045`'s round it also takes a
//! [`CommittedSafePointAuthority`] and mints the reference through it, because a `StepCommit` is a
//! value a caller can hold after the request has moved past it: the store is what says the commit
//! is the one the head stands on. The reference is minted **here**, when the change is decided, and
//! carried to the publication — chapter 23.1 wants the publication to stand on the commit the
//! change was decided at, and the drain in between is exactly the window in which nothing commits.
//!
//! **The drain is checked twice, at the two places it could be skipped.** Selecting a variant and
//! publishing both refuse while any event or state read lease of the old epoch is outstanding, and
//! the refusal carries how many of each.
//!
//! **The variant is chosen, not invented.** [`EpochProtocol::select_variant`] takes the catalogue
//! and refuses an identity that is not in it — invariant 19's "the online scheduler picks among
//! variants rather than inventing one".

use crate::error::{SchedulerRefusal, SchedulerResult};
use std::collections::BTreeSet;
use std::fmt;
use tenta_core_types::{BindingGeneration, ContentHash, CoreError, PlanEpoch};
use tenta_executor::{
    BatchMutationProtocol, CommittedSafePointAuthority, CommittedSafePointRef, StateReadLeaseId,
};
use tenta_memory::EventId;
use tenta_plan::{
    BatchComposition, PlanChange, PlanChangeConsequence, PlanCounterLedger, PlanCounters, classify,
};
use tenta_request_runtime::StepCommit;

/// What the scheduler does about one change.
///
/// Three answers, from `tenta_plan`'s three consequences. There is no fourth and no default: a
/// change nobody routed is a compilation error at [`route`], not a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PlanRoute {
    /// The epoch protocol: safe point, drain, variant, rebind, publish, resume.
    PublishNewEpoch,
    /// The binding generation moves and nothing else does.
    AdvanceGenerationOnly,
    /// Neither counter moves and the scheduler does not act. Chapter 23.1: the resolver picks an
    /// exact relocation per submit.
    ResolvePerSubmit,
}

impl PlanRoute {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PublishNewEpoch => "publish-new-epoch",
            Self::AdvanceGenerationOnly => "advance-generation-only",
            Self::ResolvePerSubmit => "resolve-per-submit",
        }
    }
}

impl fmt::Display for PlanRoute {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Which path a change takes, derived from `tenta_plan::classify`.
///
/// Total over [`PlanChangeConsequence`], no wildcard. The classification itself is not repeated
/// here: this maps three answers onto three protocols, and nothing else.
#[must_use]
pub const fn route_consequence(consequence: PlanChangeConsequence) -> PlanRoute {
    match consequence {
        PlanChangeConsequence::PublishNewPlanEpoch => PlanRoute::PublishNewEpoch,
        PlanChangeConsequence::AdvanceBindingGenerationOnly => PlanRoute::AdvanceGenerationOnly,
        PlanChangeConsequence::AdvanceNeitherCounter => PlanRoute::ResolvePerSubmit,
    }
}

/// Which path one change takes.
#[must_use]
pub fn route(change: &PlanChange) -> PlanRoute {
    route_consequence(classify(change))
}

/// Where the epoch protocol is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EpochPhase {
    /// One published epoch is executing.
    Running,
    /// A safe point has been observed and in-flight work is finishing.
    Draining,
    /// The drain is complete and a variant has been chosen.
    Rebinding,
    /// The rebind descriptor exists and the new epoch has not been published yet.
    ReadyToPublish,
}

impl EpochPhase {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Draining => "draining",
            Self::Rebinding => "rebinding",
            Self::ReadyToPublish => "ready-to-publish",
        }
    }
}

impl fmt::Display for EpochPhase {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What the executor has to do before the new epoch runs.
///
/// Deliberately neither `Clone` nor `Copy`: [`EpochProtocol::publish`] consumes it, so one rebind
/// cannot be published twice.
#[derive(Debug, PartialEq)]
pub struct EpochRebind {
    from: PlanEpoch,
    to: PlanEpoch,
    variant: ContentHash,
    composition: BatchComposition,
    generation: BindingGeneration,
}

impl EpochRebind {
    #[must_use]
    pub const fn from(&self) -> PlanEpoch {
        self.from
    }

    /// The epoch this rebind is for. It is a candidate until it is published.
    #[must_use]
    pub const fn to(&self) -> PlanEpoch {
        self.to
    }

    #[must_use]
    pub const fn variant(&self) -> &ContentHash {
        &self.variant
    }

    #[must_use]
    pub const fn composition(&self) -> &BatchComposition {
        &self.composition
    }

    /// A new epoch is a full rebind, so the generation restarts under it.
    #[must_use]
    pub const fn generation(&self) -> BindingGeneration {
        self.generation
    }
}

/// The change being made, kept from the moment it is accepted until it is published.
#[derive(Debug)]
struct PendingChange {
    change: PlanChange,
    safe_point: CommittedSafePointRef,
    variant: Option<ContentHash>,
}

/// The scheduler's half of chapter 23.1.
///
/// It holds the counter ledger — `tenta_plan`'s, not a second one — the in-flight work of the
/// running epoch, and where in the protocol it is.
#[derive(Debug)]
pub struct EpochProtocol {
    counters: PlanCounterLedger,
    phase: EpochPhase,
    events: BTreeSet<EventId>,
    leases: BTreeSet<StateReadLeaseId>,
    pending: Option<PendingChange>,
}

impl EpochProtocol {
    /// Opens the protocol on a running epoch.
    #[must_use]
    pub const fn running(counters: PlanCounterLedger) -> Self {
        Self {
            counters,
            phase: EpochPhase::Running,
            events: BTreeSet::new(),
            leases: BTreeSet::new(),
            pending: None,
        }
    }

    #[must_use]
    pub const fn phase(&self) -> EpochPhase {
        self.phase
    }

    /// The counters as they stand.
    #[must_use]
    pub const fn observe(&self) -> PlanCounters {
        self.counters.observe()
    }

    /// How much of the old epoch is still in flight.
    #[must_use]
    pub fn outstanding(&self) -> (usize, usize) {
        (self.events.len(), self.leases.len())
    }

    /// Records an event this epoch is waiting on.
    pub fn enter_event(&mut self, event: EventId) {
        self.events.insert(event);
    }

    /// Records a state read lease this epoch holds.
    pub fn hold_lease(&mut self, lease: StateReadLeaseId) {
        self.leases.insert(lease);
    }

    /// Settles an event, refusing one this epoch never held.
    ///
    /// A settlement the protocol never saw would let a drain finish on work nobody tracked.
    pub fn settle_event(&mut self, event: EventId) -> SchedulerResult<()> {
        if self.events.remove(&event) {
            return Ok(());
        }
        Err(SchedulerRefusal::UnknownEpochWork)
    }

    /// Settles a state read lease, refusing one this epoch never held.
    pub fn settle_lease(&mut self, lease: StateReadLeaseId) -> SchedulerResult<()> {
        if self.leases.remove(&lease) {
            return Ok(());
        }
        Err(SchedulerRefusal::UnknownEpochWork)
    }

    /// A change of batch composition inside one variant.
    ///
    /// It refuses anything the classifier says takes another path, so there is no way to publish a
    /// change of placement, shape class, variant, partitioning or transfer topology as a generation
    /// bump.
    pub fn advance_binding_generation(
        &mut self,
        change: &PlanChange,
    ) -> SchedulerResult<PlanCounters> {
        self.require_phase(EpochPhase::Running)?;
        match route(change) {
            PlanRoute::AdvanceGenerationOnly => {}
            PlanRoute::PublishNewEpoch => {
                return Err(SchedulerRefusal::ChangeRequiresNewEpoch {
                    kind: change.kind(),
                });
            }
            PlanRoute::ResolvePerSubmit => {
                return Err(SchedulerRefusal::ChangeMovesNoCounter {
                    kind: change.kind(),
                });
            }
        }
        let observed = self.counters.observe();
        self.counters
            .advance(observed, change)
            .map_err(SchedulerRefusal::from)
    }

    /// An exact relocation, which the scheduler does not act on.
    ///
    /// It is here so the third arm of the partition has a named entry point rather than being the
    /// path nobody wrote — and it refuses a change of either other class, so it cannot become a way
    /// of skipping a rebind.
    pub fn note_exact_relocation(&self, change: &PlanChange) -> SchedulerResult<PlanCounters> {
        match route(change) {
            PlanRoute::ResolvePerSubmit => Ok(self.counters.observe()),
            PlanRoute::PublishNewEpoch => Err(SchedulerRefusal::ChangeRequiresNewEpoch {
                kind: change.kind(),
            }),
            PlanRoute::AdvanceGenerationOnly => {
                Err(SchedulerRefusal::ChangeDoesNotRequireNewEpoch {
                    kind: change.kind(),
                })
            }
        }
    }

    /// Step one: a committed safe point has been observed, and the current epoch begins draining.
    ///
    /// The commit is the whole argument. It carries the safe point and its own checksum, so the
    /// reference the publication stands on is the reference of the commit the change was decided
    /// at, and nothing pairs the two by hand. The `authority` is what turns that reference from a
    /// name into a proof: a `StepCommit` value says what a commit was, and only the store says it
    /// is the one the request's head stands on.
    pub fn begin_change(
        &mut self,
        commit: &StepCommit,
        authority: &dyn CommittedSafePointAuthority,
        change: &PlanChange,
    ) -> SchedulerResult<()> {
        self.require_phase(EpochPhase::Running)?;
        match route(change) {
            PlanRoute::PublishNewEpoch => {}
            PlanRoute::AdvanceGenerationOnly => {
                return Err(SchedulerRefusal::ChangeDoesNotRequireNewEpoch {
                    kind: change.kind(),
                });
            }
            PlanRoute::ResolvePerSubmit => {
                return Err(SchedulerRefusal::ChangeMovesNoCounter {
                    kind: change.kind(),
                });
            }
        }
        // The store is asked before the phase moves, so a refused attestation leaves the protocol
        // running rather than draining for a change it can never publish.
        let safe_point = CommittedSafePointRef::attested_by(authority, commit.checksum().clone())?;
        self.pending = Some(PendingChange {
            change: change.clone(),
            safe_point,
            variant: None,
        });
        self.phase = EpochPhase::Draining;
        Ok(())
    }

    /// Step two: the drain has finished and the scheduler picks another prepared variant.
    pub fn select_variant(
        &mut self,
        variant: &ContentHash,
        catalogue: &[ContentHash],
    ) -> SchedulerResult<()> {
        self.require_phase(EpochPhase::Draining)?;
        self.require_drained()?;
        let mut found = false;
        for prepared in catalogue {
            match prepared.try_equals(variant) {
                Ok(true) => {
                    found = true;
                    break;
                }
                Ok(false) => {}
                // A catalogue entry from another schema is not this variant and not evidence that
                // it is missing; it is a catalogue somebody assembled from two domains.
                Err(CoreError::HashDomainMismatch { .. }) => {}
                Err(error) => return Err(SchedulerRefusal::Core(error)),
            }
        }
        if !found {
            return Err(SchedulerRefusal::VariantNotPrepared);
        }
        let pending = self
            .pending
            .as_mut()
            .ok_or(SchedulerRefusal::EpochPhaseMismatch {
                expected: EpochPhase::Draining,
                found: self.phase,
            })?;
        pending.variant = Some(variant.clone());
        self.phase = EpochPhase::Rebinding;
        Ok(())
    }

    /// Step three: the rebind descriptor, which is what the executor performs.
    ///
    /// It is derived from the state of the protocol — the variant that was selected, the epoch that
    /// is running and the composition the batch has now — so there is no field a caller could fill
    /// with something the protocol did not decide.
    pub fn rebind(&mut self, composition: BatchComposition) -> SchedulerResult<EpochRebind> {
        self.require_phase(EpochPhase::Rebinding)?;
        self.require_drained()?;
        let current = self.counters.observe();
        let pending = self
            .pending
            .as_ref()
            .ok_or(SchedulerRefusal::EpochPhaseMismatch {
                expected: EpochPhase::Rebinding,
                found: self.phase,
            })?;
        let variant = pending
            .variant
            .clone()
            .ok_or(SchedulerRefusal::VariantNotPrepared)?;
        let to = current
            .epoch()
            .successor()
            .map_err(SchedulerRefusal::from)?;
        self.phase = EpochPhase::ReadyToPublish;
        Ok(EpochRebind {
            from: current.epoch(),
            to,
            variant,
            composition,
            generation: BindingGeneration::INITIAL,
        })
    }

    /// Step four: publish the new epoch, and resume.
    ///
    /// Three things have to hold and each has its own refusal: the drain is still complete, the
    /// backend declares it can mutate at a committed safe point — which is
    /// [`BatchMutationProtocol::publish_epoch`]'s check, called rather than restated — and the
    /// counter ledger's own advance lands on the epoch the rebind was prepared for.
    pub fn publish(
        &mut self,
        rebind: EpochRebind,
        protocol: &BatchMutationProtocol,
    ) -> SchedulerResult<PlanCounters> {
        self.require_phase(EpochPhase::ReadyToPublish)?;
        self.require_drained()?;
        let observed = self.counters.observe();
        // A descriptor prepared against another plan's counters would publish an epoch this plan
        // never ran. It is checked before anything moves, so the refusal leaves the protocol exactly
        // where it was rather than half advanced.
        if rebind.from() != observed.epoch() {
            return Err(SchedulerRefusal::RebindIsForAnotherEpoch {
                prepared_for: rebind.from().get(),
                running: observed.epoch().get(),
            });
        }
        let pending = self
            .pending
            .as_ref()
            .ok_or(SchedulerRefusal::EpochPhaseMismatch {
                expected: EpochPhase::ReadyToPublish,
                found: self.phase,
            })?;
        // Nothing is consumed until the backend has agreed. A refused publication leaves the
        // pending change in place and the protocol back at the rebind step, so a caller can prepare
        // another descriptor rather than being stuck holding one nothing will accept.
        match protocol.publish_epoch(&pending.safe_point, rebind.from(), rebind.to()) {
            Ok(_) => {}
            Err(refusal) => {
                self.phase = EpochPhase::Rebinding;
                return Err(SchedulerRefusal::from(refusal));
            }
        }
        let change = pending.change.clone();
        let next = self
            .counters
            .advance(observed, &change)
            .map_err(SchedulerRefusal::from)?;
        self.pending = None;
        self.phase = EpochPhase::Running;
        Ok(next)
    }

    /// Refuses while any event or lease of the old epoch is outstanding.
    fn require_drained(&self) -> SchedulerResult<()> {
        if self.events.is_empty() && self.leases.is_empty() {
            return Ok(());
        }
        Err(SchedulerRefusal::EpochNotDrained {
            events: self.events.len(),
            leases: self.leases.len(),
        })
    }

    fn require_phase(&self, expected: EpochPhase) -> SchedulerResult<()> {
        if self.phase == expected {
            return Ok(());
        }
        Err(SchedulerRefusal::EpochPhaseMismatch {
            expected,
            found: self.phase,
        })
    }
}
