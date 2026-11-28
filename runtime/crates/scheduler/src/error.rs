// =============================================================================
// File: error.rs
// Description: Every refusal the online scheduler can produce, and the subjects a closed set can
//              fail to decode.
// Example: Err(SchedulerRefusal::EpochNotDrained { events: 1, leases: 0 })
// =============================================================================

//! One refusal type for the crate, with no `Other`, no `Unknown` and no `Default`.
//!
//! Chapter 23 asks the scheduler to report *which* condition constrained a decision, and a refusal
//! that folded five reasons into one boolean could not. So a grouping incompatibility carries which
//! of the five dimensions disagreed, a plan change carries which kind it was, and an eliminated
//! candidate carries the hard constraint that eliminated it.

use crate::cost::{CostAxis, CostPoint, ResourceUnit};
use crate::epoch::EpochPhase;
use crate::grouping::GroupingIncompatibility;
use crate::objective::{HardConstraint, ObjectiveDimension};
use crate::work::LatencyClass;
use std::error::Error;
use std::fmt;
use tenta_cache::CapacityRefusal;
use tenta_core_types::{CoreError, TenantId};
use tenta_device::topology::{BandwidthDomainId, ContentionDomainId};
use tenta_executor::{BatchMutationKind, ExecutorRefusal};
use tenta_plan::{PlanChangeKind, PlanRefusal};
use tenta_request_runtime::ReservationKind;
use tenta_security::SecurityRefusal;
use tenta_state::StateRefusal;

/// The closed sets this crate reads from text or from a caller, named so a refusal says which one
/// failed to decode.
///
/// Deliberately per crate rather than shared: a common enum would grow every crate's error surface
/// whenever any crate gained a variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum VariantSubject {
    LatencyClass,
    ObjectiveDimension,
    CostAxis,
    DecisionLevel,
    BackendSafePoint,
}

impl VariantSubject {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LatencyClass => "latency class",
            Self::ObjectiveDimension => "objective dimension",
            Self::CostAxis => "cost axis",
            Self::DecisionLevel => "decision level",
            Self::BackendSafePoint => "backend safe point",
        }
    }
}

impl fmt::Display for VariantSubject {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Where an arithmetic operation overflowed. A scheduler that wrapped a score would order two
/// candidates by a number neither of them has.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum OverflowSite {
    ObjectiveScore,
    CostTotal,
    BudgetReservation,
    FairnessAccounting,
    CalibrationStep,
    IdentityCounter,
}

impl OverflowSite {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ObjectiveScore => "objective score",
            Self::CostTotal => "cost total",
            Self::BudgetReservation => "budget reservation",
            Self::FairnessAccounting => "fairness accounting",
            Self::CalibrationStep => "calibration step",
            Self::IdentityCounter => "identity counter",
        }
    }
}

impl fmt::Display for OverflowSite {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The result every fallible entry point of this crate returns.
pub type SchedulerResult<T> = Result<T, SchedulerRefusal>;

/// Every refusal of the online scheduler.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum SchedulerRefusal {
    /// A value outside a closed set. Never a default: chapter 23's contract is that an unknown
    /// latency class, resource class, grouping refusal or plan-change kind is an error.
    UnknownVariant {
        subject: VariantSubject,
    },
    /// Zero is the vacant slot, here as everywhere else in the tree.
    ZeroWorkId,
    /// A counter or a sum did not fit.
    Overflow {
        site: OverflowSite,
    },

    // ---- grouping -------------------------------------------------------------------------
    /// Two requests may not share one batch. The dimension that disagreed is the whole value.
    GroupingIncompatible {
        incompatibility: Box<GroupingIncompatibility>,
    },
    /// A grouping key was assembled from a hash taken in the wrong domain — the mistake a struct
    /// with three content hashes makes, caught rather than compared.
    GroupingKeyDomainMismatch {
        field: &'static str,
    },

    // ---- objective ------------------------------------------------------------------------
    /// A weight set that does not name every dimension exactly once.
    ObjectiveDimensionMissing {
        dimension: ObjectiveDimension,
    },
    ObjectiveDimensionRepeated {
        dimension: ObjectiveDimension,
    },
    /// A merit set that does not name every dimension exactly once.
    MeritMissing {
        dimension: ObjectiveDimension,
    },
    MeritRepeated {
        dimension: ObjectiveDimension,
    },
    /// Weights of one version applied to a policy pinned to another.
    ObjectiveWeightsVersionMismatch {
        expected: u32,
        found: u32,
    },
    /// The candidate violated a hard constraint. No weight can outweigh this, which is what makes
    /// it a constraint rather than a large number.
    CandidateEliminated {
        constraint: Box<HardConstraint>,
    },
    /// Nothing was admissible.
    NoAdmissibleCandidate,

    // ---- admission ------------------------------------------------------------------------
    /// A budget that cannot cover the request. The last unit is a race, and exactly one side wins.
    BudgetExhausted {
        kind: ReservationKind,
        requested: u64,
        available: u64,
    },
    /// A budget declared with a capacity of nothing.
    BudgetIsEmpty {
        kind: ReservationKind,
    },
    /// A reservation that does not hold all five kinds.
    ReservationIncomplete {
        kind: ReservationKind,
    },
    /// A reservation asked for twice.
    ReservationRepeated {
        kind: ReservationKind,
    },
    /// A ticket the ledger never issued. Releasing one would inflate a budget by an amount nobody
    /// took.
    UnknownReservationTicket {
        ticket: u64,
    },
    /// There is no guaranteed path from where the state is to a local `InUse` profile.
    NoGuaranteedPathToInUse,
    /// A residency requirement whose target is not `InUse`. The check exists to answer one
    /// question, and a caller that named another phase is asking a different one.
    ResidencyTargetIsNotInUse,
    /// The hot tier would be emptied before the deadline.
    HotTierWouldDrain {
        free_blocks: u64,
        projected_blocks: u64,
    },
    /// A service-class reduction that does not reduce anything.
    ServiceClassNotReduced {
        from: LatencyClass,
        to: LatencyClass,
    },
    /// The lock protecting the budgets was poisoned. Fail-closed: a ledger whose invariants a
    /// panicking thread may have left half-applied does not admit anything else.
    BudgetLedgerPoisoned,

    // ---- batching -------------------------------------------------------------------------
    /// The backend does not admit the batch mutation the scheduler asked for.
    BatchMutationNotAdmitted {
        kind: BatchMutationKind,
    },
    /// The batch is full.
    BatchIsFull {
        cardinality: u32,
    },
    /// A request that is not in the batch cannot leave it.
    NotInBatch {
        work: u64,
    },
    /// A request already in the batch cannot join it again.
    AlreadyInBatch {
        work: u64,
    },

    // ---- plan epoch -----------------------------------------------------------------------
    /// A change that publishes a new epoch was offered to the generation path.
    ChangeRequiresNewEpoch {
        kind: PlanChangeKind,
    },
    /// A change that only moves the binding generation was offered to the epoch path.
    ChangeDoesNotRequireNewEpoch {
        kind: PlanChangeKind,
    },
    /// A change that moves neither counter was offered to a counter path. Chapter 23.1 says the
    /// resolver picks an exact relocation per submit; it is not a scheduler decision at all.
    ChangeMovesNoCounter {
        kind: PlanChangeKind,
    },
    /// The epoch protocol was driven out of order.
    EpochPhaseMismatch {
        expected: EpochPhase,
        found: EpochPhase,
    },
    /// In-flight work of the old epoch has not finished.
    EpochNotDrained {
        events: usize,
        leases: usize,
    },
    /// The variant offered is not one the catalogue prepared. Chapter 23.1 says the scheduler
    /// chooses *another existing* variant; it does not invent one.
    VariantNotPrepared,
    /// A rebind descriptor prepared against another plan's counters. Publishing it would name an
    /// epoch this plan never ran.
    RebindIsForAnotherEpoch {
        prepared_for: u64,
        running: u64,
    },
    /// An event or lease settled that the epoch never held.
    UnknownEpochWork,
    /// The hysteresis window has not elapsed, and the reading has not left the band.
    EpochChangeSuppressed {
        since_ticks: u64,
        window_ticks: u64,
    },
    /// A tick that went backwards. A monotonic counter that is allowed to move back is not one.
    TickWentBackwards {
        observed: u64,
        current: u64,
    },
    /// A hysteresis band whose exit threshold is not below its entry threshold. Equal thresholds
    /// are a single threshold, which is the oscillation the band exists to stop.
    HysteresisBandIsNotABand {
        enter: u16,
        exit: u16,
    },

    // ---- preemption -----------------------------------------------------------------------
    /// A stateful workload can only be preempted at a committed safe point.
    StatefulPreemptionNeedsCommittedSafePoint,
    /// A stateless forward has no logical state, so no committed safe point resumes it.
    StatelessWorkloadHasNoCommittedSafePoint,
    /// The backend did not declare the safe point the interruption named.
    BackendSafePointNotDeclared,
    /// The safe point belongs to another request.
    SafePointForAnotherRequest,
    /// Nothing was preempted, so nothing resumes.
    NotPreempted,

    // ---- fairness -------------------------------------------------------------------------
    /// A tenant declared with a weight of nothing gets no share, which is not a share policy.
    FairnessWeightIsZero {
        tenant: TenantId,
    },
    /// A tenant nobody declared.
    UnknownTenant {
        tenant: TenantId,
    },
    /// The measuring window is empty, so no share is defined.
    FairnessWindowIsEmpty,

    // ---- cost model -----------------------------------------------------------------------
    /// An update carrying another schema version.
    CostModelSchemaMismatch {
        expected: u32,
        found: u32,
    },
    /// Fewer observations than the policy needs to be robust to one anomaly.
    CalibrationSampleTooSmall {
        observed: usize,
        required: usize,
    },
    /// An observation of an axis this batch is not about.
    CalibrationAxisMismatch {
        expected: CostAxis,
        found: CostAxis,
    },
    /// A cost model declared with one axis given twice.
    CalibrationAxisRepeated {
        axis: CostAxis,
    },
    /// A cost model declared with an axis missing. A coefficient nobody declared would be zero by
    /// omission, and an axis that silently costs nothing is a candidate that looks free.
    CalibrationAxisAbsent {
        axis: CostAxis,
    },
    /// Two weighted costs taken at different points of their estimates. A median and a tail are not
    /// two values of one quantity, so comparing them is the defect rather than the answer.
    CostPointsDiffer {
        expected: CostPoint,
        found: CostPoint,
    },
    /// Two weighted costs taken under two revisions of one cost model. The coefficients moved
    /// between them, so the two numbers order candidates on two different scales.
    CostModelRevisionsDiffer {
        expected: u64,
        found: u64,
    },
    /// A distribution whose quantiles are out of order.
    DistributionNotOrdered,
    /// A resource charge counted in the wrong unit: endurance in bytes, or staging in write units.
    ResourceCostInWrongUnit {
        axis: CostAxis,
        expected: ResourceUnit,
        found: ResourceUnit,
    },
    /// One bandwidth domain named twice in an estimate. Two loads on one domain are a double
    /// count, and adding them here would hide it.
    BandwidthDomainNamedTwice {
        domain: BandwidthDomainId,
    },
    /// One contention domain named twice in an estimate.
    ContentionDomainNamedTwice {
        domain: ContentionDomainId,
    },
    /// An axis whose declared shape and the field it maps to disagree. It is a refusal rather than
    /// an assertion so that a divergence between the two is a value a test can observe.
    AxisShapeDisagrees {
        axis: CostAxis,
    },
    /// A confidence outside zero to one, or not a number at all.
    ConfidenceOutOfRange,
    /// A per-mille share above one thousand.
    ShareOutOfRange {
        per_mille: u32,
    },

    /// A refusal from `tenta-core-types` — an identity, a counter or a hash domain.
    Core(CoreError),
    /// The isolation decision refused. The decision itself is `tenta-security`'s
    /// [`tenta_security::admit_isolation`]; this crate calls it rather than restating it, and
    /// carries its refusal whole so a caller can still match on which rule said no.
    Isolation(Box<SecurityRefusal>),
    /// A refusal from the state runtime — a transcode path that does not exist, a lossy edge with
    /// no contract.
    State(Box<StateRefusal>),
    /// A refusal from the executor — a batch mutation the registry would not apply.
    Executor(Box<ExecutorRefusal>),
    /// A refusal from the plan crate — a stale counter observation, a change that is not a change.
    Plan(Box<PlanRefusal>),
    /// A refusal from the cache capacity descriptor — a locality longer than the cache.
    Capacity(CapacityRefusal),
}

impl fmt::Display for SchedulerRefusal {
    #[allow(clippy::too_many_lines)]
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownVariant { subject } => write!(formatter, "unknown {subject}"),
            Self::ZeroWorkId => {
                formatter.write_str("work identity is zero, which is the vacant slot")
            }
            Self::Overflow { site } => write!(formatter, "{site} does not fit"),
            Self::GroupingIncompatible { incompatibility } => {
                write!(
                    formatter,
                    "requests cannot share a batch: {incompatibility}"
                )
            }
            Self::GroupingKeyDomainMismatch { field } => write!(
                formatter,
                "the grouping key's `{field}` carries a hash from another domain"
            ),
            Self::ObjectiveDimensionMissing { dimension } => {
                write!(formatter, "no weight declared for {dimension}")
            }
            Self::ObjectiveDimensionRepeated { dimension } => {
                write!(formatter, "two weights declared for {dimension}")
            }
            Self::MeritMissing { dimension } => write!(formatter, "no merit given for {dimension}"),
            Self::MeritRepeated { dimension } => {
                write!(formatter, "two merits given for {dimension}")
            }
            Self::ObjectiveWeightsVersionMismatch { expected, found } => write!(
                formatter,
                "objective weights are version {found}, and the policy is pinned to {expected}"
            ),
            Self::CandidateEliminated { constraint } => {
                write!(formatter, "candidate eliminated by {constraint}")
            }
            Self::NoAdmissibleCandidate => {
                formatter.write_str("no candidate survived the hard constraints")
            }
            Self::BudgetExhausted {
                kind,
                requested,
                available,
            } => write!(
                formatter,
                "the {kind} budget has {available} left and {requested} were asked for"
            ),
            Self::BudgetIsEmpty { kind } => write!(formatter, "the {kind} budget has no capacity"),
            Self::ReservationIncomplete { kind } => {
                write!(formatter, "the reservation is missing {kind}")
            }
            Self::ReservationRepeated { kind } => {
                write!(formatter, "the reservation names {kind} twice")
            }
            Self::UnknownReservationTicket { ticket } => {
                write!(
                    formatter,
                    "reservation {ticket} was never issued by this ledger"
                )
            }
            Self::NoGuaranteedPathToInUse => {
                formatter.write_str("no guaranteed transcode path reaches a local in-use profile")
            }
            Self::ResidencyTargetIsNotInUse => {
                formatter.write_str("the residency requirement's target phase is not in-use")
            }
            Self::HotTierWouldDrain {
                free_blocks,
                projected_blocks,
            } => write!(
                formatter,
                "the hot tier has {free_blocks} blocks free and {projected_blocks} are projected before the deadline"
            ),
            Self::ServiceClassNotReduced { from, to } => write!(
                formatter,
                "a reduction from {from} to {to} does not reduce the service class"
            ),
            Self::BudgetLedgerPoisoned => {
                formatter.write_str("the budget ledger is poisoned and admits nothing further")
            }
            Self::BatchMutationNotAdmitted { kind } => {
                write!(formatter, "the backend does not admit a {kind} mutation")
            }
            Self::BatchIsFull { cardinality } => {
                write!(formatter, "the batch already holds {cardinality} requests")
            }
            Self::NotInBatch { work } => write!(formatter, "work {work} is not in the batch"),
            Self::AlreadyInBatch { work } => {
                write!(formatter, "work {work} is already in the batch")
            }
            Self::ChangeRequiresNewEpoch { kind } => write!(
                formatter,
                "a {kind} change publishes a new plan epoch and cannot be a generation bump"
            ),
            Self::ChangeDoesNotRequireNewEpoch { kind } => write!(
                formatter,
                "a {kind} change moves only the binding generation and does not open an epoch"
            ),
            Self::ChangeMovesNoCounter { kind } => write!(
                formatter,
                "a {kind} change moves neither counter and is resolved per submit"
            ),
            Self::EpochPhaseMismatch { expected, found } => write!(
                formatter,
                "the epoch protocol is {found} and this step needs {expected}"
            ),
            Self::EpochNotDrained { events, leases } => write!(
                formatter,
                "the old epoch still holds {events} events and {leases} state read leases"
            ),
            Self::VariantNotPrepared => {
                formatter.write_str("the chosen variant is not one the catalogue prepared")
            }
            Self::RebindIsForAnotherEpoch {
                prepared_for,
                running,
            } => write!(
                formatter,
                "the rebind was prepared against epoch {prepared_for} and epoch {running} is running"
            ),
            Self::UnknownEpochWork => {
                formatter.write_str("the epoch never held that event or lease")
            }
            Self::EpochChangeSuppressed {
                since_ticks,
                window_ticks,
            } => write!(
                formatter,
                "{since_ticks} of the {window_ticks} hysteresis ticks have passed"
            ),
            Self::TickWentBackwards { observed, current } => write!(
                formatter,
                "tick {observed} is behind the current tick {current}"
            ),
            Self::HysteresisBandIsNotABand { enter, exit } => write!(
                formatter,
                "a band entering at {enter} per mille must leave below it, not at {exit}"
            ),
            Self::StatefulPreemptionNeedsCommittedSafePoint => formatter
                .write_str("a stateful workload is preempted only at a committed safe point"),
            Self::StatelessWorkloadHasNoCommittedSafePoint => formatter.write_str(
                "a stateless forward publishes no logical state and has no committed safe point",
            ),
            Self::BackendSafePointNotDeclared => {
                formatter.write_str("the backend did not declare that safe point")
            }
            Self::SafePointForAnotherRequest => {
                formatter.write_str("the committed safe point belongs to another request")
            }
            Self::NotPreempted => formatter.write_str("nothing was preempted"),
            Self::FairnessWeightIsZero { tenant } => {
                write!(formatter, "{tenant} was declared with a weight of zero")
            }
            Self::UnknownTenant { tenant } => write!(formatter, "{tenant} has no declared share"),
            Self::FairnessWindowIsEmpty => {
                formatter.write_str("no grant has been recorded, so no share is defined")
            }
            Self::CostModelSchemaMismatch { expected, found } => write!(
                formatter,
                "the cost model is schema {expected} and the update is schema {found}"
            ),
            Self::CalibrationSampleTooSmall { observed, required } => write!(
                formatter,
                "{observed} observations were offered and {required} are required"
            ),
            Self::CalibrationAxisMismatch { expected, found } => write!(
                formatter,
                "the batch calibrates {expected} and one observation is of {found}"
            ),
            Self::CalibrationAxisRepeated { axis } => {
                write!(formatter, "the cost model declares {axis} twice")
            }
            Self::CalibrationAxisAbsent { axis } => {
                write!(
                    formatter,
                    "the cost model declares no coefficient for {axis}"
                )
            }
            Self::CostPointsDiffer { expected, found } => write!(
                formatter,
                "a cost taken at the {expected} cannot be compared with one taken at the {found}"
            ),
            Self::CostModelRevisionsDiffer { expected, found } => write!(
                formatter,
                "a cost from revision {expected} cannot be compared with one from revision {found}"
            ),
            Self::DistributionNotOrdered => {
                formatter.write_str("a distribution's median, tail and worst case are out of order")
            }
            Self::ResourceCostInWrongUnit {
                axis,
                expected,
                found,
            } => write!(
                formatter,
                "the {axis} charge is counted in {found} and belongs in {expected}"
            ),
            Self::BandwidthDomainNamedTwice { domain } => {
                write!(formatter, "{domain} is named twice in one estimate")
            }
            Self::ContentionDomainNamedTwice { domain } => {
                write!(formatter, "{domain} is named twice in one estimate")
            }
            Self::AxisShapeDisagrees { axis } => write!(
                formatter,
                "the {axis} axis declares one shape and holds another"
            ),
            Self::ConfidenceOutOfRange => {
                formatter.write_str("confidence is not a number between zero and one")
            }
            Self::ShareOutOfRange { per_mille } => {
                write!(formatter, "{per_mille} per mille is more than the whole")
            }
            Self::Core(error) => write!(formatter, "{error}"),
            Self::Isolation(refusal) => write!(formatter, "{refusal}"),
            Self::State(refusal) => write!(formatter, "{refusal}"),
            Self::Executor(refusal) => write!(formatter, "{refusal}"),
            Self::Plan(refusal) => write!(formatter, "{refusal}"),
            Self::Capacity(refusal) => write!(formatter, "{refusal}"),
        }
    }
}

impl Error for SchedulerRefusal {}

impl From<CoreError> for SchedulerRefusal {
    fn from(error: CoreError) -> Self {
        Self::Core(error)
    }
}

impl From<SecurityRefusal> for SchedulerRefusal {
    fn from(refusal: SecurityRefusal) -> Self {
        Self::Isolation(Box::new(refusal))
    }
}

impl From<StateRefusal> for SchedulerRefusal {
    fn from(refusal: StateRefusal) -> Self {
        Self::State(Box::new(refusal))
    }
}

impl From<ExecutorRefusal> for SchedulerRefusal {
    fn from(refusal: ExecutorRefusal) -> Self {
        Self::Executor(Box::new(refusal))
    }
}

impl From<PlanRefusal> for SchedulerRefusal {
    fn from(refusal: PlanRefusal) -> Self {
        Self::Plan(Box::new(refusal))
    }
}

impl From<CapacityRefusal> for SchedulerRefusal {
    fn from(refusal: CapacityRefusal) -> Self {
        Self::Capacity(refusal)
    }
}
