// =============================================================================
// File: objective.rs
// Description: Chapter 23's configurable objective: ten explicit weights, and hard constraints that
//              eliminate rather than weigh.
// Example: match objective.evaluate(&candidate)? { Verdict::Eliminated(c) => .., Verdict::Admissible(s) => .. }
// =============================================================================

//! Chapter 23: *the scheduler optimises a configurable objective covering throughput, TTFT, ITL,
//! deadline, fairness, memory, energy, devices, network and cache locality. The objective has
//! explicit weights and hard constraints.*
//!
//! The last sentence is two requirements, and the second is the one that is easy to get wrong. A
//! hard constraint implemented as a very large weight is not a constraint: some other weight is
//! eventually larger, and the candidate that violates it wins. So there is no number here that a
//! violation contributes. [`ObjectiveFunction::evaluate`] answers [`Verdict::Eliminated`] carrying
//! the constraint, and a [`ScoreBreakdown`] is only reachable through [`Verdict::Admissible`] —
//! there is no public function that scores a candidate without asking about its constraints first.
//!
//! The weights are versioned and complete. [`ObjectiveWeights::declared`] walks
//! [`ObjectiveDimension::ALL`] and refuses the first dimension nobody weighted, so a configuration
//! that silently dropped a dimension does not exist. And the score comes back broken down per
//! dimension, because a decision nobody can decompose is a decision nobody can debug — which is how
//! a fairness regression becomes invisible.

use crate::error::{OverflowSite, SchedulerRefusal, SchedulerResult, VariantSubject};
use crate::grouping::GroupingIncompatibility;
use std::collections::BTreeMap;
use std::fmt;
use tenta_core_types::{DeviceId, SecurityContextId, TenantId};
use tenta_ir::RegionId;
use tenta_memory::EventId;
use tenta_plan::CostUnits;

/// The ten dimensions chapter 23 names, in the order it names them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ObjectiveDimension {
    Throughput,
    TimeToFirstToken,
    InterTokenLatency,
    Deadline,
    Fairness,
    Memory,
    Energy,
    Device,
    Network,
    CacheLocality,
}

impl ObjectiveDimension {
    pub const ALL: &'static [Self] = &[
        Self::Throughput,
        Self::TimeToFirstToken,
        Self::InterTokenLatency,
        Self::Deadline,
        Self::Fairness,
        Self::Memory,
        Self::Energy,
        Self::Device,
        Self::Network,
        Self::CacheLocality,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Throughput => "throughput",
            Self::TimeToFirstToken => "time-to-first-token",
            Self::InterTokenLatency => "inter-token-latency",
            Self::Deadline => "deadline",
            Self::Fairness => "fairness",
            Self::Memory => "memory",
            Self::Energy => "energy",
            Self::Device => "device",
            Self::Network => "network",
            Self::CacheLocality => "cache-locality",
        }
    }

    /// Whether a larger merit on this dimension makes a candidate better or worse.
    ///
    /// Derived per dimension rather than declared per configuration, so a weight set cannot invert
    /// what a dimension means. It is exhaustive and has no wildcard: a dimension added without a
    /// sense does not compile.
    #[must_use]
    pub const fn sense(self) -> ObjectiveSense {
        match self {
            // More work done, more of the prefix already computed, and a larger fairness deficit
            // are all reasons to run this candidate.
            Self::Throughput | Self::Fairness | Self::CacheLocality => ObjectiveSense::Benefit,
            // Latency, deadline risk and every resource the candidate consumes are reasons not to.
            Self::TimeToFirstToken
            | Self::InterTokenLatency
            | Self::Deadline
            | Self::Memory
            | Self::Energy
            | Self::Device
            | Self::Network => ObjectiveSense::Penalty,
        }
    }

    /// Reads a dimension out of text. Unknown is a refusal, never a default.
    pub fn parse(text: &str) -> SchedulerResult<Self> {
        for dimension in Self::ALL {
            if dimension.as_str() == text {
                return Ok(*dimension);
            }
        }
        Err(SchedulerRefusal::UnknownVariant {
            subject: VariantSubject::ObjectiveDimension,
        })
    }
}

impl fmt::Display for ObjectiveDimension {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Which way a dimension points.
///
/// Named `Benefit`/`Penalty` rather than reusing a larger-is-better vocabulary, because this is a
/// different question from `tenta-telemetry`'s: that one is derived from a metric's *unit*, this one
/// from what the objective is trying to do with the dimension.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ObjectiveSense {
    Benefit,
    Penalty,
}

impl ObjectiveSense {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Benefit => "benefit",
            Self::Penalty => "penalty",
        }
    }
}

impl fmt::Display for ObjectiveSense {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The version of a weight set.
///
/// Chapter 23's objective has ten dimensions, and an objective nobody can reproduce is an objective
/// nobody can regress-test. The version travels with the weights and with every score they produce.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObjectiveWeightsVersion(u32);

impl ObjectiveWeightsVersion {
    #[must_use]
    pub const fn new(version: u32) -> Self {
        Self(version)
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for ObjectiveWeightsVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "weights v{}", self.0)
    }
}

/// The explicit weights, one per dimension, carrying the version they were configured under.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectiveWeights {
    version: ObjectiveWeightsVersion,
    weights: BTreeMap<ObjectiveDimension, u32>,
}

impl ObjectiveWeights {
    /// Declares the weights, refusing the first dimension that is absent or weighted twice.
    ///
    /// There is no `Default` and no partial constructor. A dimension nobody weighted would be
    /// weighted zero by omission, and a dimension weighted zero by omission is a dimension that
    /// silently stopped mattering.
    pub fn declared(
        version: ObjectiveWeightsVersion,
        entries: &[(ObjectiveDimension, u32)],
    ) -> SchedulerResult<Self> {
        let mut weights = BTreeMap::new();
        for (dimension, weight) in entries {
            if weights.insert(*dimension, *weight).is_some() {
                return Err(SchedulerRefusal::ObjectiveDimensionRepeated {
                    dimension: *dimension,
                });
            }
        }
        for dimension in ObjectiveDimension::ALL {
            if !weights.contains_key(dimension) {
                return Err(SchedulerRefusal::ObjectiveDimensionMissing {
                    dimension: *dimension,
                });
            }
        }
        Ok(Self { version, weights })
    }

    #[must_use]
    pub const fn version(&self) -> ObjectiveWeightsVersion {
        self.version
    }

    /// The weight of one dimension.
    pub fn weight_of(&self, dimension: ObjectiveDimension) -> SchedulerResult<u32> {
        self.weights
            .get(&dimension)
            .copied()
            .ok_or(SchedulerRefusal::ObjectiveDimensionMissing { dimension })
    }

    /// Refuses weights configured under another version.
    ///
    /// A policy pins the version it was written against; applying a differently versioned set to it
    /// is a configuration mistake, not a silent re-interpretation of ten numbers.
    pub fn require_version(&self, expected: ObjectiveWeightsVersion) -> SchedulerResult<()> {
        if self.version != expected {
            return Err(SchedulerRefusal::ObjectiveWeightsVersionMismatch {
                expected: expected.get(),
                found: self.version.get(),
            });
        }
        Ok(())
    }
}

/// **One merit slot a dimension, in [`ObjectiveDimension::ALL`]'s order** (TF-P02-026, 128
/// clients): the merits were a `BTreeMap`, and building, cloning and completing one per candidate
/// per grant was the serving loop's largest cost at 128 seats (a quarter of its CPU, measured with
/// `perf`), for a set of ten fixed keys. The slots answer exactly what the map answered.
type MeritSlots = [Option<CostUnits>; ObjectiveDimension::ALL.len()];

/// The slot of `dimension`: its place in [`ObjectiveDimension::ALL`], which is its declaration
/// order (`objective_dimension_slots_follow_all` holds the two together).
const fn slot_of(dimension: ObjectiveDimension) -> usize {
    dimension as usize
}

/// What one candidate is worth on each dimension, before any weight is applied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateMerits {
    merits: MeritSlots,
}

impl CandidateMerits {
    /// Records the merits, refusing the first dimension that is absent or given twice.
    pub fn measured(entries: &[(ObjectiveDimension, CostUnits)]) -> SchedulerResult<Self> {
        let mut merits: MeritSlots = [None; ObjectiveDimension::ALL.len()];
        for (dimension, merit) in entries {
            if merits[slot_of(*dimension)].replace(*merit).is_some() {
                return Err(SchedulerRefusal::MeritRepeated {
                    dimension: *dimension,
                });
            }
        }
        for dimension in ObjectiveDimension::ALL {
            if merits[slot_of(*dimension)].is_none() {
                return Err(SchedulerRefusal::MeritMissing {
                    dimension: *dimension,
                });
            }
        }
        Ok(Self { merits })
    }

    /// Every dimension at zero — the shape a test starts from before setting the one it is about.
    ///
    /// Not a `Default`: it is spelled out at the call site, so a merit set that is all zeros is one
    /// somebody wrote rather than one somebody forgot.
    #[must_use]
    pub fn zeroed() -> Self {
        Self {
            merits: [Some(CostUnits::ZERO); ObjectiveDimension::ALL.len()],
        }
    }

    /// Sets one dimension.
    #[must_use]
    pub fn with(mut self, dimension: ObjectiveDimension, merit: CostUnits) -> Self {
        self.merits[slot_of(dimension)] = Some(merit);
        self
    }

    pub fn merit_of(&self, dimension: ObjectiveDimension) -> SchedulerResult<CostUnits> {
        self.merits[slot_of(dimension)].ok_or(SchedulerRefusal::MeritMissing { dimension })
    }
}

/// Every merit except the fairness one.
///
/// The fairness merit is not the caller's to give: it is the deficit
/// [`crate::fairness::FairnessLedger`] measures, and a caller that could supply its own would be
/// able to declare itself starved. So the type has no slot for it, the constructor refuses one, and
/// [`crate::scheduler::OnlineScheduler`] is what completes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartialMerits {
    merits: MeritSlots,
}

impl PartialMerits {
    /// Records the nine merits, refusing the fairness one and refusing any of the nine that is
    /// absent or given twice.
    pub fn measured(entries: &[(ObjectiveDimension, CostUnits)]) -> SchedulerResult<Self> {
        let mut merits: MeritSlots = [None; ObjectiveDimension::ALL.len()];
        for (dimension, merit) in entries {
            if *dimension == ObjectiveDimension::Fairness {
                return Err(SchedulerRefusal::MeritRepeated {
                    dimension: *dimension,
                });
            }
            if merits[slot_of(*dimension)].replace(*merit).is_some() {
                return Err(SchedulerRefusal::MeritRepeated {
                    dimension: *dimension,
                });
            }
        }
        for dimension in ObjectiveDimension::ALL {
            if *dimension == ObjectiveDimension::Fairness {
                continue;
            }
            if merits[slot_of(*dimension)].is_none() {
                return Err(SchedulerRefusal::MeritMissing {
                    dimension: *dimension,
                });
            }
        }
        Ok(Self { merits })
    }

    /// The nine at zero.
    #[must_use]
    pub fn zeroed() -> Self {
        let mut merits = [Some(CostUnits::ZERO); ObjectiveDimension::ALL.len()];
        merits[slot_of(ObjectiveDimension::Fairness)] = None;
        Self { merits }
    }

    /// Sets one of the nine, refusing the fairness dimension.
    pub fn with(
        mut self,
        dimension: ObjectiveDimension,
        merit: CostUnits,
    ) -> SchedulerResult<Self> {
        if dimension == ObjectiveDimension::Fairness {
            return Err(SchedulerRefusal::MeritRepeated { dimension });
        }
        self.merits[slot_of(dimension)] = Some(merit);
        Ok(self)
    }

    /// Completes the set with the measured fairness deficit.
    pub(crate) fn complete(&self, fairness: CostUnits) -> SchedulerResult<CandidateMerits> {
        let mut merits = self.merits;
        merits[slot_of(ObjectiveDimension::Fairness)] = Some(fairness);
        // the nine were checked at `measured`; the completed ten are checked again, as the map's
        // completion went through `CandidateMerits::measured`
        for dimension in ObjectiveDimension::ALL {
            if merits[slot_of(*dimension)].is_none() {
                return Err(SchedulerRefusal::MeritMissing {
                    dimension: *dimension,
                });
            }
        }
        Ok(CandidateMerits { merits })
    }
}

/// The kind of a hard constraint, without its payload.
///
/// Its only reason to exist is the completeness test: a set of kinds is comparable to the set of
/// variants and a payload is not.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HardConstraintKind {
    NoAdmissibleDevice,
    DeviceNotAdmissible,
    DeadlineAlreadyMissed,
    MemoryBudgetExceeded,
    SecurityContextWouldMix,
    NoGuaranteedPathToInUse,
    HotTierWouldDrain,
    FairnessFloorBreached,
    GroupingIncompatible,
    DependencyNotSettled,
    RegionOutsidePublishedPlan,
}

impl HardConstraintKind {
    pub const ALL: &'static [Self] = &[
        Self::NoAdmissibleDevice,
        Self::DeviceNotAdmissible,
        Self::DeadlineAlreadyMissed,
        Self::MemoryBudgetExceeded,
        Self::SecurityContextWouldMix,
        Self::NoGuaranteedPathToInUse,
        Self::HotTierWouldDrain,
        Self::FairnessFloorBreached,
        Self::GroupingIncompatible,
        Self::DependencyNotSettled,
        Self::RegionOutsidePublishedPlan,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoAdmissibleDevice => "no-admissible-device",
            Self::DeviceNotAdmissible => "device-not-admissible",
            Self::DeadlineAlreadyMissed => "deadline-already-missed",
            Self::MemoryBudgetExceeded => "memory-budget-exceeded",
            Self::SecurityContextWouldMix => "security-context-would-mix",
            Self::NoGuaranteedPathToInUse => "no-guaranteed-path-to-in-use",
            Self::HotTierWouldDrain => "hot-tier-would-drain",
            Self::FairnessFloorBreached => "fairness-floor-breached",
            Self::GroupingIncompatible => "grouping-incompatible",
            Self::DependencyNotSettled => "dependency-not-settled",
            Self::RegionOutsidePublishedPlan => "region-outside-published-plan",
        }
    }
}

impl fmt::Display for HardConstraintKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A constraint whose violation eliminates a candidate.
///
/// Deliberately not `#[non_exhaustive]` inside this crate's own matches, and deliberately carrying
/// its evidence: a constraint that reported only "violated" would leave chapter 32's requirement —
/// that the scheduler reports which condition constrained the decision — unsatisfiable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HardConstraint {
    /// The placement admits no device at all.
    NoAdmissibleDevice,
    /// The candidate's device is not one the work item admits.
    DeviceNotAdmissible { device: DeviceId },
    /// The deadline is already in the past.
    DeadlineAlreadyMissed,
    /// The memory the candidate needs is more than there is.
    MemoryBudgetExceeded { requested: u64, available: u64 },
    /// Two security contexts would end up in one execution.
    SecurityContextWouldMix {
        first: SecurityContextId,
        second: SecurityContextId,
    },
    /// Nothing in the transcode graph reaches a local in-use profile.
    NoGuaranteedPathToInUse,
    /// The hot tier would be emptied before the deadline.
    HotTierWouldDrain {
        free_blocks: u64,
        projected_blocks: u64,
    },
    /// Choosing this candidate would leave a tenant below its declared floor while that tenant has
    /// work of its own waiting.
    FairnessFloorBreached {
        tenant: TenantId,
        floor_per_mille: u16,
        share_per_mille: u16,
    },
    /// The candidate cannot be grouped with the batch it would join.
    GroupingIncompatible {
        incompatibility: Box<GroupingIncompatibility>,
    },
    /// One event the work item depends on has not been signalled yet.
    ///
    /// Chapter 23 gives the work item a `Vec<EventId>`, and the reason it is on the *scheduling*
    /// level rather than the executor's is that a step dispatched before its dependency is settled
    /// is a step the executor can only discover is unrunnable after it has taken the slot.
    DependencyNotSettled { event: EventId },
    /// The region this work names is not covered by the plan epoch the executor is running.
    ///
    /// Chapter 23.1: the executor runs exactly one published `PlanEpoch`. Granting work whose
    /// region that epoch does not cover would be asking it to run a second one.
    RegionOutsidePublishedPlan { region: RegionId },
}

impl HardConstraint {
    /// The kind of this constraint. Exhaustive, no wildcard.
    #[must_use]
    pub const fn kind(&self) -> HardConstraintKind {
        match self {
            Self::NoAdmissibleDevice => HardConstraintKind::NoAdmissibleDevice,
            Self::DeviceNotAdmissible { .. } => HardConstraintKind::DeviceNotAdmissible,
            Self::DeadlineAlreadyMissed => HardConstraintKind::DeadlineAlreadyMissed,
            Self::MemoryBudgetExceeded { .. } => HardConstraintKind::MemoryBudgetExceeded,
            Self::SecurityContextWouldMix { .. } => HardConstraintKind::SecurityContextWouldMix,
            Self::NoGuaranteedPathToInUse => HardConstraintKind::NoGuaranteedPathToInUse,
            Self::HotTierWouldDrain { .. } => HardConstraintKind::HotTierWouldDrain,
            Self::FairnessFloorBreached { .. } => HardConstraintKind::FairnessFloorBreached,
            Self::GroupingIncompatible { .. } => HardConstraintKind::GroupingIncompatible,
            Self::DependencyNotSettled { .. } => HardConstraintKind::DependencyNotSettled,
            Self::RegionOutsidePublishedPlan { .. } => {
                HardConstraintKind::RegionOutsidePublishedPlan
            }
        }
    }
}

impl fmt::Display for HardConstraint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdmissibleDevice => formatter.write_str("no admissible device"),
            Self::DeviceNotAdmissible { device } => {
                write!(formatter, "{device} is not admissible for this work")
            }
            Self::DeadlineAlreadyMissed => formatter.write_str("the deadline has passed"),
            Self::MemoryBudgetExceeded {
                requested,
                available,
            } => write!(
                formatter,
                "{requested} bytes are needed and {available} are free"
            ),
            Self::SecurityContextWouldMix { first, second } => write!(
                formatter,
                "batching {first} with {second} would mix security contexts"
            ),
            Self::NoGuaranteedPathToInUse => {
                formatter.write_str("no guaranteed path reaches a local in-use profile")
            }
            Self::HotTierWouldDrain {
                free_blocks,
                projected_blocks,
            } => write!(
                formatter,
                "the hot tier has {free_blocks} blocks free and {projected_blocks} are projected"
            ),
            Self::FairnessFloorBreached {
                tenant,
                floor_per_mille,
                share_per_mille,
            } => write!(
                formatter,
                "{tenant} holds {share_per_mille} per mille against a floor of {floor_per_mille}"
            ),
            Self::GroupingIncompatible { incompatibility } => {
                write!(formatter, "grouping is refused: {incompatibility}")
            }
            Self::DependencyNotSettled { event } => {
                write!(formatter, "{event} has not been signalled yet")
            }
            Self::RegionOutsidePublishedPlan { region } => write!(
                formatter,
                "{region} is not covered by the published plan epoch"
            ),
        }
    }
}

/// One candidate as the objective sees it: what it is worth, and what it violates.
///
/// The violations are a list rather than a boolean so that a report can name every condition,
/// and the elimination uses the first — which is the order the caller supplied, so the report is
/// stable rather than dependent on a map iteration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectiveCandidate {
    merits: CandidateMerits,
    violations: Vec<HardConstraint>,
}

impl ObjectiveCandidate {
    #[must_use]
    pub const fn of(merits: CandidateMerits) -> Self {
        Self {
            merits,
            violations: Vec::new(),
        }
    }

    /// Records a violated hard constraint.
    #[must_use]
    pub fn violating(mut self, constraint: HardConstraint) -> Self {
        self.violations.push(constraint);
        self
    }

    #[must_use]
    pub const fn merits(&self) -> &CandidateMerits {
        &self.merits
    }

    #[must_use]
    pub fn violations(&self) -> &[HardConstraint] {
        &self.violations
    }
}

/// One dimension's contribution to a score.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScoreContribution {
    dimension: ObjectiveDimension,
    merit: CostUnits,
    weight: u32,
    weighted: CostUnits,
}

impl ScoreContribution {
    #[must_use]
    pub const fn dimension(self) -> ObjectiveDimension {
        self.dimension
    }

    #[must_use]
    pub const fn merit(self) -> CostUnits {
        self.merit
    }

    #[must_use]
    pub const fn weight(self) -> u32 {
        self.weight
    }

    /// The merit times the weight, before the sense decides which side of the sum it lands on.
    #[must_use]
    pub const fn weighted(self) -> CostUnits {
        self.weighted
    }

    #[must_use]
    pub const fn sense(self) -> ObjectiveSense {
        self.dimension.sense()
    }
}

/// A score, decomposed.
///
/// Only reachable through [`Verdict::Admissible`]: there is no public function that produces one
/// for a candidate whose constraints nobody asked about.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScoreBreakdown {
    version: ObjectiveWeightsVersion,
    contributions: Vec<ScoreContribution>,
    benefit: CostUnits,
    penalty: CostUnits,
    total: CostUnits,
}

impl ScoreBreakdown {
    /// The weight version this score was taken under, so two scores from different configurations
    /// cannot be compared by accident.
    #[must_use]
    pub const fn version(&self) -> ObjectiveWeightsVersion {
        self.version
    }

    #[must_use]
    pub fn contributions(&self) -> &[ScoreContribution] {
        &self.contributions
    }

    #[must_use]
    pub const fn benefit(&self) -> CostUnits {
        self.benefit
    }

    #[must_use]
    pub const fn penalty(&self) -> CostUnits {
        self.penalty
    }

    /// The benefit less the penalty, saturating at zero.
    ///
    /// Saturating rather than signed for the same reason `RegionCostModel::evaluate` saturates: a
    /// penalty larger than every benefit is a candidate worth nothing, not a candidate worth an
    /// enormous negative number that wraps.
    #[must_use]
    pub const fn total(&self) -> CostUnits {
        self.total
    }
}

/// What the objective says about a candidate.
///
/// There is no ordering on this type. Comparing two verdicts would need an answer for "eliminated
/// against admissible", and every answer to that question is a way of letting a violated constraint
/// compete on the same scale as a weight.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// The candidate violated a hard constraint. No weight participates.
    Eliminated(HardConstraint),
    /// The candidate is legal, and this is what it scores.
    Admissible(ScoreBreakdown),
}

/// The configured objective.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectiveFunction {
    weights: ObjectiveWeights,
}

impl ObjectiveFunction {
    #[must_use]
    pub const fn new(weights: ObjectiveWeights) -> Self {
        Self { weights }
    }

    #[must_use]
    pub const fn weights(&self) -> &ObjectiveWeights {
        &self.weights
    }

    /// Judges one candidate.
    ///
    /// The constraints are read first and the weights are never reached if one is violated. That
    /// order is the whole mechanism: there is no arithmetic in which a violation participates, so
    /// there is no weight large enough to overcome one.
    pub fn evaluate(&self, candidate: &ObjectiveCandidate) -> SchedulerResult<Verdict> {
        if let Some(constraint) = candidate.violations().first() {
            return Ok(Verdict::Eliminated(constraint.clone()));
        }
        let mut contributions = Vec::with_capacity(ObjectiveDimension::ALL.len());
        let mut benefit = 0_u64;
        let mut penalty = 0_u64;
        for dimension in ObjectiveDimension::ALL {
            let merit = candidate.merits().merit_of(*dimension)?;
            let weight = self.weights.weight_of(*dimension)?;
            let weighted =
                merit
                    .get()
                    .checked_mul(u64::from(weight))
                    .ok_or(SchedulerRefusal::Overflow {
                        site: OverflowSite::ObjectiveScore,
                    })?;
            match dimension.sense() {
                ObjectiveSense::Benefit => {
                    benefit = benefit
                        .checked_add(weighted)
                        .ok_or(SchedulerRefusal::Overflow {
                            site: OverflowSite::ObjectiveScore,
                        })?;
                }
                ObjectiveSense::Penalty => {
                    penalty = penalty
                        .checked_add(weighted)
                        .ok_or(SchedulerRefusal::Overflow {
                            site: OverflowSite::ObjectiveScore,
                        })?;
                }
            }
            contributions.push(ScoreContribution {
                dimension: *dimension,
                merit,
                weight,
                weighted: CostUnits::new(weighted),
            });
        }
        Ok(Verdict::Admissible(ScoreBreakdown {
            version: self.weights.version(),
            contributions,
            benefit: CostUnits::new(benefit),
            penalty: CostUnits::new(penalty),
            total: CostUnits::new(benefit.saturating_sub(penalty)),
        }))
    }

    /// The best candidate, or a refusal naming that none survived.
    ///
    /// Ties go to the earlier candidate, so a selection over the same list is the same selection.
    pub fn select(
        &self,
        candidates: &[ObjectiveCandidate],
    ) -> SchedulerResult<(usize, ScoreBreakdown)> {
        let mut best: Option<(usize, ScoreBreakdown)> = None;
        for (index, candidate) in candidates.iter().enumerate() {
            let Verdict::Admissible(score) = self.evaluate(candidate)? else {
                continue;
            };
            let better = best
                .as_ref()
                .is_none_or(|(_, current)| score.total() > current.total());
            if better {
                best = Some((index, score));
            }
        }
        best.ok_or(SchedulerRefusal::NoAdmissibleCandidate)
    }
}

#[cfg(test)]
mod merit_slot_tests {
    use super::{CandidateMerits, ObjectiveDimension, PartialMerits, slot_of};
    use crate::error::SchedulerRefusal;
    use tenta_plan::CostUnits;

    /// **Each dimension's slot is its place in `ALL`**, so the slots answer what the map did: one
    /// merit a dimension, repeats and gaps refused, the fairness merit only by completion.
    /// **Mutation caught:** a slot rule that maps two dimensions to one slot, or a completion that
    /// forgets the fairness merit.
    #[test]
    fn objective_dimension_slots_follow_all() {
        for (index, dimension) in ObjectiveDimension::ALL.iter().enumerate() {
            assert_eq!(slot_of(*dimension), index, "{dimension:?}");
        }
        let nine: Vec<(ObjectiveDimension, CostUnits)> = ObjectiveDimension::ALL
            .iter()
            .filter(|dimension| **dimension != ObjectiveDimension::Fairness)
            .enumerate()
            .map(|(index, dimension)| (*dimension, CostUnits::new(index as u64 + 1)))
            .collect();
        let partial = PartialMerits::measured(&nine).expect("nine merits");
        let complete = partial.complete(CostUnits::new(77)).expect("completed");
        for (dimension, merit) in &nine {
            assert_eq!(complete.merit_of(*dimension), Ok(*merit));
        }
        assert_eq!(
            complete.merit_of(ObjectiveDimension::Fairness),
            Ok(CostUnits::new(77))
        );
        let mut repeated = nine.clone();
        repeated.push(nine[0]);
        assert!(matches!(
            PartialMerits::measured(&repeated),
            Err(SchedulerRefusal::MeritRepeated { .. })
        ));
        assert!(matches!(
            PartialMerits::measured(&nine[1..]),
            Err(SchedulerRefusal::MeritMissing { .. })
        ));
        assert!(matches!(
            CandidateMerits::measured(&nine),
            Err(SchedulerRefusal::MeritMissing {
                dimension: ObjectiveDimension::Fairness
            })
        ));
        assert_eq!(
            PartialMerits::zeroed()
                .complete(CostUnits::ZERO)
                .expect("zeroed"),
            CandidateMerits::zeroed()
        );
    }
}
