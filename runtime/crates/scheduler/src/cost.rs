// =============================================================================
// File: cost.rs
// Description: Chapter 24's cost estimate: a distribution per axis, two resource charges, the
//              shared-domain loads a naive sum would ignore, and the confidence it all carries.
// Example: estimate.axis(CostAxis::Compute)?
// =============================================================================

//! Chapter 24: *cost is a distribution and not a single number. The planner accounts for tail
//! latency and uncertainty. Domain loads prevent naively summing the bandwidth of a CPU, GPU and
//! NPU that share one DRAM or one interconnect.*
//!
//! Three things follow, and each is a type rather than a convention.
//!
//! **A cost has a tail.** [`Distribution`] carries a median, a tail and a worst case, in that
//! order, checked. A planner that could only read one number could not account for tail latency,
//! and one that could read three unordered numbers would not know which was which.
//!
//! **A shared domain is charged, not summed.** [`PredictedBandwidthLoad`] and
//! [`PredictedContentionLoad`] name a domain from `tenta-device`'s topology and a predicted share
//! of it. They are deliberately *not* `tenta-telemetry`'s `DomainLoad`: that one carries a
//! `Recorded<PercentBusy>`, which is a measurement, and an estimate that presented itself as a
//! measurement would be the exact confusion `ADR-0003` exists to prevent.
//!
//! **The confidence travels with the estimate.** There is no default confidence. An estimate whose
//! confidence nobody set would be an estimate a planner trusted for no reason.
//!
//! The unit is `tenta_plan::CostUnits` — the structural unit the plan crate already defines.
//! Nothing here is seconds, bytes or joules, and nothing here is a measurement.

use crate::error::{OverflowSite, SchedulerRefusal, SchedulerResult, VariantSubject};
use std::collections::BTreeSet;
use std::fmt;
use tenta_device::topology::{BandwidthDomainId, ContentionDomainId};
use tenta_plan::CostUnits;

/// A share of something, in parts per thousand.
///
/// Integer rather than floating point: a share is compared, summed and stored, and three of those
/// are things a float does badly. Above one thousand is a refusal, because more than the whole of a
/// shared resource is not a prediction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LoadShare(u16);

impl LoadShare {
    pub const NONE: Self = Self(0);
    pub const WHOLE: Self = Self(1_000);

    pub fn per_mille(value: u32) -> SchedulerResult<Self> {
        if value > 1_000 {
            return Err(SchedulerRefusal::ShareOutOfRange { per_mille: value });
        }
        Ok(Self(u16::try_from(value).map_err(|_| {
            SchedulerRefusal::ShareOutOfRange { per_mille: value }
        })?))
    }

    #[must_use]
    pub const fn get(self) -> u16 {
        self.0
    }
}

impl fmt::Display for LoadShare {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}‰", self.0)
    }
}

/// How much an estimate is believed.
///
/// Chapter 24 declares it as a fraction, so it is one — but a checked one: not a number, below zero
/// and above one are all refusals, and there is no `Default`.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct Confidence(f32);

impl Confidence {
    pub fn new(value: f32) -> SchedulerResult<Self> {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(SchedulerRefusal::ConfidenceOutOfRange);
        }
        Ok(Self(value))
    }

    #[must_use]
    pub const fn get(self) -> f32 {
        self.0
    }
}

impl fmt::Display for Confidence {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "confidence {:.3}", self.0)
    }
}

/// One axis of the estimate as a distribution.
///
/// Three points, ordered. The order is checked at construction rather than assumed, so a caller
/// that filled the fields in the wrong order finds out here instead of producing a plan whose tail
/// is smaller than its median.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Distribution {
    median: CostUnits,
    tail: CostUnits,
    worst_case: CostUnits,
}

impl Distribution {
    /// Builds a distribution, refusing points that are out of order.
    pub fn of(median: CostUnits, tail: CostUnits, worst_case: CostUnits) -> SchedulerResult<Self> {
        if median > tail || tail > worst_case {
            return Err(SchedulerRefusal::DistributionNotOrdered);
        }
        Ok(Self {
            median,
            tail,
            worst_case,
        })
    }

    /// A degenerate distribution: one number, three times.
    ///
    /// It exists for an axis a candidate genuinely does not vary on, and it is spelled out at the
    /// call site so that a flat distribution is one somebody claimed rather than one that came from
    /// a field nobody filled.
    #[must_use]
    pub const fn flat(value: CostUnits) -> Self {
        Self {
            median: value,
            tail: value,
            worst_case: value,
        }
    }

    #[must_use]
    pub const fn median(self) -> CostUnits {
        self.median
    }

    /// The tail the planner accounts for.
    #[must_use]
    pub const fn tail(self) -> CostUnits {
        self.tail
    }

    #[must_use]
    pub const fn worst_case(self) -> CostUnits {
        self.worst_case
    }

    /// One named point of the distribution. Exhaustive, no wildcard.
    #[must_use]
    pub const fn at(self, point: CostPoint) -> CostUnits {
        match point {
            CostPoint::Median => self.median,
            CostPoint::Tail => self.tail,
            CostPoint::WorstCase => self.worst_case,
        }
    }
}

/// What a resource charge is counted in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResourceUnit {
    /// Bytes of staging memory.
    Bytes,
    /// Write units of a durable medium, which is what wears it out.
    MediumWriteUnits,
}

impl ResourceUnit {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bytes => "bytes",
            Self::MediumWriteUnits => "medium-write-units",
        }
    }
}

impl fmt::Display for ResourceUnit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A quantity of a resource, with the unit it is counted in.
///
/// Chapter 24 keeps these two fields out of the distributions on purpose: staging memory and medium
/// endurance are quantities a candidate consumes, not latencies it varies over, and giving them a
/// median and a tail would invent a spread nobody measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResourceCost {
    amount: u64,
    unit: ResourceUnit,
}

impl ResourceCost {
    #[must_use]
    pub const fn of(amount: u64, unit: ResourceUnit) -> Self {
        Self { amount, unit }
    }

    #[must_use]
    pub const fn amount(self) -> u64 {
        self.amount
    }

    #[must_use]
    pub const fn unit(self) -> ResourceUnit {
        self.unit
    }
}

impl fmt::Display for ResourceCost {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} {}", self.amount, self.unit)
    }
}

/// The predicted load a candidate puts on one shared-bandwidth domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PredictedBandwidthLoad {
    domain: BandwidthDomainId,
    share: LoadShare,
}

impl PredictedBandwidthLoad {
    #[must_use]
    pub const fn of(domain: BandwidthDomainId, share: LoadShare) -> Self {
        Self { domain, share }
    }

    #[must_use]
    pub const fn domain(self) -> BandwidthDomainId {
        self.domain
    }

    #[must_use]
    pub const fn share(self) -> LoadShare {
        self.share
    }
}

/// The predicted contention a candidate causes in one contention domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PredictedContentionLoad {
    domain: ContentionDomainId,
    share: LoadShare,
}

impl PredictedContentionLoad {
    #[must_use]
    pub const fn of(domain: ContentionDomainId, share: LoadShare) -> Self {
        Self { domain, share }
    }

    #[must_use]
    pub const fn domain(self) -> ContentionDomainId {
        self.domain
    }

    #[must_use]
    pub const fn share(self) -> LoadShare {
        self.share
    }
}

/// Every axis of chapter 24's estimate.
///
/// One enum over both shapes, because the calibration loop has to be able to name any of them and
/// two enums would be two lists that have to agree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CostAxis {
    Compute,
    Memory,
    Transfer,
    Synchronization,
    Network,
    Queue,
    CompileAmortized,
    StateTranscode,
    TierPrefetch,
    TierWriteback,
    PersistentIo,
    StorageEndurance,
    StagingMemory,
}

impl CostAxis {
    pub const ALL: &'static [Self] = &[
        Self::Compute,
        Self::Memory,
        Self::Transfer,
        Self::Synchronization,
        Self::Network,
        Self::Queue,
        Self::CompileAmortized,
        Self::StateTranscode,
        Self::TierPrefetch,
        Self::TierWriteback,
        Self::PersistentIo,
        Self::StorageEndurance,
        Self::StagingMemory,
    ];

    /// Whether this axis is a distribution or a resource charge.
    ///
    /// One definition of the split, used by [`CostEstimate::axis`]'s consumers and by the fold.
    /// `axis_shapes_match_the_fields` is the check that fails if this and the field it maps to ever
    /// disagree — the tree has been bitten by pairs kept in agreement by hand.
    #[must_use]
    pub const fn shape(self) -> AxisShape {
        match self {
            Self::Compute
            | Self::Memory
            | Self::Transfer
            | Self::Synchronization
            | Self::Network
            | Self::Queue
            | Self::CompileAmortized
            | Self::StateTranscode
            | Self::TierPrefetch
            | Self::TierWriteback
            | Self::PersistentIo => AxisShape::Distribution,
            Self::StorageEndurance | Self::StagingMemory => AxisShape::Resource,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Memory => "memory",
            Self::Transfer => "transfer",
            Self::Synchronization => "synchronization",
            Self::Network => "network",
            Self::Queue => "queue",
            Self::CompileAmortized => "compile-amortized",
            Self::StateTranscode => "state-transcode",
            Self::TierPrefetch => "tier-prefetch",
            Self::TierWriteback => "tier-writeback",
            Self::PersistentIo => "persistent-io",
            Self::StorageEndurance => "storage-endurance",
            Self::StagingMemory => "staging-memory",
        }
    }

    /// Reads an axis out of text. Unknown is a refusal, never a default.
    pub fn parse(text: &str) -> SchedulerResult<Self> {
        for axis in Self::ALL {
            if axis.as_str() == text {
                return Ok(*axis);
            }
        }
        Err(SchedulerRefusal::UnknownVariant {
            subject: VariantSubject::CostAxis,
        })
    }
}

impl fmt::Display for CostAxis {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Which point of a distribution a caller is asking about.
///
/// Chapter 24 says the planner accounts for tail latency, and a planner that could only read one
/// number could not. The point is an argument rather than a policy, so a report can say which one a
/// decision stood on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CostPoint {
    Median,
    Tail,
    WorstCase,
}

impl CostPoint {
    pub const ALL: &'static [Self] = &[Self::Median, Self::Tail, Self::WorstCase];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Median => "median",
            Self::Tail => "tail",
            Self::WorstCase => "worst-case",
        }
    }
}

impl fmt::Display for CostPoint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Which of the two shapes an axis has.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AxisShape {
    Distribution,
    Resource,
}

/// What one axis holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxisValue {
    Distribution(Distribution),
    Resource(ResourceCost),
}

impl AxisValue {
    /// The number at one point of the estimate.
    ///
    /// A resource charge has no spread, so every point of it is the same amount. That is not a
    /// missing value: staging bytes and medium write units are quantities a candidate consumes, and
    /// giving them a tail would invent one nobody measured.
    #[must_use]
    pub const fn at(self, point: CostPoint) -> CostUnits {
        match self {
            Self::Distribution(distribution) => distribution.at(point),
            Self::Resource(resource) => CostUnits::new(resource.amount()),
        }
    }

    /// Which shape this value has, so it can be compared against what the axis declared.
    #[must_use]
    pub const fn shape(self) -> AxisShape {
        match self {
            Self::Distribution(_) => AxisShape::Distribution,
            Self::Resource(_) => AxisShape::Resource,
        }
    }
}

/// Everything a caller supplies to build an estimate.
///
/// Sixteen fields, which is exactly why it is a struct: sixteen positional arguments of which
/// eleven are distributions is a call site where any two of them can be swapped in silence.
#[derive(Clone, Debug, PartialEq)]
pub struct CostEstimateDraft {
    pub compute: Distribution,
    pub memory: Distribution,
    pub transfer: Distribution,
    pub synchronization: Distribution,
    pub network: Distribution,
    pub queue: Distribution,
    pub compile_amortized: Distribution,
    pub state_transcode: Distribution,
    pub tier_prefetch: Distribution,
    pub tier_writeback: Distribution,
    pub persistent_io: Distribution,
    pub storage_endurance: ResourceCost,
    pub staging_memory: ResourceCost,
    pub bandwidth_domains: Vec<PredictedBandwidthLoad>,
    pub contention_domains: Vec<PredictedContentionLoad>,
    pub confidence: Confidence,
}

/// Chapter 24's cost estimate.
#[derive(Clone, Debug, PartialEq)]
pub struct CostEstimate {
    compute: Distribution,
    memory: Distribution,
    transfer: Distribution,
    synchronization: Distribution,
    network: Distribution,
    queue: Distribution,
    compile_amortized: Distribution,
    state_transcode: Distribution,
    tier_prefetch: Distribution,
    tier_writeback: Distribution,
    persistent_io: Distribution,
    storage_endurance: ResourceCost,
    staging_memory: ResourceCost,
    bandwidth_domains: Vec<PredictedBandwidthLoad>,
    contention_domains: Vec<PredictedContentionLoad>,
    confidence: Confidence,
}

impl CostEstimate {
    /// Builds an estimate, refusing three things a struct literal would admit.
    ///
    /// The two resource charges have to be in the unit their field is about: endurance wears a
    /// medium out in write units and staging occupies bytes, and a swap would be two numbers in
    /// each other's place with nothing to notice it.
    ///
    /// A domain named twice is refused in both lists. Two loads on one domain are a load somebody
    /// meant to add up, and adding them here would hide the double count.
    pub fn new(draft: CostEstimateDraft) -> SchedulerResult<Self> {
        for (charge, axis, expected) in [
            (
                draft.storage_endurance,
                CostAxis::StorageEndurance,
                ResourceUnit::MediumWriteUnits,
            ),
            (
                draft.staging_memory,
                CostAxis::StagingMemory,
                ResourceUnit::Bytes,
            ),
        ] {
            if charge.unit() != expected {
                return Err(SchedulerRefusal::ResourceCostInWrongUnit {
                    axis,
                    expected,
                    found: charge.unit(),
                });
            }
        }
        let mut bandwidth_seen = BTreeSet::new();
        for load in &draft.bandwidth_domains {
            if !bandwidth_seen.insert(load.domain()) {
                return Err(SchedulerRefusal::BandwidthDomainNamedTwice {
                    domain: load.domain(),
                });
            }
        }
        let mut contention_seen = BTreeSet::new();
        for load in &draft.contention_domains {
            if !contention_seen.insert(load.domain()) {
                return Err(SchedulerRefusal::ContentionDomainNamedTwice {
                    domain: load.domain(),
                });
            }
        }
        Ok(Self {
            compute: draft.compute,
            memory: draft.memory,
            transfer: draft.transfer,
            synchronization: draft.synchronization,
            network: draft.network,
            queue: draft.queue,
            compile_amortized: draft.compile_amortized,
            state_transcode: draft.state_transcode,
            tier_prefetch: draft.tier_prefetch,
            tier_writeback: draft.tier_writeback,
            persistent_io: draft.persistent_io,
            storage_endurance: draft.storage_endurance,
            staging_memory: draft.staging_memory,
            bandwidth_domains: draft.bandwidth_domains,
            contention_domains: draft.contention_domains,
            confidence: draft.confidence,
        })
    }

    /// What one axis holds. Exhaustive over [`CostAxis`], no wildcard: an axis added without a
    /// field does not compile.
    #[must_use]
    pub const fn axis(&self, axis: CostAxis) -> AxisValue {
        match axis {
            CostAxis::Compute => AxisValue::Distribution(self.compute),
            CostAxis::Memory => AxisValue::Distribution(self.memory),
            CostAxis::Transfer => AxisValue::Distribution(self.transfer),
            CostAxis::Synchronization => AxisValue::Distribution(self.synchronization),
            CostAxis::Network => AxisValue::Distribution(self.network),
            CostAxis::Queue => AxisValue::Distribution(self.queue),
            CostAxis::CompileAmortized => AxisValue::Distribution(self.compile_amortized),
            CostAxis::StateTranscode => AxisValue::Distribution(self.state_transcode),
            CostAxis::TierPrefetch => AxisValue::Distribution(self.tier_prefetch),
            CostAxis::TierWriteback => AxisValue::Distribution(self.tier_writeback),
            CostAxis::PersistentIo => AxisValue::Distribution(self.persistent_io),
            CostAxis::StorageEndurance => AxisValue::Resource(self.storage_endurance),
            CostAxis::StagingMemory => AxisValue::Resource(self.staging_memory),
        }
    }

    #[must_use]
    pub fn bandwidth_domains(&self) -> &[PredictedBandwidthLoad] {
        &self.bandwidth_domains
    }

    #[must_use]
    pub fn contention_domains(&self) -> &[PredictedContentionLoad] {
        &self.contention_domains
    }

    #[must_use]
    pub const fn confidence(&self) -> Confidence {
        self.confidence
    }

    /// The sum of the medians over the eleven distribution axes.
    pub fn expected(&self) -> SchedulerResult<CostUnits> {
        self.fold(CostPoint::Median)
    }

    /// The sum of the tails — what a planner accounting for tail latency reads.
    pub fn tail(&self) -> SchedulerResult<CostUnits> {
        self.fold(CostPoint::Tail)
    }

    /// The sum of the worst cases.
    pub fn worst_case(&self) -> SchedulerResult<CostUnits> {
        self.fold(CostPoint::WorstCase)
    }

    /// The load this candidate would add to one bandwidth domain, or none if it names it not.
    #[must_use]
    pub fn bandwidth_load_on(&self, domain: BandwidthDomainId) -> Option<LoadShare> {
        self.bandwidth_domains
            .iter()
            .find(|load| load.domain() == domain)
            .map(|load| load.share())
    }

    /// The contention this candidate would add to one contention domain.
    #[must_use]
    pub fn contention_load_on(&self, domain: ContentionDomainId) -> Option<LoadShare> {
        self.contention_domains
            .iter()
            .find(|load| load.domain() == domain)
            .map(|load| load.share())
    }

    /// Sums one point of every distribution axis.
    ///
    /// The axes come from [`CostAxis::shape`] rather than from a second list, and an axis whose
    /// declared shape does not match the field it maps to is a refusal rather than a silently
    /// skipped term.
    fn fold(&self, point: CostPoint) -> SchedulerResult<CostUnits> {
        let mut total = 0_u64;
        for axis in CostAxis::ALL {
            if axis.shape() != AxisShape::Distribution {
                continue;
            }
            let AxisValue::Distribution(distribution) = self.axis(*axis) else {
                return Err(SchedulerRefusal::AxisShapeDisagrees { axis: *axis });
            };
            total = total.checked_add(distribution.at(point).get()).ok_or(
                SchedulerRefusal::Overflow {
                    site: OverflowSite::CostTotal,
                },
            )?;
        }
        Ok(CostUnits::new(total))
    }
}
