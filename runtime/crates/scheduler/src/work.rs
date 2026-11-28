// =============================================================================
// File: work.rs
// Description: Chapter 23's `WorkItem`, field for field, and the four small types its fields are
//              made of.
// Example: WorkItem::admitted(id, admission, region, deps, class, None, priority, placement, reservation)?
// =============================================================================

//! Chapter 23 gives the struct literally, and this is that struct with its fields private and one
//! checked constructor. Two of its fields carry a rule that is worth stating as the failure it
//! prevents.
//!
//! **The admission is moved in.** [`tenta_security::AdmissionBinding`] has no `Clone` and no
//! `Copy`, and [`WorkItem::admitted`] takes it by value, so one authorisation cannot end up on two
//! work items. The compilation that must fail is in the crate documentation; there is nothing here
//! that hands a reference to a token to somebody who could keep it.
//!
//! **The deadline is compared against a time the caller names.** The field is chapter 23's
//! `Option<Instant>`, and nothing in this crate reads a clock: every deadline question takes the
//! instant to compare against as an argument. A scheduler that read the clock inside its own
//! decision would produce a different decision on a replay of the same inputs.

use crate::error::{SchedulerRefusal, SchedulerResult, VariantSubject};
use crate::reservation::ResourceReservation;
use std::collections::BTreeSet;
use std::fmt;
use std::num::NonZeroU64;
use std::time::Instant;
use tenta_core_types::{DeviceId, SecurityContextId, TenantId};
use tenta_ir::RegionId;
use tenta_memory::EventId;
use tenta_security::AdmissionBinding;

/// One unit of work the online scheduler orders.
///
/// A nominal type over a non-zero number, for the reason every identity in this tree is: zero is
/// what an unwritten field reads back as, and a vacant slot must not answer as live work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkId(NonZeroU64);

impl WorkId {
    pub fn new(raw: u64) -> SchedulerResult<Self> {
        NonZeroU64::new(raw)
            .map(Self)
            .ok_or(SchedulerRefusal::ZeroWorkId)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for WorkId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "work:{}", self.0.get())
    }
}

/// What the request is latency-sensitive about.
///
/// Chapter 23 names throughput, TTFT and ITL among the objective's dimensions, and these are the
/// three answers to "which of them is this request's": the first token, the gap between tokens, or
/// neither. There is no fourth, no `Unknown` and no `Default` — an unknown class is a refusal,
/// because a class chosen by default is a service level nobody agreed to.
///
/// The derived `Ord` is declaration order and exists so a class can be a map key. It is **not** how
/// strong the promise is: that is [`Self::strength`], and every comparison that decides whether one
/// class is weaker than another goes through it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LatencyClass {
    /// The time to the first token is what the client sees.
    Interactive,
    /// The gap between tokens is what the client sees.
    Streaming,
    /// Neither; the request is measured by throughput.
    Batch,
}

impl LatencyClass {
    pub const ALL: &'static [Self] = &[Self::Interactive, Self::Streaming, Self::Batch];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Interactive => "interactive",
            Self::Streaming => "streaming",
            Self::Batch => "batch",
        }
    }

    /// How strong a promise this class is. Larger promises more.
    ///
    /// It exists so that a service-class reduction is checkable rather than claimed: chapter 24
    /// admits a request "at an explicitly weaker service class", and weaker has to be a comparison.
    #[must_use]
    pub const fn strength(self) -> u8 {
        match self {
            Self::Interactive => 3,
            Self::Streaming => 2,
            Self::Batch => 1,
        }
    }

    /// Reads a class out of untrusted text. Unknown is an error, never a default.
    pub fn parse(text: &str) -> SchedulerResult<Self> {
        for class in Self::ALL {
            if class.as_str() == text {
                return Ok(*class);
            }
        }
        Err(SchedulerRefusal::UnknownVariant {
            subject: VariantSubject::LatencyClass,
        })
    }
}

impl fmt::Display for LatencyClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The priority a work item carries.
///
/// Every `u16` is a priority, so there is nothing to refuse — but there is no `Default` either. A
/// priority is a decision, and a default one is a decision made by whoever forgot to make it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Priority(u16);

impl Priority {
    pub const LOWEST: Self = Self(0);
    pub const HIGHEST: Self = Self(u16::MAX);

    #[must_use]
    pub const fn new(value: u16) -> Self {
        Self(value)
    }

    #[must_use]
    pub const fn get(self) -> u16 {
        self.0
    }
}

impl fmt::Display for Priority {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "priority {}", self.0)
    }
}

/// Where a work item may run.
///
/// The set is what the scheduler binds against, and it is non-empty by construction: a work item
/// admissible nowhere is not a constraint, it is a request that cannot run, and admitting one would
/// leave the refusal to be discovered by whichever loop happened to reach it first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlacementConstraints {
    admissible: BTreeSet<DeviceId>,
    pinned: Option<DeviceId>,
}

impl PlacementConstraints {
    /// The admissible devices, refusing an empty set.
    pub fn on(admissible: BTreeSet<DeviceId>) -> SchedulerResult<Self> {
        if admissible.is_empty() {
            return Err(SchedulerRefusal::CandidateEliminated {
                constraint: Box::new(crate::objective::HardConstraint::NoAdmissibleDevice),
            });
        }
        Ok(Self {
            admissible,
            pinned: None,
        })
    }

    /// Pins the item to one device, refusing a device outside the admissible set.
    ///
    /// The pin is checked against the set rather than replacing it, so "pinned" cannot be a way of
    /// naming a device the request was never allowed to reach.
    pub fn pinned_to(mut self, device: DeviceId) -> SchedulerResult<Self> {
        if !self.admissible.contains(&device) {
            return Err(SchedulerRefusal::CandidateEliminated {
                constraint: Box::new(crate::objective::HardConstraint::DeviceNotAdmissible {
                    device,
                }),
            });
        }
        self.pinned = Some(device);
        Ok(self)
    }

    #[must_use]
    pub const fn admissible(&self) -> &BTreeSet<DeviceId> {
        &self.admissible
    }

    #[must_use]
    pub const fn pinned(&self) -> Option<DeviceId> {
        self.pinned
    }

    /// Whether one device satisfies these constraints.
    #[must_use]
    pub fn admits(&self, device: DeviceId) -> bool {
        match self.pinned {
            Some(pinned) => pinned == device,
            None => self.admissible.contains(&device),
        }
    }

    /// The hard constraint a candidate placed on this device would violate, if any.
    ///
    /// It exists so the objective's vocabulary is *produced* rather than written out by a caller: a
    /// constraint a caller assembles by hand can name a device the placement never refused.
    #[must_use]
    pub fn constraint_for(&self, device: DeviceId) -> Option<crate::objective::HardConstraint> {
        if self.admits(device) {
            return None;
        }
        Some(crate::objective::HardConstraint::DeviceNotAdmissible { device })
    }
}

/// Chapter 23's work item.
///
/// Deliberately neither `Clone` nor `Copy`: it owns a linear admission token, and a work item that
/// could be duplicated would duplicate the token with it.
#[derive(Debug)]
pub struct WorkItem {
    id: WorkId,
    admission: AdmissionBinding,
    region: RegionId,
    dependencies: Vec<EventId>,
    latency_class: LatencyClass,
    deadline: Option<Instant>,
    priority: Priority,
    placement: PlacementConstraints,
    reservation: ResourceReservation,
}

impl WorkItem {
    /// Builds a work item from an admission that is consumed by the building.
    ///
    /// Nine arguments, and the lint is allowed rather than satisfied for the same reason
    /// `CommittedSafePoint::new` allows it: every one is a field chapter 23 names, and folding some
    /// into a sub-struct would make it possible to construct that sub-struct with a field missing.
    ///
    /// The dependency list is sorted and de-duplicated here. An event named twice is not two
    /// dependencies, and two work items differing only in the order of their dependency list are
    /// the same work item.
    #[allow(clippy::too_many_arguments)]
    pub fn admitted(
        id: WorkId,
        admission: AdmissionBinding,
        region: RegionId,
        dependencies: Vec<EventId>,
        latency_class: LatencyClass,
        deadline: Option<Instant>,
        priority: Priority,
        placement: PlacementConstraints,
        reservation: ResourceReservation,
    ) -> Self {
        let mut dependencies = dependencies;
        dependencies.sort_unstable();
        dependencies.dedup();
        Self {
            id,
            admission,
            region,
            dependencies,
            latency_class,
            deadline,
            priority,
            placement,
            reservation,
        }
    }

    #[must_use]
    pub const fn id(&self) -> WorkId {
        self.id
    }

    /// The token, by reference. There is no accessor that clones it, because there is no `Clone`.
    #[must_use]
    pub const fn admission(&self) -> &AdmissionBinding {
        &self.admission
    }

    #[must_use]
    pub const fn region(&self) -> RegionId {
        self.region
    }

    #[must_use]
    pub fn dependencies(&self) -> &[EventId] {
        &self.dependencies
    }

    #[must_use]
    pub const fn latency_class(&self) -> LatencyClass {
        self.latency_class
    }

    #[must_use]
    pub const fn deadline(&self) -> Option<Instant> {
        self.deadline
    }

    #[must_use]
    pub const fn priority(&self) -> Priority {
        self.priority
    }

    #[must_use]
    pub const fn placement(&self) -> &PlacementConstraints {
        &self.placement
    }

    #[must_use]
    pub const fn reservation(&self) -> &ResourceReservation {
        &self.reservation
    }

    /// Whose work this is, read off the admission rather than carried a second time.
    ///
    /// A work item with its own tenant field could disagree with the token's, and the disagreement
    /// would be a request running under one tenant's authorisation and another tenant's accounting.
    #[must_use]
    pub fn tenant(&self) -> TenantId {
        self.admission.subject().tenant()
    }

    /// Which security context this work is in — also read off the token.
    #[must_use]
    pub fn security_context(&self) -> SecurityContextId {
        self.admission.subject().security_context()
    }

    /// Whether the deadline has already passed at the instant the caller names.
    ///
    /// The instant is an argument. Nothing here reads a clock, so the same inputs give the same
    /// answer on a replay.
    #[must_use]
    pub fn deadline_missed_at(&self, now: Instant) -> bool {
        self.deadline.is_some_and(|deadline| now > deadline)
    }

    /// The hard constraint this item violates at that instant, if any.
    #[must_use]
    pub fn deadline_constraint_at(&self, now: Instant) -> Option<crate::objective::HardConstraint> {
        if self.deadline_missed_at(now) {
            return Some(crate::objective::HardConstraint::DeadlineAlreadyMissed);
        }
        None
    }

    /// Takes the token out, which is what dispatching the work does. The item is consumed with it:
    /// there is no second dispatch to authorise.
    #[must_use]
    pub fn into_admission(self) -> AdmissionBinding {
        self.admission
    }
}
