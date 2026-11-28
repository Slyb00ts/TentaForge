// =============================================================================
// File: concurrency.rs
// Description: The single source of truth about concurrency, the preemption it may declare, and
//              the batch mutation protocol continuous batching needs.
// Example: ExecutionConcurrencyCapabilities::serial()
// =============================================================================

use std::fmt;
use std::ops::RangeInclusive;

/// Everything this runtime knows about how much a device can do at once.
///
/// **This type is the only source of truth about concurrency.** There is no boolean beside it, and
/// a profile may not declare one either — the verifier reserves the `execution-concurrency`
/// namespace for exactly this reason. A device that does one thing at a time says so through the
/// ranges and the limits: slots `1..=1`, every maximum one, every detail flag off. A second flag
/// would be a second place to change, and the two places would disagree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionConcurrencyCapabilities {
    /// How many request slots one execution may carry. `1..=1` means no batching.
    pub request_slots: RangeInclusive<u32>,
    pub ragged_batching: bool,
    pub dynamic_batching: bool,
    pub max_contexts: u32,
    pub max_queues: u32,
    pub max_in_flight: u32,
    pub concurrent_graphs: bool,
    pub preemption: PreemptionCapabilities,
}

impl ExecutionConcurrencyCapabilities {
    /// A device that executes one thing at a time, stated rather than implied.
    #[must_use]
    pub fn serial() -> Self {
        Self {
            request_slots: 1..=1,
            ragged_batching: false,
            dynamic_batching: false,
            max_contexts: 1,
            max_queues: 1,
            max_in_flight: 1,
            concurrent_graphs: false,
            preemption: PreemptionCapabilities::none(),
        }
    }

    /// Whether this declaration describes a device with no concurrency at all.
    ///
    /// Read off the ranges and limits, never off a flag.
    #[must_use]
    pub fn is_serial(&self) -> bool {
        *self.request_slots.start() == 1
            && *self.request_slots.end() == 1
            && self.max_contexts == 1
            && self.max_queues == 1
            && self.max_in_flight == 1
            && !self.ragged_batching
            && !self.dynamic_batching
            && !self.concurrent_graphs
    }

    /// The ways this declaration contradicts itself.
    #[must_use]
    pub fn inconsistencies(&self) -> Vec<ConcurrencyDefect> {
        let mut defects = Vec::new();
        if self.request_slots.start() > self.request_slots.end() {
            defects.push(ConcurrencyDefect::EmptySlotRange);
        }
        if *self.request_slots.start() == 0 {
            defects.push(ConcurrencyDefect::ZeroSlots);
        }
        if self.max_contexts == 0 || self.max_queues == 0 || self.max_in_flight == 0 {
            defects.push(ConcurrencyDefect::ZeroLimit);
        }
        if (self.ragged_batching || self.dynamic_batching) && *self.request_slots.end() <= 1 {
            defects.push(ConcurrencyDefect::BatchingWithoutSlots);
        }
        if self.concurrent_graphs && self.max_in_flight <= 1 {
            defects.push(ConcurrencyDefect::ConcurrentGraphsWithoutInFlight);
        }
        defects
    }
}

/// How a concurrency declaration can be internally false.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConcurrencyDefect {
    EmptySlotRange,
    ZeroSlots,
    ZeroLimit,
    BatchingWithoutSlots,
    ConcurrentGraphsWithoutInFlight,
}

impl fmt::Display for ConcurrencyDefect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::EmptySlotRange => "the request slot range is empty",
            Self::ZeroSlots => "the request slot range starts at zero",
            Self::ZeroLimit => "a concurrency limit is zero",
            Self::BatchingWithoutSlots => "batching is declared with room for one slot",
            Self::ConcurrentGraphsWithoutInFlight => {
                "concurrent graphs are declared with one execution in flight"
            }
        })
    }
}

/// How, and whether, work in progress can be taken off the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PreemptionMechanism {
    /// Work runs to completion. Not a failure of the device; a fact the scheduler must plan around.
    None,
    /// The kernel yields at points it chooses.
    CooperativeSafePoints,
    /// Between dispatches.
    DispatchBoundary,
    /// The hardware preempts.
    Hardware,
}

/// The unit of work preemption can interrupt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PreemptionGranularity {
    Step,
    Dispatch,
    Workgroup,
    Instruction,
}

/// What preemption costs and how long it takes to reach a point where it is legal.
///
/// Whatever the hardware does, the only resume point that exists logically is a `CommittedSafePoint`
/// — preemption inside a step can at best discard uncommitted work faster. So a declaration of any
/// mechanism other than `None` without that safe point is refused rather than believed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreemptionCapabilities {
    pub mechanism: PreemptionMechanism,
    pub granularity: PreemptionGranularity,
    pub checkpoint_cost_micros: Option<u64>,
    pub resume_cost_micros: Option<u64>,
    pub max_time_to_safe_point_micros: Option<u64>,
    /// Whether the device reaches a committed safe point at all.
    pub committed_safe_point: bool,
}

impl PreemptionCapabilities {
    #[must_use]
    pub const fn none() -> Self {
        Self {
            mechanism: PreemptionMechanism::None,
            granularity: PreemptionGranularity::Step,
            checkpoint_cost_micros: None,
            resume_cost_micros: None,
            max_time_to_safe_point_micros: None,
            committed_safe_point: false,
        }
    }

    #[must_use]
    pub const fn is_declared(self) -> bool {
        !matches!(self.mechanism, PreemptionMechanism::None)
    }

    /// What a declared preemption is missing before it can be planned against.
    #[must_use]
    pub fn missing(self) -> Vec<PreemptionRequirement> {
        let mut missing = Vec::new();
        if !self.is_declared() {
            return missing;
        }
        if !self.committed_safe_point {
            missing.push(PreemptionRequirement::CommittedSafePoint);
        }
        if self.checkpoint_cost_micros.is_none() {
            missing.push(PreemptionRequirement::CheckpointCost);
        }
        if self.resume_cost_micros.is_none() {
            missing.push(PreemptionRequirement::ResumeCost);
        }
        if self.max_time_to_safe_point_micros.is_none() {
            missing.push(PreemptionRequirement::MaxTimeToSafePoint);
        }
        missing
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PreemptionRequirement {
    CommittedSafePoint,
    CheckpointCost,
    ResumeCost,
    MaxTimeToSafePoint,
}

impl fmt::Display for PreemptionRequirement {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::CommittedSafePoint => "a committed safe point",
            Self::CheckpointCost => "a checkpoint cost",
            Self::ResumeCost => "a resume cost",
            Self::MaxTimeToSafePoint => "a bound on time to the safe point",
        })
    }
}

/// Where the composition of a batch may change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BatchMutationSafePoint {
    StepBoundary,
    ChunkBoundary,
    CommittedSafePoint,
}

/// What happens to the slots left behind when one is freed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CompactionMode {
    /// Slots stay where they are; a freed slot stays vacant until it is filled.
    None,
    /// The device compacts and the permutation it applies is reported.
    Deterministic,
    /// The device compacts and does not say how. Legal, and it forbids anything that needs to know
    /// where a slot went.
    DeviceChosen,
}

/// What moving a slot does to the state bound to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StateMoveSemantics {
    /// State cannot follow a slot. Continuous batching is not available on such a device.
    NotSupported,
    /// The state is copied to the new slot.
    CopyOnMove,
    /// Only the mapping changes; the blocks stay where they are.
    RemapOnly,
}

/// The protocol by which a batch changes composition without recompiling the model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchMutationCapabilities {
    pub safe_points: Vec<BatchMutationSafePoint>,
    pub active_mask: bool,
    pub slot_remap: bool,
    pub slot_permutation: bool,
    pub compaction: CompactionMode,
    pub max_changes_per_step: u32,
    pub state_move: StateMoveSemantics,
    pub deterministic_mutation: bool,
}

impl BatchMutationCapabilities {
    /// A device with no mutation protocol at all.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            safe_points: Vec::new(),
            active_mask: false,
            slot_remap: false,
            slot_permutation: false,
            compaction: CompactionMode::None,
            max_changes_per_step: 0,
            state_move: StateMoveSemantics::NotSupported,
            deterministic_mutation: false,
        }
    }

    /// What this protocol lacks before continuous batching may be declared over it.
    #[must_use]
    pub fn missing_for_continuous_batching(&self) -> Vec<BatchMutationRequirement> {
        let mut missing = Vec::new();
        if self.safe_points.is_empty() {
            missing.push(BatchMutationRequirement::SafePoint);
        }
        if !self.active_mask {
            missing.push(BatchMutationRequirement::ActiveMask);
        }
        if self.max_changes_per_step == 0 {
            missing.push(BatchMutationRequirement::ChangeBudget);
        }
        if matches!(self.state_move, StateMoveSemantics::NotSupported) {
            missing.push(BatchMutationRequirement::StateMove);
        }
        missing
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BatchMutationRequirement {
    SafePoint,
    ActiveMask,
    ChangeBudget,
    StateMove,
}

impl fmt::Display for BatchMutationRequirement {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::SafePoint => "a safe point at which the batch may change",
            Self::ActiveMask => "an active mask",
            Self::ChangeBudget => "room for at least one change per step",
            Self::StateMove => "state move semantics",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_concurrency_is_expressed_by_ranges_and_limits() {
        let serial = ExecutionConcurrencyCapabilities::serial();
        assert!(serial.is_serial());
        assert!(serial.inconsistencies().is_empty());

        // And any single relaxation stops it being serial, without a flag anywhere saying so.
        let batched = ExecutionConcurrencyCapabilities {
            request_slots: 1..=64,
            ..ExecutionConcurrencyCapabilities::serial()
        };
        assert!(!batched.is_serial());
    }

    #[test]
    fn concurrency_declaration_contradicting_itself_is_reported() {
        let contradictory = ExecutionConcurrencyCapabilities {
            request_slots: 1..=1,
            dynamic_batching: true,
            concurrent_graphs: true,
            max_queues: 0,
            ..ExecutionConcurrencyCapabilities::serial()
        };
        let defects = contradictory.inconsistencies();
        assert!(defects.contains(&ConcurrencyDefect::ZeroLimit));
        assert!(defects.contains(&ConcurrencyDefect::BatchingWithoutSlots));
        assert!(defects.contains(&ConcurrencyDefect::ConcurrentGraphsWithoutInFlight));
    }

    #[test]
    fn declared_preemption_names_what_it_lacks() {
        let hardware = PreemptionCapabilities {
            mechanism: PreemptionMechanism::Hardware,
            granularity: PreemptionGranularity::Workgroup,
            ..PreemptionCapabilities::none()
        };
        assert_eq!(
            hardware.missing(),
            vec![
                PreemptionRequirement::CommittedSafePoint,
                PreemptionRequirement::CheckpointCost,
                PreemptionRequirement::ResumeCost,
                PreemptionRequirement::MaxTimeToSafePoint
            ]
        );
        assert!(PreemptionCapabilities::none().missing().is_empty());
    }
}
