// =============================================================================
// File: level.rs
// Description: Chapter 23's four levels of decision as a partition of named decisions, so the
//              boundary of this crate is a list of values rather than a paragraph.
// Example: assert_eq!(SchedulingDecision::Batching.level(), DecisionLevel::OnlineScheduler);
// =============================================================================

//! Chapter 23 opens with a table of four levels, and the sentence after it is the one this module
//! exists for: *the online scheduler does not manage every tile; fine-grained queues belong to the
//! executor or the backend, so the central scheduler does not become a bottleneck.*
//!
//! A boundary written only in prose is a boundary that moves. So every decision the chapter names
//! is a value here, every value answers which level owns it, and [`DecisionLevel::decisions`]
//! returns the closed list per level. The test that matters walks [`SchedulingDecision::ALL`] and checks that
//! the four lists partition it — no decision in two levels, none in none.
//!
//! What follows from that partition is the shape of the rest of the crate: there is no type here
//! for a stream, a command buffer, a persistent queue or a tile, and no function that enqueues one.

use crate::error::{SchedulerRefusal, SchedulerResult, VariantSubject};
use std::fmt;

/// One of chapter 23's four levels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DecisionLevel {
    /// Legal fusion, layout, sharding, kernel and region variants.
    CompilerPlanBuilder,
    /// This crate.
    OnlineScheduler,
    /// Running the DAG, events, queues, leases and error propagation.
    Executor,
    /// Streams, command buffers, persistent queues and tile scheduling.
    BackendScheduler,
}

impl DecisionLevel {
    pub const ALL: &'static [Self] = &[
        Self::CompilerPlanBuilder,
        Self::OnlineScheduler,
        Self::Executor,
        Self::BackendScheduler,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CompilerPlanBuilder => "compiler/plan-builder",
            Self::OnlineScheduler => "online-scheduler",
            Self::Executor => "executor",
            Self::BackendScheduler => "backend-scheduler",
        }
    }

    /// Reads a level out of text. Unknown is a refusal, never a default: a decision landing at a
    /// level nobody named would land at whichever one the default happened to be.
    pub fn parse(text: &str) -> SchedulerResult<Self> {
        for level in Self::ALL {
            if level.as_str() == text {
                return Ok(*level);
            }
        }
        Err(SchedulerRefusal::UnknownVariant {
            subject: VariantSubject::DecisionLevel,
        })
    }

    /// Every decision this level owns.
    #[must_use]
    pub fn decisions(self) -> Vec<SchedulingDecision> {
        SchedulingDecision::ALL
            .iter()
            .copied()
            .filter(|decision| decision.level() == self)
            .collect()
    }
}

impl fmt::Display for DecisionLevel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Every decision chapter 23's table names, at every level.
///
/// One enum rather than four, because the property that matters is a partition and a partition of
/// four separate lists is a property nobody can check.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SchedulingDecision {
    // Compiler / plan builder.
    FusionVariants,
    LayoutVariants,
    ShardingVariants,
    KernelVariants,
    RegionVariants,
    // Online scheduler.
    Admission,
    Priorities,
    Batching,
    VariantSelection,
    DeviceInstanceBinding,
    Preemption,
    // Executor.
    DagExecution,
    Events,
    Queues,
    Leases,
    ErrorPropagation,
    // Backend scheduler.
    Streams,
    CommandBuffers,
    PersistentQueues,
    TileScheduling,
}

impl SchedulingDecision {
    pub const ALL: &'static [Self] = &[
        Self::FusionVariants,
        Self::LayoutVariants,
        Self::ShardingVariants,
        Self::KernelVariants,
        Self::RegionVariants,
        Self::Admission,
        Self::Priorities,
        Self::Batching,
        Self::VariantSelection,
        Self::DeviceInstanceBinding,
        Self::Preemption,
        Self::DagExecution,
        Self::Events,
        Self::Queues,
        Self::Leases,
        Self::ErrorPropagation,
        Self::Streams,
        Self::CommandBuffers,
        Self::PersistentQueues,
        Self::TileScheduling,
    ];

    /// Which level owns this decision. Exhaustive and without a wildcard arm: a decision added
    /// without an owner does not compile.
    #[must_use]
    pub const fn level(self) -> DecisionLevel {
        match self {
            Self::FusionVariants
            | Self::LayoutVariants
            | Self::ShardingVariants
            | Self::KernelVariants
            | Self::RegionVariants => DecisionLevel::CompilerPlanBuilder,
            Self::Admission
            | Self::Priorities
            | Self::Batching
            | Self::VariantSelection
            | Self::DeviceInstanceBinding
            | Self::Preemption => DecisionLevel::OnlineScheduler,
            Self::DagExecution
            | Self::Events
            | Self::Queues
            | Self::Leases
            | Self::ErrorPropagation => DecisionLevel::Executor,
            Self::Streams
            | Self::CommandBuffers
            | Self::PersistentQueues
            | Self::TileScheduling => DecisionLevel::BackendScheduler,
        }
    }

    /// Whether this crate is allowed to decide it.
    #[must_use]
    pub const fn is_this_crates(self) -> bool {
        matches!(self.level(), DecisionLevel::OnlineScheduler)
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FusionVariants => "fusion-variants",
            Self::LayoutVariants => "layout-variants",
            Self::ShardingVariants => "sharding-variants",
            Self::KernelVariants => "kernel-variants",
            Self::RegionVariants => "region-variants",
            Self::Admission => "admission",
            Self::Priorities => "priorities",
            Self::Batching => "batching",
            Self::VariantSelection => "variant-selection",
            Self::DeviceInstanceBinding => "device-instance-binding",
            Self::Preemption => "preemption",
            Self::DagExecution => "dag-execution",
            Self::Events => "events",
            Self::Queues => "queues",
            Self::Leases => "leases",
            Self::ErrorPropagation => "error-propagation",
            Self::Streams => "streams",
            Self::CommandBuffers => "command-buffers",
            Self::PersistentQueues => "persistent-queues",
            Self::TileScheduling => "tile-scheduling",
        }
    }
}

impl fmt::Display for SchedulingDecision {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}
