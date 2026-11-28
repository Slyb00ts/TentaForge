// =============================================================================
// File: lib.rs
// Description: Collectives, parallelism and the MoE region: the layer where the order of summation
//              is decided, and therefore the layer where a wrong answer is silent.
// Example: let ticket = runtime.execute(operation)?;
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! `tenta-collectives` is chapter 27 and chapter 28.2, plus the parts of chapter 30 that decide
//! whether a group is still the group it was. Its contract is not that an all-reduce returns a
//! number — anything returns a number. Its contract is that the number is the sum of **every**
//! member's contribution, folded in an order that was written down before the run.
//!
//! ## Four rules, each of them a test rather than a paragraph
//!
//! **A missing member is a refusal, not a smaller sum.** [`execute::execute_schedule`] checks the
//! operand against the membership before a single element moves, so an all-reduce that lost rank
//! two answers `MissingContribution { rank: 2 }` instead of a plausible number. Every collective
//! kind has a test that omits one member and a test that perturbs one member's bytes and requires
//! the output to move — the second is the one that proves the contribution was load-bearing rather
//! than merely present.
//!
//! **The order of summation is a value, not an implementation detail.**
//! [`schedule::ReductionSchedule`] is a pure function of membership, topology, operation, shape and
//! element type; it lists its steps; it carries a content hash over all of them. `ADR-0002` treats
//! a changed reduction order as a changed answer, so this crate makes the order something a hash
//! can disagree about. A flat group and a two-level group over the same eight ranks produce
//! different hashes **and** different last bits, and this card's evidence records the difference
//! against the exact CPU reference rather than assuming it is harmless.
//!
//! **The binding between a communicator and a schedule is structural.** The schedule carries the
//! membership hash, the topology hash and the epoch it was built for, and execution *compares*
//! them. It does not remember which schedule went with which group; the card names five occasions
//! on which this tree was punished for remembering exactly that pair.
//!
//! **Fencing is not re-derived here.** [`communicator::Communicator::check_not_fenced`] builds a
//! `FencingToken` and hands it to `tenta_transport`'s `ControlGate`. Epochs are the transport's
//! `ControlEpoch`. Node identity is the transport's `TransportNodeId`. A second implementation of
//! "is this epoch fenced" is the defect this crate exists downstream of, not one it adds.
//!
//! ## What is here and what is not
//!
//! Here: the parallelism vocabulary and its combination validator, sharding with a coverage check,
//! communicator lifecycle and membership epoch, the canonical reduction schedule, seven collective
//! operations executed exactly in that schedule's order on CPU, the whole MoE region in chapter
//! 27's six stages, and the typed cost inputs a planner reads.
//!
//! Not here, and named rather than left to be found: no multi-device execution and no GPU kernel —
//! the card puts both out of P02; no state handoff, `StateVersionSet`, owner CAS or outbox replay,
//! which are `TF-P02-027`'s; no point-to-point transport, registration or RDMA, which are
//! `TF-P02-025`'s and are *used* here rather than reimplemented; and no planner decision, because
//! the consumer of these types is a planner this card does not change.
//!
//! ## Two compilations that must fail
//!
//! A rank cannot be defaulted into existence:
//!
//! ```compile_fail
//! use tenta_collectives::rank::RankId;
//!
//! fn root() -> RankId {
//!     RankId::default()
//! }
//! ```
//!
//! And a contribution set offers no mutable escape hatch around [`ops::ContributionSet::insert`]'s
//! refusal — there is no `buffers_mut`, so the only way in is the checked one. (The sentence this
//! block used to carry, *"a contribution set cannot be handed a buffer for a rank twice,
//! silently"*, was false about the code until 2026-08-24: `insert` installed the replacement and
//! then refused. That is fixed in `ops.rs` and asserted by
//! `a_refused_duplicate_contribution_leaves_the_first_buffer_in_place`; this block says only what
//! it forbids, which is the escape hatch.)
//!
//! ```compile_fail
//! use tenta_collectives::ops::ContributionSet;
//! use tenta_collectives::rank::RankId;
//!
//! fn overwrite(set: &mut ContributionSet) {
//!     set.buffers_mut().clear();
//! }
//! ```

pub mod canonical;
pub mod communicator;
pub mod cost;
pub mod error;
pub mod execute;
pub mod limits;
pub mod moe;
pub mod ops;
pub mod parallelism;
pub mod rank;
pub mod runtime;
pub mod schedule;
pub mod shard;
pub mod topology;
pub mod wire;

pub use communicator::{Communicator, CommunicatorBinding, CommunicatorState};
pub use cost::{CollectiveCostInputs, ExpertMigrationCost, LoadImbalance};
pub use error::{
    CollectiveError, CollectiveErrorClass, CollectiveErrorKind, CollectiveResult,
    RefusalDeclaration,
};
pub use execute::{check_admission, execute_schedule};
pub use limits::CollectiveLimits;
pub use moe::{
    ExpertAssignment, ExpertDescriptor, ExpertFeedForward, ExpertPlacement, MoeRegion,
    MoeRegionOutcome, MoeStage, MoeStageRecord, OverflowLedger, RouterToken,
    gated_silu_activation_id,
};
pub use ops::{
    CollectiveBuffer, CollectiveKind, CollectiveOp, CollectiveShape, CollectiveTarget,
    CollectiveTicket, ContributionSet, ElementKind, ReductionOperator,
};
pub use parallelism::{
    DeviceIndex, DeviceSet, ParallelismKind, ParallelismStrategy, RegionName, RegionParallelismMap,
    RegionShape,
};
pub use rank::{CollectiveEndpoint, MemberSet, RankId};
pub use runtime::{CollectiveRuntime, ReferenceCollectiveRuntime, TopologyPlan};
pub use schedule::{ElementRange, ReductionSchedule, ReductionStep};
pub use shard::{ShardDescriptor, ShardDraft, ShardSet};
pub use topology::{GroupWidth, LevelFold, Topology};
pub use wire::{
    CONTRIBUTION_HEADER_BYTES, CONTRIBUTION_VERSION, ContributionField, ContributionHeader,
    decode_contribution, decode_contribution_header, encode_contribution,
};

#[cfg(test)]
mod tests;
