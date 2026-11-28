// =============================================================================
// File: lib.rs
// Description: The online scheduler: admission, priorities, batching, variant choice, device
//              binding and preemption — and nothing below that line.
// Example: let granted = scheduler.grant(&candidates)?;
// =============================================================================

//! `ARCH-SCHEDULING` puts one level between the plan builder and the executor, and gives it six
//! decisions: admission, priorities, batching, variant selection, binding to device instances, and
//! preemption. Everything in this crate is one of those six, and the boundary is a list of values
//! rather than a paragraph — [`level::SchedulingDecision::ALL`] with [`level::SchedulingDecision::level`] partitioning
//! it across the chapter's four levels.
//!
//! What follows from the partition is what is *not* here. There is no stream, no command buffer, no
//! persistent queue and no tile; there is no DAG execution, no event loop and no error propagation.
//! A scheduler that managed those would be the bottleneck the chapter's first paragraph exists to
//! prevent.
//!
//! ## The rules this crate does not own
//!
//! Four decisions in this crate are made by calling somebody else's function rather than by
//! restating their rule, because each of them is a rule this tree has already paid to have in one
//! place:
//!
//! - **whether a change of plan publishes an epoch or bumps a generation** is
//!   `tenta_plan::change::classify`. [`epoch::route`] is a total match over its three answers, so a
//!   kind added there and not routed here does not compile;
//! - **whether two security contexts may share one execution** is
//!   [`tenta_security::admit_isolation`], including the cross-tenant capability and the policy that
//!   must both be present;
//! - **what mutations a backend admits** is `tenta_executor::BatchMutationProtocol` over the
//!   device's own declaration;
//! - **how big a cache block is** is `tenta_cache::CacheGeometry`, which is the card that exists
//!   because that number once lived in two places.
//!
//! ## What this card does not own
//!
//! Speculation plan choice and draft acceptance are `TF-P02-021`'s. Backend queues, command
//! buffers and tile scheduling are the backend scheduler's. DAG execution, events and error
//! propagation are the executor's. Cross-node handoff and distributed scheduling are out of this
//! phase. The HTTP and CLI surface is `TF-P02-024`'s. Publishing a `StateVersion` and writing a
//! `StepCommit` are `TF-P02-019`'s — this crate observes the committed safe point and writes
//! nothing.
//!
//! ## Two type rules, each with a compilation that must fail
//!
//! An admission is consumed by the work item it authorises, so one token cannot cover two. The
//! shape compiles with two tokens:
//!
//! ```
//! use tenta_ir::RegionId;
//! use tenta_scheduler::{
//!     LatencyClass, PlacementConstraints, Priority, ResourceReservation, WorkId, WorkItem,
//! };
//! use tenta_security::AdmissionBinding;
//!
//! fn two_items(
//!     first_id: WorkId,
//!     second_id: WorkId,
//!     first_token: AdmissionBinding,
//!     second_token: AdmissionBinding,
//!     region: RegionId,
//!     placement: PlacementConstraints,
//!     first_held: ResourceReservation,
//!     second_held: ResourceReservation,
//! ) -> (WorkItem, WorkItem) {
//!     let first = WorkItem::admitted(
//!         first_id, first_token, region, Vec::new(), LatencyClass::Batch, None,
//!         Priority::LOWEST, placement.clone(), first_held,
//!     );
//!     let second = WorkItem::admitted(
//!         second_id, second_token, region, Vec::new(), LatencyClass::Batch, None,
//!         Priority::LOWEST, placement, second_held,
//!     );
//!     (first, second)
//! }
//! ```
//!
//! And it does not compile with one:
//!
//! ```compile_fail
//! use tenta_ir::RegionId;
//! use tenta_scheduler::{
//!     LatencyClass, PlacementConstraints, Priority, ResourceReservation, WorkId, WorkItem,
//! };
//! use tenta_security::AdmissionBinding;
//!
//! fn two_items(
//!     first_id: WorkId,
//!     second_id: WorkId,
//!     token: AdmissionBinding,
//!     region: RegionId,
//!     placement: PlacementConstraints,
//!     first_held: ResourceReservation,
//!     second_held: ResourceReservation,
//! ) -> (WorkItem, WorkItem) {
//!     let first = WorkItem::admitted(
//!         first_id, token, region, Vec::new(), LatencyClass::Batch, None,
//!         Priority::LOWEST, placement.clone(), first_held,
//!     );
//!     let second = WorkItem::admitted(
//!         second_id, token, region, Vec::new(), LatencyClass::Batch, None,
//!         Priority::LOWEST, placement, second_held,
//!     );
//!     (first, second)
//! }
//! ```
//!
//! A reservation is not copyable, so two work items cannot believe the same budget is theirs. The
//! shape compiles when the reservation is moved:
//!
//! ```
//! use tenta_scheduler::ResourceReservation;
//!
//! fn hand_on(held: ResourceReservation) -> ResourceReservation {
//!     held
//! }
//! ```
//!
//! And not when it is duplicated:
//!
//! ```compile_fail
//! use tenta_scheduler::ResourceReservation;
//!
//! fn duplicate(held: &ResourceReservation) -> ResourceReservation {
//!     held.clone()
//! }
//! ```

#![forbid(unsafe_code)]

pub mod admission;
pub mod batch;
pub mod calibration;
pub mod cost;
pub mod epoch;
pub mod error;
pub mod fairness;
pub mod grouping;
pub mod hysteresis;
pub mod level;
pub mod locality;
pub mod objective;
pub mod preemption;
pub mod reservation;
pub mod scheduler;
pub mod work;

#[cfg(test)]
mod tests;

pub use admission::{
    AcceptedRecord, AdmissionProposal, Admitted, DegradationTrigger, HotTierForecast,
    RequestAdmission, ResidencyOutcome, ResidencyRequirement, ServiceClassReduction,
    ServiceDegradationPolicy,
};
pub use batch::{BatchMember, ContinuousBatch, WorkPhase};
pub use calibration::{
    CalibrationPolicy, CostModel, CostModelSchema, CostObservation, WeightedCost,
};
pub use cost::{
    AxisShape, AxisValue, Confidence, CostAxis, CostEstimate, CostEstimateDraft, CostPoint,
    Distribution, LoadShare, PredictedBandwidthLoad, PredictedContentionLoad, ResourceCost,
    ResourceUnit,
};
pub use epoch::{EpochPhase, EpochProtocol, EpochRebind, PlanRoute, route, route_consequence};
pub use error::{OverflowSite, SchedulerRefusal, SchedulerResult, VariantSubject};
pub use fairness::{FairnessLedger, FairnessPolicy};
pub use grouping::{
    GroupingDimension, GroupingIncompatibility, GroupingKey, GroupingKeyDraft, StateSemanticsKey,
};
pub use hysteresis::{EpochHysteresis, HysteresisVerdict, Tick};
pub use level::{DecisionLevel, SchedulingDecision};
pub use locality::CacheLocality;
pub use objective::{
    CandidateMerits, HardConstraint, HardConstraintKind, ObjectiveCandidate, ObjectiveDimension,
    ObjectiveFunction, ObjectiveSense, ObjectiveWeights, ObjectiveWeightsVersion, PartialMerits,
    ScoreBreakdown, ScoreContribution, Verdict,
};
pub use preemption::{
    PreemptionMachine, PreemptionOutcome, PreemptionState, ResumePoint, WorkloadKind,
};
pub use reservation::{BudgetLedger, BudgetRequest, ReservationTicket, ResourceReservation};
pub use scheduler::{
    DeviceInstance, Granted, OnlineScheduler, SchedulingCandidate, SchedulingContext,
};
pub use work::{LatencyClass, PlacementConstraints, Priority, WorkId, WorkItem};
