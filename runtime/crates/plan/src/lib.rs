// =============================================================================
// File: lib.rs
// Description: The execution plan: its variants, its three durability scopes, the semantic
//              fingerprint they are keyed by, the per-request snapshot they are not, and the total
//              classification of every way a running plan can change.
// Example: plan.executable(published_epoch)?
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

//! `plan` holds what a compiler produces and a scheduler chooses among. It computes nothing and
//! lowers nothing: chapter 10's pipeline is `tenta-compiler`'s, and this is the shape of its result.
//!
//! Four rules shape the crate, and each of them is a test rather than a paragraph:
//!
//! - a plan cannot exist without an epoch, and the only way to the variant inside it is an accessor
//!   that takes the published epoch. Invariant 26 is therefore a type rule, not a convention;
//! - the semantic fingerprint's field list exists **once**, in one macro invocation, and generates
//!   the struct, the canonical encoding and the name index together. There is no second list to
//!   keep in step;
//! - nothing about *where the bytes are* — space, tier, address, exact relocatable layout,
//!   representation or replica-set generation — is in the fingerprint. It is in the per-request
//!   snapshot, and a test reads the source of the fingerprint module and fails if one of those names
//!   appears in it;
//! - every way a plan can change is classified, exhaustively, into exactly one consequence. There is
//!   no wildcard arm, so a new kind of change cannot default to the cheaper answer.
//!
//! **Dependency direction.** `plan -> {memory, ir} -> {device, tensor} -> quant -> core-types`. No
//! edge to any backend, none to `serving`, and none to `tenta-compiler`, which depends on this. A
//! test reads the manifest and compares the whole dependency set against an exact list.

pub mod binding;
pub mod cache;
mod canonical;
pub mod catalog;
pub mod change;
pub mod constraint;
pub mod cost;
pub mod error;
pub mod fingerprint;
pub mod plan;
pub mod snapshot;
pub mod specialization;
pub mod stage;
pub mod variant;

pub use binding::{
    AliasingRule, BindingFieldKind, BindingFieldSpec, BindingSchema, BindingSchemaId,
    BindingSchemaVersion,
};
pub use cache::{ModelScopeKey, PlanCache, ShapeClassScopeKey, VariantKey};
pub use catalog::VariantCatalog;
pub use change::{
    BatchCompositionChange, ExactStateRelocation, PartitioningChange, PlacementChange, PlanChange,
    PlanChangeConsequence, PlanChangeKind, PlanCounterLedger, PlanCounters, ShapeClassChange,
    TransferTopologyChange, VariantChange, classify,
};
pub use constraint::{
    ExactStateRequirement, StateEncodingProfileRef, StateRepresentationConstraint,
};
pub use cost::{CostUnits, CostWeights, RegionCost, RegionCostModel};
pub use error::{
    ConstraintDefect, CostSite, CounterSubject, EncodableSubject, PersistentScope, PlanRefusal,
    PlanResult, VariantDefect, VariantSubject,
};
pub use fingerprint::{
    AdmittedTransform, ModelBundleId, NumericalLineage, OwnedByLineage, StateTranscodeGraphVersion,
    StatefulVariantFingerprint, StatefulVariantFingerprintDraft,
};
pub use plan::{ExecutionPlan, PlanBuilder, PlanScope};
pub use snapshot::{DeviceAddress, ExecutionPrecondition, ExecutionSnapshot, StateResidency};
pub use specialization::ShapeClassSpecialization;
pub use stage::PipelineStage;
pub use variant::{
    BatchComposition, PartitioningPlan, PlacementPlan, PlanRegion, PlanVariant, PlanVariantDraft,
    TransferEdge, TransferTopology,
};

/// Invariant 26 as a type rule, with two compilations that must fail.
///
/// A plan has no accessor that hands out the variant without naming the published epoch, and no
/// accessor answering which epoch the plan is *for* either: with one, `plan.executable(plan.epoch())`
/// would pass without anybody knowing what was published.
///
/// ```compile_fail
/// use tenta_plan::{ExecutionPlan, PlanVariant};
///
/// fn executor_runs(plan: &ExecutionPlan) -> &PlanVariant {
///     plan.variant()
/// }
/// ```
///
/// And a plan cannot be assembled without one: the fields are private, so a struct literal does not
/// compile even for a caller that can name the type.
///
/// ```compile_fail
/// use tenta_core_types::PlanEpoch;
/// use tenta_plan::{ExecutionPlan, PlanScope, PlanVariant};
///
/// fn forge(variant: PlanVariant) -> ExecutionPlan {
///     ExecutionPlan {
///         variant,
///         epoch: PlanEpoch::INITIAL,
///         scope: PlanScope::Model,
///         snapshot: None,
///     }
/// }
/// ```
pub mod an_execution_plan_cannot_exist_without_an_epoch {}

/// Invariant 77 as a missing function.
///
/// The plan takes a stable constraint. There is no method on the builder that takes an exact
/// requirement and no conversion into one, so putting a version, a fingerprint or a generation into
/// a plan is not something a caller can express and then have refused — it does not compile.
///
/// ```compile_fail
/// use tenta_plan::{ExactStateRequirement, PlanBuilder};
///
/// fn plan_the_exact_state(requirement: ExactStateRequirement) -> PlanBuilder {
///     PlanBuilder::new()
///         .with_state_constraint(requirement)
///         .expect("this does not typecheck")
/// }
/// ```
pub mod a_plan_carries_only_a_stable_constraint {}

/// Every constructor's check is mandatory, and the proof is two compilations that must fail.
///
/// Enum struct-variant fields are public in Rust, so `PlanChange::Placement { from, to }` written as
/// a literal would have bypassed the constructor that refuses a change changing nothing — and the
/// one that refuses two content hashes taken in different domains. Each variant's payload is a
/// newtype with private fields, so the literal has nothing to put inside it.
///
/// ```compile_fail
/// use tenta_plan::{PlacementPlan, PlanChange};
///
/// fn forge(from: PlacementPlan, to: PlacementPlan) -> PlanChange {
///     PlanChange::Placement(Box::new(tenta_plan::PlacementChange { from, to }))
/// }
/// ```
///
/// And the counter ledger cannot be forked. A compare-and-set two writers can each hold a copy of is
/// not one: both observe the same value, both advance, and both believe they published.
///
/// ```compile_fail
/// use tenta_plan::PlanCounterLedger;
///
/// fn fork(ledger: PlanCounterLedger) -> (PlanCounterLedger, PlanCounterLedger) {
///     (ledger, ledger)
/// }
/// ```
pub mod a_checked_constructor_is_the_only_door {}

#[cfg(test)]
mod tests;
