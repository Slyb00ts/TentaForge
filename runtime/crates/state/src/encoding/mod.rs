// =============================================================================
// File: mod.rs
// Description: State encoding: the schema, the profile, the instance, the policy that resolves one,
//              and the error contract every lossy step carries.
// Example: policy.resolve(&selectors, &registry)?
// =============================================================================

//! `QuantSpec` describes weights and tensors. State is not that contract, and chapter 17.3 is
//! explicit about why: a state's representation changes with the age of its blocks, the tier it
//! sits in and the phase it is accessed in, none of which move the format of a weight. So state has
//! its own contracts, and the separation is structural — no type in this module takes a `QuantSpec`
//! and nothing translates one into the other.
//!
//! What they *do* share is `tenta-quant`'s generative numeric layer: [`schema::CodeKind`] is read
//! off a `NumericCodeDescriptor`, a profile's storage is a `NumericStorageDescriptor`, and an
//! algorithmic profile is a `RegisteredSemanticId` in that crate's registry. KIVI, KVQuant and
//! TurboQuant are entries there, not variants here — there is no public enum in this module with an
//! arm for an algorithm, and a test says so.
//!
//! ## What a lossy step costs
//!
//! Every lossy transformation pins a [`error_contract::StateErrorContract`], creates a lineage leaf
//! per span, and moves the numerical fingerprint. The budget accumulates and nothing subtracts from
//! it: widening a format is not a quality upgrade, and the only way back to exact is
//! [`transition::ExactBackingEvidence`] or a verified deterministic recompute.
//!
//! ## When a lossy representation becomes visible
//!
//! Not when it is written. A lossy transcode produces an invisible preparation; it becomes the
//! active representation only through a transition-only maintenance commit at a committed safe
//! point, and a lost compare-and-swap leaves the preparation invisible for garbage collection.

pub mod codec;
pub mod error_contract;
pub mod instance;
pub mod lineage;
pub mod manifest;
pub mod map;
pub mod policy;
pub mod profile;
pub mod registry;
pub mod resident;
pub mod schema;
pub mod transition;

pub use error_contract::{ErrorBudget, ErrorUnit, StateErrorContract, StateErrorContractId};
pub use instance::{
    DerivableCalibrationResult, StateCalibrationMode, StateEncodingInstance,
    StateEncodingInstanceId,
};
pub use lineage::{LineageLeaf, NumericalLineage, NumericalLineageRoot, StateNumericalFingerprint};
pub use manifest::{
    EncodedObjectRef, StateBlockObjectSet, StateEncodingInstanceManifest, StateObjectDependency,
    StateObjectKind,
};
pub use map::{EncodingSpan, EncodingSpanKey, ResolvedStateEncodingMap};
pub use policy::{
    PolicyRule, PolicyTarget, StateEncodingPolicy, StateEncodingPolicyId, StateEncodingPolicyRef,
    StateEncodingSelector, StateSelectorContext, TieBreak,
};
pub use profile::{
    OutlierSidecarKind, PositionalStage, ProfileField, ResidualTail, StateEncodingProfile,
    StateEncodingProfileRef,
};
pub use registry::StateEncodingProfileRegistry;
pub use schema::{CodeKind, SelectorKind, StateEncodingSchema, StateEncodingSchemaRef};
pub use transition::{
    ExactBackingEvidence, NumericalRepresentationTransition, NumericalRepresentationTransitionId,
    ProvisionalStateRefSet, TransitionActivation,
};
