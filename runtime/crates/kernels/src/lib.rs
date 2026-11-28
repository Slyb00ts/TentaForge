// =============================================================================
// File: lib.rs
// Description: The kernel registry: the ten-field key, the three-valued support answer, the
//              thirteen-component region cost, the artifact descriptor that is also a cache key,
//              and the trust policy an executable artifact passes before it is loaded.
// Example: registry.select(&key)?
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

//! `kernels` answers one question — *which kernel runs this region, and what does it cost* — and
//! refuses to answer anything near it.
//!
//! **There is no approximate match.** [`registry::KernelRegistry::select`] takes a whole
//! [`key::KernelKey`] and either finds that exact key or returns
//! [`error::KernelRefusal::UnsupportedKernel`] with a reason. There is no nearest shape class, no
//! compatible dtype, no similar layout, no kernel with another capability mask, and no method that
//! takes fewer than ten fields. The digest a key is filed under is a bucket and never a proof: the
//! whole key is compared after the hit, and a digest holding another key is a finding.
//!
//! **A kernel is never chosen without the cost of its neighbourhood.** The account a selection
//! totals is [`cost::RegionCostAccount`], which holds the whole-region cost the compiler computed —
//! layout transforms, memory movement, device transfers, the fusion saving — beside the kernel's own
//! thirteen components. There is no evaluation that leaves the first half out.
//!
//! **A detected capability is not an execution path.** The key's capability mask and the live
//! adapter's declared set are two separate values in [`selection::SelectionEnvironment`], compared
//! rather than conflated, and after that comparison the kernel is still asked whether it supports
//! the context.
//!
//! **An artifact's class of source is never hidden**, and one of the four classes cannot exist
//! unsigned. See [`npu`] and [`trust`].
//!
//! ## Dependency direction
//!
//! `kernels -> {compiler, plan, memory, ir} -> {device, tensor} -> quant -> core-types`. No edge to
//! any backend and none to `serving`; a test reads the manifest and compares the whole dependency
//! set against an exact list. The edge to `tenta-compiler` is what makes this crate an
//! implementation of that crate's boundary, and it is why the edge cannot ever run the other way.
//!
//! ## Two type rules, each with a compilation that must fail
//!
//! A support answer cannot be a boolean. There is no `From<bool>`, no `Default`, and the three
//! variants are not comparable:
//!
//! ```compile_fail
//! use tenta_kernels::support::SupportResult;
//!
//! fn decide(answer: SupportResult) -> bool {
//!     answer == true
//! }
//! ```
//!
//! An offline-compiled artifact cannot be assembled without its signature. The requirement's fields
//! are private, so the enum variant has nothing to put inside it:
//!
//! ```compile_fail
//! use tenta_kernels::npu::{NpuArtifactSource, SignedArtifactRequirement};
//!
//! fn unsigned() -> NpuArtifactSource {
//!     NpuArtifactSource::OfflineCompiledSigned(SignedArtifactRequirement {
//!         publisher: todo!(),
//!         distributor: todo!(),
//!         signer_key_id: todo!(),
//!         signature_algorithm: todo!(),
//!         signature_scope: todo!(),
//!         signature: todo!(),
//!         expires_at: todo!(),
//!         revocation_epoch: todo!(),
//!     })
//! }
//! ```

pub mod abi;
mod canonical;
pub mod cluster;
pub mod codegen;
pub mod cost;
pub mod cpu;
pub mod error;
pub mod kernel;
pub mod key;
pub mod module_cache;
pub mod npu;
pub mod registry;
pub mod selection;
pub mod store;
pub mod support;
pub mod target;
pub mod trust;

#[cfg(any(test, feature = "fixture"))]
pub mod fixture;

#[cfg(test)]
mod p01;

#[cfg(test)]
mod pipeline_tests;

#[cfg(test)]
mod tests;

pub use abi::{
    AbiKind, AdapterAbiVersion, GraphAbiVersion, KernelAbiVersion, StateAbiVersion, VersionRange,
};
pub use codegen::{
    CodegenArtifactDescriptor, CodegenArtifactDescriptorDraft, CodegenCacheKey, CompileOptions,
    EmitterVersion, RelocationKind, RelocationRecord, RelocationTable, ResourceUsage,
    VerificationRecord,
};
pub use cost::{
    CostComponent, KernelCostEstimate, KernelCostModel, KernelCostWeights, PlanCostSite,
    RegionCostAccount,
};
pub use cpu::{
    CodePermissions, CpuAotKernel, CpuJitKernel, ExecutableCode, JitPolicy, WritableCode,
};
pub use error::{
    ArtifactRefusal, KernelRefusal, KernelResult, KeyDefect, UnsupportedKernelReason,
    VariantSubject,
};
pub use kernel::{Kernel, KernelContext, KernelDescriptor, LaunchContext};
pub use key::{KernelKey, KernelKeyDraft, KeyField, RegionOperation, StateKernelAccessProfileId};
pub use module_cache::{
    DriverVersion, FinalModule, FinalModuleCache, FinalModuleKey, JitLinkOptions,
};
pub use npu::{
    AllowlistId, ArtifactSignature, ArtifactSourceClass, DistributionPolicyId, DistributorIdentity,
    ExternalPackageRequirement, LicenseMetadata, LivePlatform, NpuArchitectureId,
    NpuArtifactManifest, NpuArtifactManifestBody, NpuArtifactSource, ProducerIdentity,
    ProvenanceRecord, PublisherIdentity, SbomDocument, SignatureAlgorithm, SignatureScope,
    SignedArtifactRequirement, SignerKeyId,
};
pub use registry::{KernelRegistry, RegisteredKernel};
pub use selection::{
    RegionKernelSelector, SelectionEnvironment, SelectionRecord, SelectionRefusalRecord,
};
pub use store::{ArtifactStore, PublishedArtifact, SealedArtifact, StagedArtifact};
pub use support::{
    RequiredTransform, SupportResult, TransformKind, UnsupportReason, UnsupportedContext,
};
pub use target::{InstructionSetVersion, ModuleFormat, TargetClass, TargetDescriptor};
pub use tenta_core_types::ContentAddress;
pub use trust::{
    AdmissionContext, AdmittedArtifact, AlgorithmPolicy, AuditEntry, CveFinding, CveSbomGate,
    NoSecureClock, ProvisionedClock, RevocationEpoch, SecureClock, SecureTimestamp,
    SignatureVerifier, TrustClause, TrustRoot, TrustStore,
};
