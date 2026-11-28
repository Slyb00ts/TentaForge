// =============================================================================
// File: kernel.rs
// Description: The `Kernel` trait of chapter 13, what it is asked about, and what a launch records.
// Example: kernel.supports(&context)
// =============================================================================

//! Four methods, and the shape of each is a decision.
//!
//! `descriptor` returns a reference to a descriptor the kernel owns, so the key a kernel is filed
//! under comes from the kernel and never from the caller registering it. That is the difference
//! between a family recorded at registration and one recorded at the use site.
//!
//! `supports` takes a whole context and returns the three-valued answer, never a boolean.
//!
//! `estimate_cost` is fallible, because the components add and adding can overflow, and an
//! estimate that saturated would order two plans by a number that stopped counting.
//!
//! `launch` takes the context mutably and records which class of artifact it dispatched. That is
//! not bookkeeping: chapter 13 says the source class is never hidden, and a launch that could
//! decline to say would hide it.

use crate::codegen::CodegenArtifactDescriptor;
use crate::cost::KernelCostEstimate;
use crate::error::KernelResult;
use crate::key::KernelKey;
use crate::npu::ArtifactSourceClass;
use crate::support::SupportResult;
use std::fmt;
use tenta_core_types::CapabilitySet;
use tenta_ir::{Module, RegionId};
use tenta_memory::EventId;
use tenta_plan::{PlanRegion, RegionCost};
use tenta_quant::{KernelVersion, RegisteredSemanticId};

/// What a kernel says about itself.
///
/// The identity is a `RegisteredSemanticId`, which is what a `tenta_compiler::SelectedRegion`
/// names and what a `tenta_plan::PlanVariant` records — the kernel's own registered entry, distinct
/// from the operator semantics in its key. A closed enum of kernel names would be the thing
/// chapter 42 forbids.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelDescriptor {
    identity: RegisteredSemanticId,
    version: KernelVersion,
    key: KernelKey,
    artifact: CodegenArtifactDescriptor,
    source: ArtifactSourceClass,
}

impl KernelDescriptor {
    #[must_use]
    pub const fn new(
        identity: RegisteredSemanticId,
        version: KernelVersion,
        key: KernelKey,
        artifact: CodegenArtifactDescriptor,
        source: ArtifactSourceClass,
    ) -> Self {
        Self {
            identity,
            version,
            key,
            artifact,
            source,
        }
    }

    /// The kernel's own registry identity — what a selection answers with.
    #[must_use]
    pub const fn identity(&self) -> &RegisteredSemanticId {
        &self.identity
    }

    #[must_use]
    pub const fn version(&self) -> &KernelVersion {
        &self.version
    }

    /// The key this kernel is registered under. Read from the kernel, never supplied beside it.
    #[must_use]
    pub const fn key(&self) -> &KernelKey {
        &self.key
    }

    #[must_use]
    pub const fn artifact(&self) -> &CodegenArtifactDescriptor {
        &self.artifact
    }

    /// The class of artifact this kernel runs, always visible.
    ///
    /// It is a field of the *kernel* descriptor rather than of the codegen descriptor, because
    /// chapter 13's eleven-field list for the latter is exact and a twelfth field would put the
    /// cache key and the chapter out of step. What the two have in common is that neither can be
    /// omitted: `new` takes this positionally.
    #[must_use]
    pub const fn source_class(&self) -> ArtifactSourceClass {
        self.source
    }
}

impl fmt::Display for KernelDescriptor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}/v{} [{}] {}",
            self.version.name(),
            self.version.version(),
            self.source_class(),
            self.key
        )
    }
}

/// What a kernel is asked about.
///
/// The module is here because a region is a set of operation identities and a kernel has to be able
/// to read what they are. It arrives out of a `tenta_compiler::RegionSelectionRequest`, which the
/// pipeline can only build from a verified stage — so a kernel cannot be asked about a graph
/// nothing verified. The constructor is crate-private to keep it that way.
#[derive(Clone, Copy, Debug)]
pub struct KernelContext<'context> {
    key: &'context KernelKey,
    region: &'context PlanRegion,
    module: &'context Module,
    neighbourhood: &'context RegionCost,
    device_capabilities: &'context CapabilitySet,
}

impl<'context> KernelContext<'context> {
    pub(crate) const fn new(
        key: &'context KernelKey,
        region: &'context PlanRegion,
        module: &'context Module,
        neighbourhood: &'context RegionCost,
        device_capabilities: &'context CapabilitySet,
    ) -> Self {
        Self {
            key,
            region,
            module,
            neighbourhood,
            device_capabilities,
        }
    }

    #[must_use]
    pub const fn key(&self) -> &'context KernelKey {
        self.key
    }

    #[must_use]
    pub const fn region(&self) -> &'context PlanRegion {
        self.region
    }

    #[must_use]
    pub const fn module(&self) -> &'context Module {
        self.module
    }

    /// The whole-region cost the earlier stages accumulated: layout transforms, memory movement,
    /// transfers, and what fusing the region saves. A kernel that ignores it is estimating in
    /// isolation; a kernel that never received it could not do otherwise.
    #[must_use]
    pub const fn neighbourhood(&self) -> &'context RegionCost {
        self.neighbourhood
    }

    /// What the live device declared. Not what the key requires — the two are compared, and a
    /// declared capability is still only a declaration until the kernel confirms it can use it.
    #[must_use]
    pub const fn device_capabilities(&self) -> &'context CapabilitySet {
        self.device_capabilities
    }
}

/// What a launch is given, and what it must record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchContext {
    region: RegionId,
    completion: EventId,
    dispatched: Option<ArtifactSourceClass>,
}

impl LaunchContext {
    #[must_use]
    pub const fn new(region: RegionId, completion: EventId) -> Self {
        Self {
            region,
            completion,
            dispatched: None,
        }
    }

    #[must_use]
    pub const fn region(&self) -> RegionId {
        self.region
    }

    #[must_use]
    pub const fn completion(&self) -> EventId {
        self.completion
    }

    /// Records the class of artifact that was actually dispatched.
    pub const fn record_source(&mut self, source: ArtifactSourceClass) {
        self.dispatched = Some(source);
    }

    /// The class that was dispatched, `None` if the launch never said.
    #[must_use]
    pub const fn dispatched(&self) -> Option<ArtifactSourceClass> {
        self.dispatched
    }
}

/// One kernel.
#[allow(clippy::module_name_repetitions)]
pub trait Kernel: Send + Sync {
    fn descriptor(&self) -> &KernelDescriptor;
    fn supports(&self, context: &KernelContext<'_>) -> SupportResult;
    fn estimate_cost(&self, context: &KernelContext<'_>) -> KernelResult<KernelCostEstimate>;
    fn launch(&self, context: &mut LaunchContext) -> KernelResult<EventId>;
}
