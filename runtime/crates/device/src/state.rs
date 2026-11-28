// =============================================================================
// File: state.rs
// Description: The state-facing capability groups: what an adapter can bind, encode, tier and
//              recover. Shapes only — TF-P02-013 owns the encoding types themselves.
// Example: StateBindingCapabilities::none()
// =============================================================================

use crate::error::{DeviceError, DeviceResult, VariantSubject};
use std::collections::BTreeSet;
use std::fmt;
use tenta_core_types::CapabilitySet;

// This crate declares the *shape* of capabilities that point at a state encoding, an error
// contract or a quality profile. It deliberately does not define those: `StateEncodingSchema`,
// `Profile`, `Instance`, `Policy` and the transcode graph belong to TF-P02-013, and a device
// abstraction that defined them would own semantics it cannot verify.
use crate::naming::canonical_ref;

canonical_ref!(
    StateEncodingSchemaPattern,
    "A pattern over state encoding schemas an adapter can work with."
);
canonical_ref!(
    StateEncodingProfilePattern,
    "A pattern over state encoding profiles an adapter can work with."
);
canonical_ref!(
    QualityConformanceProfileId,
    "The quality profile a lossy transformation is conformant to."
);
canonical_ref!(
    StateErrorContractTemplateId,
    "The error contract template a lossy edge instantiates."
);
canonical_ref!(
    ErrorPropagationRuleId,
    "The rule by which the error of a lossy edge composes with the error already carried."
);
canonical_ref!(
    KernelCapabilityId,
    "The kernel that implements a transcode edge."
);
canonical_ref!(
    AbiRef,
    "A versioned ABI an import or export is compatible with."
);
canonical_ref!(
    RecoveryDomainId,
    "The durable domain an attempt record lives in."
);
canonical_ref!(
    BindingSchemaRef,
    "The versioned binding schema an adapter binds a batch against.\n\nA reference, not a \
     definition: `BindingSchema` itself belongs to `tenta-plan`, and this crate only records which \
     schema, at which version, an adapter declares it speaks. Chapter 11.4 requires a versioned \
     schema for `FullGraphServing`, so an adapter that names none cannot confirm that scope."
);

/// What a kernel does to state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum StateAccessOperation {
    Read,
    Append,
    Rewrite,
}

/// Which representation of state is being touched.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum StateEncodingPhase {
    AtRest,
    InFlight,
    InUse,
}

/// How the blocks are laid out for that access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum StateLayoutClass {
    Blocked,
    Contiguous,
    Paged,
}

/// The alignment a kernel needs, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AlignmentRequirement(pub u32);

/// One way a kernel of this adapter can touch state directly, without a transcode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateKernelAccessProfile {
    pub operation: StateAccessOperation,
    pub encoding: StateEncodingProfilePattern,
    pub phase: StateEncodingPhase,
    pub layout: StateLayoutClass,
    pub alignment: AlignmentRequirement,
    pub mutable_access: bool,
}

/// Whether an edge of the transcode graph loses anything.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TranscodeCapabilityExactness {
    /// Bit-exact, or exact under a verified transformation.
    Exact,
    /// Lossy. Both the error contract template and the quality profile are part of the declaration
    /// because a lossy edge without them cannot be planned: nothing downstream could bound the
    /// error it introduced or say what conformance it was measured against.
    Lossy {
        error_contract: StateErrorContractTemplateId,
        quality_profile: Option<QualityConformanceProfileId>,
    },
}

/// One edge of the transcode graph this adapter can execute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateTranscodeEdgeCapability {
    pub source: StateEncodingProfilePattern,
    pub target: StateEncodingProfilePattern,
    pub exactness: TranscodeCapabilityExactness,
    pub supported_phases: Vec<StateEncodingPhase>,
    pub error_propagation: Option<ErrorPropagationRuleId>,
    pub kernel: KernelCapabilityId,
}

/// Whether the adapter can calibrate while running.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnlineCalibrationCapabilities {
    pub online: bool,
    /// The calibration result is derivable from the state deterministically, so it need not be
    /// carried durably.
    pub derivable: bool,
}

impl OnlineCalibrationCapabilities {
    #[must_use]
    pub const fn none() -> Self {
        Self {
            online: false,
            derivable: false,
        }
    }
}

/// What an adapter can do with encoded state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateEncodingCapabilities {
    pub supported_schemas: Vec<StateEncodingSchemaPattern>,
    pub supported_profiles: Vec<StateEncodingProfilePattern>,
    pub component_selectors: CapabilitySet,
    pub direct_access: Vec<StateKernelAccessProfile>,
    pub transcode_edges: Vec<StateTranscodeEdgeCapability>,
    pub online_calibration: OnlineCalibrationCapabilities,
    pub numerical_profiles: Vec<QualityConformanceProfileId>,
}

impl StateEncodingCapabilities {
    /// An adapter that declares no encoded state at all.
    #[must_use]
    pub fn none() -> Self {
        Self {
            supported_schemas: Vec::new(),
            supported_profiles: Vec::new(),
            component_selectors: CapabilitySet::new(),
            direct_access: Vec::new(),
            transcode_edges: Vec::new(),
            online_calibration: OnlineCalibrationCapabilities::none(),
            numerical_profiles: Vec::new(),
        }
    }

    /// The profiles that can be read directly by a kernel of this adapter.
    fn directly_accessible(&self) -> BTreeSet<StateEncodingProfilePattern> {
        self.direct_access
            .iter()
            .map(|profile| profile.encoding.clone())
            .collect()
    }

    /// The declared profiles this adapter can neither read directly nor transcode into something
    /// it can read.
    ///
    /// Declaring an encoding a kernel cannot reach is the quiet version of an implicit transcode:
    /// something downstream would have to convert it, and nothing downstream is allowed to.
    #[must_use]
    pub fn unreachable_profiles(&self) -> Vec<StateEncodingProfilePattern> {
        let accessible = self.directly_accessible();
        self.supported_profiles
            .iter()
            .filter(|profile| !self.reaches_access(profile, &accessible))
            .cloned()
            .collect()
    }

    /// Breadth-first search from one profile along the declared transcode edges.
    fn reaches_access(
        &self,
        start: &StateEncodingProfilePattern,
        accessible: &BTreeSet<StateEncodingProfilePattern>,
    ) -> bool {
        let mut seen = BTreeSet::new();
        let mut frontier = vec![start.clone()];
        while let Some(current) = frontier.pop() {
            if accessible.contains(&current) {
                return true;
            }
            if !seen.insert(current.clone()) {
                continue;
            }
            for edge in &self.transcode_edges {
                if edge.source == current {
                    frontier.push(edge.target.clone());
                }
            }
        }
        false
    }
}

/// Whether an import or export declares the ABIs it is compatible with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateImportExportCapabilities {
    pub import: bool,
    pub export: bool,
    pub memory_abi: Option<AbiRef>,
    pub state_abi: Option<AbiRef>,
}

impl StateImportExportCapabilities {
    #[must_use]
    pub const fn none() -> Self {
        Self {
            import: false,
            export: false,
            memory_abi: None,
            state_abi: None,
        }
    }

    /// The ABI surfaces a declared import or export is missing.
    #[must_use]
    pub fn missing_abi(&self) -> Vec<AbiSurface> {
        let mut missing = Vec::new();
        if !(self.import || self.export) {
            return missing;
        }
        if self.memory_abi.is_none() {
            missing.push(AbiSurface::Memory);
        }
        if self.state_abi.is_none() {
            missing.push(AbiSurface::State);
        }
        missing
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AbiSurface {
    Memory,
    State,
}

impl fmt::Display for AbiSurface {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Memory => "a memory ABI",
            Self::State => "a state ABI",
        })
    }
}

/// Where a checkpoint may be taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CheckpointGranularity {
    None,
    StepBoundary,
    Block,
}

/// How a new representation of a state becomes visible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RepresentationUpdateProtocol {
    /// No protocol: the representation is whatever is in memory.
    None,
    /// The device mutates in place. Copy-on-write over this cannot be published atomically.
    InPlaceMutation,
    /// A new version is published atomically, which is what copy-on-write needs to be safe.
    AtomicVersionPublication,
}

/// What an adapter can bind as state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateBindingCapabilities {
    pub external_state: bool,
    pub block_addressable_state: bool,
    pub block_tables: bool,
    pub shared_immutable_prefix_blocks: bool,
    pub copy_on_write_tail: bool,
    pub import_export: StateImportExportCapabilities,
    pub checkpoint_granularity: CheckpointGranularity,
    pub private_generation_append: bool,
    pub requires_contiguous_materialization: bool,
    pub representation_update_protocol: RepresentationUpdateProtocol,
    pub logical_state_indirection: bool,
    pub submit_version_preconditions: bool,
    pub atomic_compare_and_resolve: bool,
    /// The versioned binding schema this adapter speaks, when it declares one.
    ///
    /// `None` means the adapter names no schema at all, which chapter 11.4 makes incompatible with
    /// `FullGraphServing`: batch mutation without recompiling the model needs a schema whose
    /// version both sides can check, and an unnamed one cannot be checked.
    pub binding_schema: Option<BindingSchemaRef>,
}

impl StateBindingCapabilities {
    /// An adapter that binds nothing: every answer is no, stated.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            external_state: false,
            block_addressable_state: false,
            block_tables: false,
            shared_immutable_prefix_blocks: false,
            copy_on_write_tail: false,
            import_export: StateImportExportCapabilities::none(),
            checkpoint_granularity: CheckpointGranularity::None,
            private_generation_append: false,
            requires_contiguous_materialization: false,
            representation_update_protocol: RepresentationUpdateProtocol::None,
            logical_state_indirection: false,
            submit_version_preconditions: false,
            atomic_compare_and_resolve: false,
            binding_schema: None,
        }
    }
}

/// Which tier a state replica lives in.
///
/// The name grants nothing: `DeviceLocal` implies no performance and `LocalPersistent` implies no
/// durability without the capability that says so, which is the only reason this enum is here —
/// the verifier has to know which declared tiers claim to survive a crash.
///
/// Deliberately *only* the kind. A tier bound to a `MemorySpaceId`, with a capacity and a
/// placement policy, is what TF-P02-006 is chartered to model; carrying a second, poorer version
/// of that type here would give the workspace two tier types to keep in step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum StateTierKind {
    DeviceLocal,
    HostPinned,
    HostPageable,
    LocalPersistent,
    RemoteMemory,
    RemotePersistent,
}

impl StateTierKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeviceLocal => "device-local",
            Self::HostPinned => "host-pinned",
            Self::HostPageable => "host-pageable",
            Self::LocalPersistent => "local-persistent",
            Self::RemoteMemory => "remote-memory",
            Self::RemotePersistent => "remote-persistent",
        }
    }

    /// Whether this tier claims to survive a crash, which is what pulls in the integrity contract.
    #[must_use]
    pub const fn is_persistent(self) -> bool {
        matches!(self, Self::LocalPersistent | Self::RemotePersistent)
    }

    pub fn parse(text: &str) -> DeviceResult<Self> {
        match text {
            "device-local" => Ok(Self::DeviceLocal),
            "host-pinned" => Ok(Self::HostPinned),
            "host-pageable" => Ok(Self::HostPageable),
            "local-persistent" => Ok(Self::LocalPersistent),
            "remote-memory" => Ok(Self::RemoteMemory),
            "remote-persistent" => Ok(Self::RemotePersistent),
            _ => Err(DeviceError::UnknownVariant {
                subject: VariantSubject::StateTierKind,
            }),
        }
    }
}

impl fmt::Display for StateTierKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What a persistent tier does to survive a crash.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PersistentIntegrityCapabilities {
    pub checksum: bool,
    pub write_ahead_log: bool,
    /// The manifest that makes a written payload visible is published atomically. Without it, a
    /// write acknowledgement is not durability.
    pub atomic_manifest_publication: bool,
    pub crypto_erase: bool,
}

impl PersistentIntegrityCapabilities {
    #[must_use]
    pub const fn none() -> Self {
        Self {
            checksum: false,
            write_ahead_log: false,
            atomic_manifest_publication: false,
            crypto_erase: false,
        }
    }

    /// The guarantees a persistent tier needs and this declaration does not make.
    #[must_use]
    pub fn missing(self) -> Vec<PersistenceGuarantee> {
        let mut missing = Vec::new();
        if !self.checksum {
            missing.push(PersistenceGuarantee::Checksum);
        }
        if !self.write_ahead_log {
            missing.push(PersistenceGuarantee::WriteAheadLog);
        }
        if !self.atomic_manifest_publication {
            missing.push(PersistenceGuarantee::AtomicManifestPublication);
        }
        missing
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PersistenceGuarantee {
    Checksum,
    WriteAheadLog,
    AtomicManifestPublication,
}

impl fmt::Display for PersistenceGuarantee {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Checksum => "a checksum",
            Self::WriteAheadLog => "a write-ahead log",
            Self::AtomicManifestPublication => "atomic manifest publication",
        })
    }
}

/// Where state can live and how it moves between tiers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateTierCapabilities {
    /// The tiers this adapter can place state in. The kind and nothing else: what backs a tier is
    /// the memory runtime's question.
    pub tiers: Vec<StateTierKind>,
    pub async_prefetch: bool,
    pub async_writeback: bool,
    pub cross_tier_copy: bool,
    pub persistent_integrity: PersistentIntegrityCapabilities,
}

impl StateTierCapabilities {
    #[must_use]
    pub const fn none() -> Self {
        Self {
            tiers: Vec::new(),
            async_prefetch: false,
            async_writeback: false,
            cross_tier_copy: false,
            persistent_integrity: PersistentIntegrityCapabilities::none(),
        }
    }

    #[must_use]
    pub fn declares_persistent_tier(&self) -> bool {
        self.tiers.iter().any(|tier| tier.is_persistent())
    }

    /// The declared tiers that claim to survive a crash.
    pub fn persistent_tiers(&self) -> impl Iterator<Item = StateTierKind> + '_ {
        self.tiers
            .iter()
            .copied()
            .filter(|tier| tier.is_persistent())
    }
}

/// How much an adapter's answer about one attempt is worth after a crash.
///
/// **This is not `tenta_executor::recovery::AttemptRecoveryLevel`, and it was called that until
/// 2026-08-22.** The two ladders never had a variant in common: this one grades *how much an
/// answer is worth* — nothing, ambiguous, durable — and applies separately to the query and the
/// dedupe halves of [`AttemptRecoveryCapabilities`]. The executor's grades *which durable
/// functions one operation kind requires* — `None`, `DurableAttemptQuery`,
/// `DurableAttemptQueryAndDedupe` — one value per `BackendOperationKind`. Sharing the name cost
/// exactly what a shared name costs: the ABI seam in
/// [`crate::plugin::registry`] tested `!= None`, and a backend that declared `BestEffort` — that
/// is, explicitly *not* durable — was admitted through the `durable-attempt-query` and
/// `durable-attempt-dedupe` predicates, the second of which makes `dispatch_deduplicated` a
/// required function. Whether the two contracts eventually become one type is `TF-P02-030`'s
/// decision; until then they are two names because they are two things.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AttemptRecoveryAssurance {
    /// Nothing survives.
    None,
    /// A best-effort answer, which a caller must treat as ambiguous. Explicitly *not* durable: an
    /// ambiguous answer is the one thing a deduplicating dispatch cannot be built on.
    BestEffort,
    /// A durable answer that survives the process.
    Durable,
}

impl AttemptRecoveryAssurance {
    /// Whether this assurance is the one the word `durable` names.
    ///
    /// The predicate the ABI derives is called `durable-attempt-query`, so this is the question it
    /// has to ask. It is a named method rather than a comparison at the seam because the seam used
    /// to ask a different question — `!= None` — and read as if it asked this one.
    #[must_use]
    pub const fn is_durable(self) -> bool {
        matches!(self, Self::Durable)
    }
}

/// What an adapter promises about finding out whether an attempt happened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttemptRecoveryCapabilities {
    pub query: AttemptRecoveryAssurance,
    pub dedupe: AttemptRecoveryAssurance,
    pub durable_domain: Option<RecoveryDomainId>,
    pub retention_seconds: Option<u64>,
    pub lease_millis: u64,
    pub max_resolution_millis: Option<u64>,
    /// Whether a takeover carries the recovery position across processes. When it does not, the
    /// answer after a takeover has to be `Ambiguous`, and that has to be declared.
    pub takeover_portable_semantics: bool,
    pub ambiguous_on_takeover: bool,
}

impl AttemptRecoveryCapabilities {
    /// An adapter that promises nothing, stated.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            query: AttemptRecoveryAssurance::None,
            dedupe: AttemptRecoveryAssurance::None,
            durable_domain: None,
            retention_seconds: None,
            lease_millis: 0,
            max_resolution_millis: None,
            takeover_portable_semantics: false,
            ambiguous_on_takeover: true,
        }
    }

    #[must_use]
    pub const fn declares_durable(&self) -> bool {
        self.query.is_durable() || self.dedupe.is_durable()
    }

    /// What a durable recovery declaration is missing.
    #[must_use]
    pub fn missing(&self) -> Vec<RecoveryRequirement> {
        let mut missing = Vec::new();
        if !self.declares_durable() {
            // A non-durable adapter still has to say what a takeover means.
            if !self.takeover_portable_semantics && !self.ambiguous_on_takeover {
                missing.push(RecoveryRequirement::AmbiguousOnTakeover);
            }
            return missing;
        }
        if self.durable_domain.is_none() {
            missing.push(RecoveryRequirement::DurableDomain);
        }
        if self.retention_seconds.is_none_or(|seconds| seconds == 0) {
            missing.push(RecoveryRequirement::Retention);
        }
        if self.lease_millis == 0 {
            missing.push(RecoveryRequirement::PositiveLease);
        }
        if self.max_resolution_millis.is_none_or(|millis| millis == 0) {
            missing.push(RecoveryRequirement::FiniteMaxResolution);
        }
        if !self.takeover_portable_semantics && !self.ambiguous_on_takeover {
            missing.push(RecoveryRequirement::AmbiguousOnTakeover);
        }
        missing
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RecoveryRequirement {
    DurableDomain,
    Retention,
    PositiveLease,
    FiniteMaxResolution,
    AmbiguousOnTakeover,
}

impl fmt::Display for RecoveryRequirement {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::DurableDomain => "a durable recovery domain",
            Self::Retention => "a positive retention",
            Self::PositiveLease => "a positive lease",
            Self::FiniteMaxResolution => "a finite maximum resolution time",
            Self::AmbiguousOnTakeover => "an ambiguous answer after a takeover",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(name: &str) -> StateEncodingProfilePattern {
        StateEncodingProfilePattern::new(name, 1).expect("canonical")
    }

    fn access(name: &str) -> StateKernelAccessProfile {
        StateKernelAccessProfile {
            operation: StateAccessOperation::Read,
            encoding: profile(name),
            phase: StateEncodingPhase::InUse,
            layout: StateLayoutClass::Blocked,
            alignment: AlignmentRequirement(256),
            mutable_access: false,
        }
    }

    fn edge(source: &str, target: &str) -> StateTranscodeEdgeCapability {
        StateTranscodeEdgeCapability {
            source: profile(source),
            target: profile(target),
            exactness: TranscodeCapabilityExactness::Exact,
            supported_phases: vec![StateEncodingPhase::InUse],
            error_propagation: None,
            kernel: KernelCapabilityId::new("transcode", 1).expect("canonical"),
        }
    }

    #[test]
    fn an_encoding_is_reachable_only_through_access_or_a_transcode_path() {
        let reachable = StateEncodingCapabilities {
            supported_profiles: vec![profile("kv-fp8"), profile("kv-int4")],
            direct_access: vec![access("kv-fp16")],
            transcode_edges: vec![edge("kv-fp8", "kv-fp16"), edge("kv-int4", "kv-fp8")],
            ..StateEncodingCapabilities::none()
        };
        assert!(reachable.unreachable_profiles().is_empty());

        let stranded = StateEncodingCapabilities {
            supported_profiles: vec![profile("kv-int4")],
            direct_access: vec![access("kv-fp16")],
            transcode_edges: Vec::new(),
            ..StateEncodingCapabilities::none()
        };
        assert_eq!(stranded.unreachable_profiles(), vec![profile("kv-int4")]);
    }

    #[test]
    fn tier_names_grant_nothing_and_unknown_names_are_refused() {
        assert!(StateTierKind::LocalPersistent.is_persistent());
        assert!(!StateTierKind::DeviceLocal.is_persistent());
        assert_eq!(
            StateTierKind::parse("nvme"),
            Err(DeviceError::UnknownVariant {
                subject: VariantSubject::StateTierKind
            })
        );
        assert_eq!(
            PersistentIntegrityCapabilities::none().missing(),
            vec![
                PersistenceGuarantee::Checksum,
                PersistenceGuarantee::WriteAheadLog,
                PersistenceGuarantee::AtomicManifestPublication
            ]
        );
    }
}
