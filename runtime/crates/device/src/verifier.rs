// =============================================================================
// File: verifier.rs
// Description: The dependency verifier. A declaration that contradicts itself is refused here, and
//              nothing else in the crate can hand an unverified declaration to a planner.
// Example: let verified = verify(declaration)?;  // the only way to build VerifiedCapabilities
// =============================================================================

use crate::capabilities::DeviceCapabilities;
use crate::compliance::{ComplianceScope, ConfirmedScopes, ScopeDependency};
use crate::concurrency::{BatchMutationRequirement, ConcurrencyDefect, PreemptionRequirement};
use crate::descriptor::AdapterClass;
use crate::isolation::{ExecutionIsolationMode, IsolationGuarantee};
use crate::profile::{FactValue, ResolvedProfile};
use crate::state::{
    AbiSurface, PersistenceGuarantee, RecoveryRequirement, StateEncodingProfilePattern,
    StateTierKind, TranscodeCapabilityExactness,
};
use std::fmt;
use tenta_core_types::CapabilityId;

/// The namespace `ExecutionConcurrencyCapabilities` owns.
///
/// A profile fact in this namespace is a second concurrency flag by another name. Two places that
/// have to agree about how much a device can do at once will disagree, so the second place is
/// refused rather than reconciled.
pub const RESERVED_CONCURRENCY_NAMESPACE: &str = "execution-concurrency";

/// One way a declaration contradicts itself.
///
/// `#[non_exhaustive]` with no catch-all: a rule nobody has written yet must not decode as one
/// somebody already handles.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CapabilityDefect {
    /// Shared prefix blocks without block-addressable state: there are no blocks to share.
    SharedPrefixWithoutBlockAddressableState,
    /// Copy-on-write without atomic version publication: the tail becomes visible before the
    /// version that describes it.
    CopyOnWriteWithoutAtomicVersionPublication,
    /// Import or export declared without the ABI that would make it mean anything.
    ImportExportWithoutAbi { missing: AbiSurface },
    /// Preemption declared without the safe point it would resume from, or without its costs.
    PreemptionWithout { missing: PreemptionRequirement },
    /// Continuous batching over a mutation protocol that cannot express it.
    ContinuousBatchingWithout { missing: BatchMutationRequirement },
    /// `PerSlot` without one of the four guarantees it consists of.
    PerSlotWithout { missing: IsolationGuarantee },
    /// Cross-tenant batching under an isolation mode that cannot carry two tenants at all.
    CrossTenantBatchingWithoutPerSlot,
    /// A declared encoding no kernel can read and no transcode path reaches.
    StateEncodingUnreachable {
        profile: StateEncodingProfilePattern,
    },
    /// A lossy edge without the quality profile its error would be measured against.
    LossyTranscodeWithoutQualityProfile {
        source: StateEncodingProfilePattern,
        target: StateEncodingProfilePattern,
    },
    /// A lossy edge without a rule for composing its error with the error already carried.
    LossyTranscodeWithoutErrorPropagation {
        source: StateEncodingProfilePattern,
        target: StateEncodingProfilePattern,
    },
    /// A lossy edge naming a quality profile the adapter never declared conformance to.
    LossyTranscodeQualityProfileUndeclared {
        source: StateEncodingProfilePattern,
        target: StateEncodingProfilePattern,
    },
    /// A tier claiming to survive a crash without what surviving one takes.
    PersistentTierWithout {
        tier: StateTierKind,
        missing: PersistenceGuarantee,
    },
    /// `FullGraphServing` without one of the things chapter 11.4 requires.
    FullGraphServingWithout {
        missing: FullGraphServingRequirement,
    },
    /// A durable recovery promise missing a part that makes it durable.
    RecoveryAttemptWithout { missing: RecoveryRequirement },
    /// A profile declaring concurrency beside `ExecutionConcurrencyCapabilities`.
    DuplicateConcurrencySource { fact: CapabilityId },
    /// A concurrency declaration that contradicts itself.
    ConcurrencyInconsistent { defect: ConcurrencyDefect },
    /// A managed-graph adapter claiming more than one request per invocation.
    ManagedGraphBeyondSingleInvocation { detail: ManagedGraphDefect },
    /// A confirmed scope whose declared dependency was not confirmed.
    ComplianceDependencyMissing {
        scope: ComplianceScope,
        dependency: ScopeDependency,
    },
    /// A property declared without the property in the same declaration that makes it possible.
    ///
    /// This is the rule that keeps a capability group from being a declaration nobody verifies:
    /// every field that has a prerequisite inside the declaration is checked against it here.
    DeclaredWithout {
        claim: DeclaredProperty,
        missing: DeclaredProperty,
    },
    /// Two properties of one declaration that cannot both be true.
    ContradictoryDeclaration {
        claim: DeclaredProperty,
        contradicts: DeclaredProperty,
    },
    /// A confirmed compliance scope whose own definition names a capability the adapter did not
    /// declare. Confirming the scope without it would make the planner ask for work the adapter
    /// never said it could do.
    ConfirmedScopeWithoutCapability {
        scope: ComplianceScope,
        missing: DeclaredProperty,
    },
    /// A profile fact and the typed declaration disagree about the same property. The profile layer
    /// and the discovery layer are the two places that have to agree, so the disagreement is a
    /// refusal here rather than something a reviewer is expected to notice.
    ProfileContradictsCapabilities {
        fact: CapabilityId,
        declared: FactValue,
        capability: FactValue,
    },
}

/// One named property of a declaration, used by the rules that check a field against the field it
/// depends on.
///
/// Written as one closed vocabulary rather than a variant per rule: the fields these name were, in
/// an earlier version of this crate, written by constructors and read by nothing, which is exactly
/// the "declarative structure nobody verifies" this card names as its own top risk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DeclaredProperty {
    PeerAccess,
    PeerAtomics,
    RdmaMemoryRegistration,
    RdmaDeviceDirect,
    RdmaRegisteredBytes,
    ExternalState,
    BlockAddressableState,
    BlockTables,
    PrivateGenerationAppend,
    ContiguousMaterialization,
    SharedPrefixBlocks,
    StateImport,
    AsyncPrefetch,
    AsyncWriteback,
    CrossTierCopy,
    TwoStateTiers,
    StateEncodingSchemas,
    StateEncodingProfiles,
    ComponentSelectors,
    OnlineCalibration,
    DerivableCalibration,
    DynamicShapes,
    RaggedSequences,
    NonZeroMaxRank,
}

impl fmt::Display for DeclaredProperty {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::PeerAccess => "peer access",
            Self::PeerAtomics => "peer atomics",
            Self::RdmaMemoryRegistration => "RDMA memory registration",
            Self::RdmaDeviceDirect => "RDMA device-direct",
            Self::RdmaRegisteredBytes => "a non-zero RDMA registration limit",
            Self::ExternalState => "externally owned state",
            Self::BlockAddressableState => "block-addressable state",
            Self::BlockTables => "block tables",
            Self::PrivateGenerationAppend => "private generation append",
            Self::ContiguousMaterialization => "contiguous materialization",
            Self::SharedPrefixBlocks => "shared immutable prefix blocks",
            Self::StateImport => "state import",
            Self::AsyncPrefetch => "asynchronous prefetch",
            Self::AsyncWriteback => "asynchronous writeback",
            Self::CrossTierCopy => "cross-tier copy",
            Self::TwoStateTiers => "two state tiers",
            Self::StateEncodingSchemas => "a declared state encoding schema",
            Self::StateEncodingProfiles => "a declared state encoding profile",
            Self::ComponentSelectors => "component selectors",
            Self::OnlineCalibration => "online calibration",
            Self::DerivableCalibration => "derivable calibration",
            Self::DynamicShapes => "dynamic shapes",
            Self::RaggedSequences => "ragged sequences",
            Self::NonZeroMaxRank => "a non-zero maximum rank",
        })
    }
}

/// What `FullGraphServing` is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FullGraphServingRequirement {
    BlockAddressableState,
    RequestSlots,
    PerSlotIsolation,
    LogicalStateIndirection,
    SubmitVersionPreconditions,
    AtomicCompareAndResolve,
    AtomicVersionPublication,
    CopyOnWriteTail,
    SharedPrefixBlocks,
    ImportExport,
    CheckpointSafePoints,
    BatchMutationProtocol,
    /// Chapter 11.4 asks for "a versioned binding schema and an appropriate batch mutation
    /// protocol without recompiling the whole model". The protocol half was checked; the schema half was not, so
    /// an adapter that named no schema at all confirmed the scope.
    VersionedBindingSchema,
}

impl fmt::Display for FullGraphServingRequirement {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::BlockAddressableState => "block-addressable state",
            Self::RequestSlots => "more than one request slot",
            Self::PerSlotIsolation => "per-slot isolation",
            Self::LogicalStateIndirection => "logical state indirection",
            Self::SubmitVersionPreconditions => "submit version preconditions",
            Self::AtomicCompareAndResolve => "atomic compare-and-resolve",
            Self::AtomicVersionPublication => "atomic version publication",
            Self::CopyOnWriteTail => "a copy-on-write tail",
            Self::SharedPrefixBlocks => "shared immutable prefix blocks",
            Self::ImportExport => "import and export",
            Self::CheckpointSafePoints => "checkpoint safe points",
            Self::BatchMutationProtocol => "a batch mutation protocol",
            Self::VersionedBindingSchema => "a versioned binding schema",
        })
    }
}

/// How a managed-graph adapter can claim more than its contract allows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ManagedGraphDefect {
    /// One invocation carries exactly one request, one admission and one security context.
    MultipleRequestSlots,
    CrossTenantBatching,
    /// A device-native fence may be absent; a host-observable completion may not.
    NoHostObservableCompletion,
}

impl fmt::Display for CapabilityDefect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SharedPrefixWithoutBlockAddressableState => {
                formatter.write_str("shared prefix blocks without block-addressable state")
            }
            Self::CopyOnWriteWithoutAtomicVersionPublication => {
                formatter.write_str("copy-on-write without atomic version publication")
            }
            Self::ImportExportWithoutAbi { missing } => {
                write!(formatter, "import or export without {missing}")
            }
            Self::PreemptionWithout { missing } => {
                write!(formatter, "preemption without {missing}")
            }
            Self::ContinuousBatchingWithout { missing } => {
                write!(formatter, "continuous batching without {missing}")
            }
            Self::PerSlotWithout { missing } => {
                write!(formatter, "per-slot isolation without {missing}")
            }
            Self::CrossTenantBatchingWithoutPerSlot => {
                formatter.write_str("cross-tenant batching without per-slot isolation")
            }
            Self::StateEncodingUnreachable { profile } => {
                write!(formatter, "state encoding {profile} is unreachable")
            }
            Self::LossyTranscodeWithoutQualityProfile { source, target } => write!(
                formatter,
                "lossy transcode {source} to {target} has no quality profile"
            ),
            Self::LossyTranscodeWithoutErrorPropagation { source, target } => write!(
                formatter,
                "lossy transcode {source} to {target} has no error propagation rule"
            ),
            Self::LossyTranscodeQualityProfileUndeclared { source, target } => write!(
                formatter,
                "lossy transcode {source} to {target} names an undeclared quality profile"
            ),
            Self::PersistentTierWithout { tier, missing } => {
                write!(formatter, "persistent tier {tier} without {missing}")
            }
            Self::FullGraphServingWithout { missing } => {
                write!(formatter, "full graph serving without {missing}")
            }
            Self::RecoveryAttemptWithout { missing } => {
                write!(formatter, "durable recovery without {missing}")
            }
            Self::DuplicateConcurrencySource { fact } => write!(
                formatter,
                "{fact} declares concurrency beside the concurrency capabilities"
            ),
            Self::ConcurrencyInconsistent { defect } => {
                write!(formatter, "concurrency declaration: {defect}")
            }
            Self::ManagedGraphBeyondSingleInvocation { detail } => {
                write!(formatter, "managed graph adapter: {detail}")
            }
            Self::ComplianceDependencyMissing { scope, dependency } => {
                write!(formatter, "{scope} is confirmed without {dependency}")
            }
            Self::DeclaredWithout { claim, missing } => {
                write!(formatter, "{claim} declared without {missing}")
            }
            Self::ContradictoryDeclaration { claim, contradicts } => {
                write!(formatter, "{claim} cannot be declared beside {contradicts}")
            }
            Self::ConfirmedScopeWithoutCapability { scope, missing } => {
                write!(formatter, "{scope} is confirmed without {missing}")
            }
            Self::ProfileContradictsCapabilities {
                fact,
                declared,
                capability,
            } => write!(
                formatter,
                "profile says {fact} is {declared} and the declaration says {capability}"
            ),
        }
    }
}

impl fmt::Display for ManagedGraphDefect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::MultipleRequestSlots => "more than one request per invocation",
            Self::CrossTenantBatching => "cross-tenant batching",
            Self::NoHostObservableCompletion => "no host-observable completion",
        })
    }
}

/// Every defect of one declaration, reported together.
///
/// All of them, not the first: an adapter author fixing one rule at a time would take as many
/// iterations as there are mistakes, and the second mistake is often the explanation for the first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapabilityDefects(Vec<CapabilityDefect>);

impl CapabilityDefects {
    pub fn iter(&self) -> impl Iterator<Item = &CapabilityDefect> {
        self.0.iter()
    }

    #[must_use]
    pub fn contains(&self, defect: &CapabilityDefect) -> bool {
        self.0.contains(defect)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl fmt::Display for CapabilityDefects {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("capability declaration is inconsistent: ")?;
        for (index, defect) in self.0.iter().enumerate() {
            if index > 0 {
                formatter.write_str("; ")?;
            }
            write!(formatter, "{defect}")?;
        }
        Ok(())
    }
}

/// Everything one adapter claims, before anybody has checked it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapabilityDeclaration {
    pub capabilities: DeviceCapabilities,
    pub scopes: ConfirmedScopes,
    /// Where the values came from. The verifier reads it for the reserved concurrency namespace;
    /// it is kept afterwards so a planner can see the provenance of what it is trusting.
    pub profile: ResolvedProfile,
    pub adapter_class: AdapterClass,
}

/// A declaration the verifier accepted.
///
/// The only constructor is [`verify`]. `Device::capabilities` returns this rather than
/// [`DeviceCapabilities`], so an unchecked declaration cannot reach a planner through the device
/// boundary at all — which is the difference between a rule and a rule that holds.
///
/// The field is private, so the wrapper cannot be built around a declaration nobody checked:
///
/// ```compile_fail
/// use tenta_device::capabilities::DeviceCapabilities;
/// use tenta_device::compliance::ConfirmedScopes;
/// use tenta_device::descriptor::AdapterClass;
/// use tenta_device::profile::ResolvedProfile;
/// use tenta_device::verifier::{CapabilityDeclaration, VerifiedCapabilities};
///
/// # fn main() {
/// let declaration = CapabilityDeclaration {
///     capabilities: DeviceCapabilities::minimal(),
///     scopes: ConfirmedScopes::new(),
///     profile: ResolvedProfile::empty(),
///     adapter_class: AdapterClass::Programmable,
/// };
/// let unchecked = VerifiedCapabilities { declaration };
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedCapabilities {
    declaration: CapabilityDeclaration,
}

impl VerifiedCapabilities {
    #[must_use]
    pub const fn capabilities(&self) -> &DeviceCapabilities {
        &self.declaration.capabilities
    }

    #[must_use]
    pub const fn scopes(&self) -> &ConfirmedScopes {
        &self.declaration.scopes
    }

    #[must_use]
    pub const fn profile(&self) -> &ResolvedProfile {
        &self.declaration.profile
    }

    #[must_use]
    pub const fn adapter_class(&self) -> &AdapterClass {
        &self.declaration.adapter_class
    }

    /// Whether one scope was confirmed. Asked one scope at a time, never as "at least".
    #[must_use]
    pub fn confirms(&self, scope: &ComplianceScope) -> bool {
        self.declaration.scopes.confirms(scope)
    }
}

/// Checks a declaration against every dependency rule and returns it verified, or every way it is
/// inconsistent.
///
/// Nothing here corrects a declaration. A profile that says two incompatible things is a profile
/// somebody has to fix; a verifier that repaired it heuristically would be inventing hardware.
pub fn verify(
    declaration: CapabilityDeclaration,
) -> Result<VerifiedCapabilities, CapabilityDefects> {
    let mut defects = Vec::new();
    let capabilities = &declaration.capabilities;
    let binding = &capabilities.state_binding;
    let isolation = &capabilities.execution_isolation;

    // Rule: shared prefix blocks need blocks.
    if binding.shared_immutable_prefix_blocks && !binding.block_addressable_state {
        defects.push(CapabilityDefect::SharedPrefixWithoutBlockAddressableState);
    }

    // Rule: copy-on-write needs the version publication that makes the tail visible atomically.
    if binding.copy_on_write_tail
        && binding.representation_update_protocol
            != crate::state::RepresentationUpdateProtocol::AtomicVersionPublication
    {
        defects.push(CapabilityDefect::CopyOnWriteWithoutAtomicVersionPublication);
    }

    // Rule: import and export need a memory and a state ABI.
    for missing in binding.import_export.missing_abi() {
        defects.push(CapabilityDefect::ImportExportWithoutAbi { missing });
    }

    // Rule: preemption needs a committed safe point and its costs.
    for missing in capabilities.execution_concurrency.preemption.missing() {
        defects.push(CapabilityDefect::PreemptionWithout { missing });
    }

    // Rule: continuous batching needs a legal mutation protocol. Whether it is claimed is read off
    // the one concurrency group rather than off a flag beside it.
    if capabilities.claims_continuous_batching() {
        for missing in capabilities
            .batch_mutation
            .missing_for_continuous_batching()
        {
            defects.push(CapabilityDefect::ContinuousBatchingWithout { missing });
        }
    }

    // Rule: per-slot isolation is all four guarantees or it is not per-slot. Reported once, here:
    // cross-tenant batching below needs the same guarantees and must not restate them.
    if isolation.mode == ExecutionIsolationMode::PerSlot {
        for missing in isolation.missing_guarantees() {
            defects.push(CapabilityDefect::PerSlotWithout { missing });
        }
    }

    // Rule: cross-tenant batching requires per-slot isolation, with everything it implies. Under
    // per-slot the missing guarantees are already reported; under any other mode the mode itself
    // is the defect.
    if isolation.cross_tenant_batching && isolation.mode != ExecutionIsolationMode::PerSlot {
        defects.push(CapabilityDefect::CrossTenantBatchingWithoutPerSlot);
    }

    // Rule: a declared encoding must be readable directly or reachable by transcode.
    for profile in capabilities.state_encoding.unreachable_profiles() {
        defects.push(CapabilityDefect::StateEncodingUnreachable { profile });
    }

    // Rule: a lossy edge carries a quality profile, a declared conformance and a propagation rule.
    for edge in &capabilities.state_encoding.transcode_edges {
        let TranscodeCapabilityExactness::Lossy {
            quality_profile, ..
        } = &edge.exactness
        else {
            continue;
        };
        match quality_profile {
            None => defects.push(CapabilityDefect::LossyTranscodeWithoutQualityProfile {
                source: edge.source.clone(),
                target: edge.target.clone(),
            }),
            Some(profile)
                if !capabilities
                    .state_encoding
                    .numerical_profiles
                    .contains(profile) =>
            {
                defects.push(CapabilityDefect::LossyTranscodeQualityProfileUndeclared {
                    source: edge.source.clone(),
                    target: edge.target.clone(),
                });
            }
            Some(_) => {}
        }
        if edge.error_propagation.is_none() {
            defects.push(CapabilityDefect::LossyTranscodeWithoutErrorPropagation {
                source: edge.source.clone(),
                target: edge.target.clone(),
            });
        }
    }

    // Rule: a persistent tier needs integrity and an atomically published manifest.
    if capabilities.state_tiering.declares_persistent_tier() {
        let missing = capabilities.state_tiering.persistent_integrity.missing();
        for tier in capabilities.state_tiering.persistent_tiers() {
            for requirement in &missing {
                defects.push(CapabilityDefect::PersistentTierWithout {
                    tier,
                    missing: *requirement,
                });
            }
        }
    }

    // Rule: full graph serving is the whole list of chapter 11.4, or it is not confirmed.
    if declaration
        .scopes
        .confirms(&ComplianceScope::FullGraphServing)
    {
        for missing in full_graph_serving_gaps(capabilities) {
            defects.push(CapabilityDefect::FullGraphServingWithout { missing });
        }
    }

    // Rule: a durable recovery promise is complete or it is not durable.
    for missing in capabilities.attempt_recovery.missing() {
        defects.push(CapabilityDefect::RecoveryAttemptWithout { missing });
    }

    // Rule: concurrency has one source of truth, and the profile may not open a second.
    for defect in capabilities.execution_concurrency.inconsistencies() {
        defects.push(CapabilityDefect::ConcurrencyInconsistent { defect });
    }
    for (capability, fact) in declaration.profile.iter() {
        if capability.namespace() == RESERVED_CONCURRENCY_NAMESPACE {
            defects.push(CapabilityDefect::DuplicateConcurrencySource {
                fact: capability.clone(),
            });
            continue;
        }
        // Rule: where a profile fact names a property this crate also types, the two must agree.
        // The profile layer and the typed declaration are the pair that has to be kept in step, so
        // the check is here rather than in a reviewer's head. A fact naming something this crate
        // does not type is left alone: a profile may carry more than the device abstraction knows.
        if let Some(typed) = typed_value(capabilities, capability)
            && typed != fact.value
        {
            // One legal way the two may differ: a static layer that declared a correction of
            // exactly this value, because the adapter is known to report it wrongly. The
            // correction names what it replaces, so "the profile corrects the driver" and "the
            // profile contradicts the device" stay distinguishable — which is the objection that
            // kept corrections out of this crate until now.
            let corrects_the_declaration = fact
                .source
                .correction
                .as_ref()
                .is_some_and(|correction| correction.replaced == typed);
            if !corrects_the_declaration {
                defects.push(CapabilityDefect::ProfileContradictsCapabilities {
                    fact: capability.clone(),
                    declared: fact.value.clone(),
                    capability: typed,
                });
            }
        }
    }

    // Rules: every declared property is checked against the property it needs.
    //
    // Before these existed, fifteen public fields were written by constructors and read by nothing
    // in the workspace — `peer_atomics`, the RDMA group, `block_tables`, `private_generation_append`,
    // `requires_contiguous_materialization`, the tiering trio, the encoding trio and the whole
    // shape group. A field nobody reads is a field nobody can contradict.
    let peer = &capabilities.peer_access;
    if peer.peer_atomics && !peer.peer_access {
        defects.push(CapabilityDefect::DeclaredWithout {
            claim: DeclaredProperty::PeerAtomics,
            missing: DeclaredProperty::PeerAccess,
        });
    }
    let rdma = &capabilities.rdma;
    if rdma.device_direct && !rdma.memory_registration {
        defects.push(CapabilityDefect::DeclaredWithout {
            claim: DeclaredProperty::RdmaDeviceDirect,
            missing: DeclaredProperty::RdmaMemoryRegistration,
        });
    }
    if rdma.max_registered_bytes > 0 && !rdma.memory_registration {
        defects.push(CapabilityDefect::DeclaredWithout {
            claim: DeclaredProperty::RdmaRegisteredBytes,
            missing: DeclaredProperty::RdmaMemoryRegistration,
        });
    }
    if binding.block_tables && !binding.block_addressable_state {
        defects.push(CapabilityDefect::DeclaredWithout {
            claim: DeclaredProperty::BlockTables,
            missing: DeclaredProperty::BlockAddressableState,
        });
    }
    if binding.private_generation_append && !binding.block_addressable_state {
        defects.push(CapabilityDefect::DeclaredWithout {
            claim: DeclaredProperty::PrivateGenerationAppend,
            missing: DeclaredProperty::BlockAddressableState,
        });
    }
    if binding.import_export.import && !binding.external_state {
        defects.push(CapabilityDefect::DeclaredWithout {
            claim: DeclaredProperty::StateImport,
            missing: DeclaredProperty::ExternalState,
        });
    }
    // A state every kernel needs materialised contiguously cannot also share its prefix blocks with
    // another state: the two describe incompatible layouts of the same bytes.
    if binding.requires_contiguous_materialization && binding.shared_immutable_prefix_blocks {
        defects.push(CapabilityDefect::ContradictoryDeclaration {
            claim: DeclaredProperty::ContiguousMaterialization,
            contradicts: DeclaredProperty::SharedPrefixBlocks,
        });
    }
    let tiering = &capabilities.state_tiering;
    for (declared, claim) in [
        (tiering.async_prefetch, DeclaredProperty::AsyncPrefetch),
        (tiering.async_writeback, DeclaredProperty::AsyncWriteback),
        (tiering.cross_tier_copy, DeclaredProperty::CrossTierCopy),
    ] {
        if declared && tiering.tiers.len() < 2 {
            defects.push(CapabilityDefect::DeclaredWithout {
                claim,
                missing: DeclaredProperty::TwoStateTiers,
            });
        }
    }
    let encoding = &capabilities.state_encoding;
    if !encoding.component_selectors.is_empty() && encoding.supported_schemas.is_empty() {
        defects.push(CapabilityDefect::DeclaredWithout {
            claim: DeclaredProperty::ComponentSelectors,
            missing: DeclaredProperty::StateEncodingSchemas,
        });
    }
    if encoding.online_calibration.online && encoding.supported_profiles.is_empty() {
        defects.push(CapabilityDefect::DeclaredWithout {
            claim: DeclaredProperty::OnlineCalibration,
            missing: DeclaredProperty::StateEncodingProfiles,
        });
    }
    if encoding.online_calibration.derivable && !encoding.online_calibration.online {
        defects.push(CapabilityDefect::DeclaredWithout {
            claim: DeclaredProperty::DerivableCalibration,
            missing: DeclaredProperty::OnlineCalibration,
        });
    }
    let shapes = &capabilities.shape_support;
    if shapes.ragged_sequences && !shapes.dynamic_shapes {
        defects.push(CapabilityDefect::DeclaredWithout {
            claim: DeclaredProperty::RaggedSequences,
            missing: DeclaredProperty::DynamicShapes,
        });
    }
    if shapes.dynamic_shapes && shapes.max_rank == 0 {
        defects.push(CapabilityDefect::DeclaredWithout {
            claim: DeclaredProperty::DynamicShapes,
            missing: DeclaredProperty::NonZeroMaxRank,
        });
    }

    // Rule: a confirmed scope needs the capability its own definition names. `DynamicShapes` is
    // "shape classes executed without compiling every case" and `Distributed` is "peer-to-peer,
    // memory registration and the required collectives"; both were confirmable against a
    // declaration that said no to exactly those fields.
    if declaration.scopes.confirms(&ComplianceScope::DynamicShapes) && !shapes.dynamic_shapes {
        defects.push(CapabilityDefect::ConfirmedScopeWithoutCapability {
            scope: ComplianceScope::DynamicShapes,
            missing: DeclaredProperty::DynamicShapes,
        });
    }
    if declaration.scopes.confirms(&ComplianceScope::Distributed) {
        if !peer.peer_access {
            defects.push(CapabilityDefect::ConfirmedScopeWithoutCapability {
                scope: ComplianceScope::Distributed,
                missing: DeclaredProperty::PeerAccess,
            });
        }
        if !rdma.memory_registration {
            defects.push(CapabilityDefect::ConfirmedScopeWithoutCapability {
                scope: ComplianceScope::Distributed,
                missing: DeclaredProperty::RdmaMemoryRegistration,
            });
        }
    }

    // Rule: a managed-graph invocation is one request, one admission, one security context.
    if let AdapterClass::ManagedGraph(contract) = &declaration.adapter_class {
        if *capabilities.execution_concurrency.request_slots.end() > 1 {
            defects.push(CapabilityDefect::ManagedGraphBeyondSingleInvocation {
                detail: ManagedGraphDefect::MultipleRequestSlots,
            });
        }
        if isolation.cross_tenant_batching {
            defects.push(CapabilityDefect::ManagedGraphBeyondSingleInvocation {
                detail: ManagedGraphDefect::CrossTenantBatching,
            });
        }
        if !contract.host_observable_completion {
            defects.push(CapabilityDefect::ManagedGraphBeyondSingleInvocation {
                detail: ManagedGraphDefect::NoHostObservableCompletion,
            });
        }
    }

    // Rule: a confirmed scope's declared dependencies are confirmed too.
    for (scope, dependency) in declaration.scopes.missing_dependencies() {
        defects.push(CapabilityDefect::ComplianceDependencyMissing { scope, dependency });
    }

    if defects.is_empty() {
        Ok(VerifiedCapabilities { declaration })
    } else {
        Err(CapabilityDefects(defects))
    }
}

/// The typed value of a property a profile fact may also name, when this crate types it.
///
/// A small, explicit table rather than a derive: every entry is a property two places can state,
/// and each one had to be written down before it could be checked. A capability outside the table
/// is not compared, and that is visible here rather than implied.
fn typed_value(capabilities: &DeviceCapabilities, fact: &CapabilityId) -> Option<FactValue> {
    let memory = &capabilities.shared_memory;
    let binding = &capabilities.state_binding;
    match (fact.namespace(), fact.name(), fact.version()) {
        ("execution", "async-copy", 1) => Some(FactValue::Boolean(capabilities.async_copy)),
        ("execution", "graph-execution", 1) => {
            Some(FactValue::Boolean(capabilities.graph_execution))
        }
        ("memory", "peer-access", 1) => {
            Some(FactValue::Boolean(capabilities.peer_access.peer_access))
        }
        ("memory", "shared-physical-dram", 1) => {
            Some(FactValue::Boolean(memory.shared_physical_dram))
        }
        ("memory", "shared-virtual-address-space", 1) => {
            Some(FactValue::Boolean(memory.shared_virtual_address_space))
        }
        ("memory", "zero-copy", 1) => Some(FactValue::Boolean(memory.zero_copy)),
        ("memory", "coherence", 1) => Some(FactValue::Text(memory.coherence.as_str().to_owned())),
        ("state", "block-addressable", 1) => {
            Some(FactValue::Boolean(binding.block_addressable_state))
        }
        ("state", "logical-indirection", 1) => {
            Some(FactValue::Boolean(binding.logical_state_indirection))
        }
        ("limits", "total-memory-bytes", 1) => {
            Some(FactValue::Integer(capabilities.limits.total_memory_bytes))
        }
        ("limits", "max-allocation-bytes", 1) => {
            Some(FactValue::Integer(capabilities.limits.max_allocation_bytes))
        }
        ("limits", "max-queue-depth", 1) => Some(FactValue::Integer(u64::from(
            capabilities.limits.max_queue_depth,
        ))),
        ("limits", "max-workgroup-size", 1) => Some(FactValue::Integer(u64::from(
            capabilities.limits.max_workgroup_size,
        ))),
        _ => None,
    }
}

fn full_graph_serving_gaps(capabilities: &DeviceCapabilities) -> Vec<FullGraphServingRequirement> {
    let binding = &capabilities.state_binding;
    let mut missing = Vec::new();
    if !binding.block_addressable_state {
        missing.push(FullGraphServingRequirement::BlockAddressableState);
    }
    if *capabilities.execution_concurrency.request_slots.end() <= 1 {
        missing.push(FullGraphServingRequirement::RequestSlots);
    }
    if capabilities.execution_isolation.mode != ExecutionIsolationMode::PerSlot
        || !capabilities
            .execution_isolation
            .missing_guarantees()
            .is_empty()
    {
        missing.push(FullGraphServingRequirement::PerSlotIsolation);
    }
    if !binding.logical_state_indirection {
        missing.push(FullGraphServingRequirement::LogicalStateIndirection);
    }
    if !binding.submit_version_preconditions {
        missing.push(FullGraphServingRequirement::SubmitVersionPreconditions);
    }
    if !binding.atomic_compare_and_resolve {
        missing.push(FullGraphServingRequirement::AtomicCompareAndResolve);
    }
    if binding.representation_update_protocol
        != crate::state::RepresentationUpdateProtocol::AtomicVersionPublication
    {
        missing.push(FullGraphServingRequirement::AtomicVersionPublication);
    }
    if !binding.copy_on_write_tail {
        missing.push(FullGraphServingRequirement::CopyOnWriteTail);
    }
    if !binding.shared_immutable_prefix_blocks {
        missing.push(FullGraphServingRequirement::SharedPrefixBlocks);
    }
    if !(binding.import_export.import && binding.import_export.export) {
        missing.push(FullGraphServingRequirement::ImportExport);
    }
    if binding.checkpoint_granularity == crate::state::CheckpointGranularity::None {
        missing.push(FullGraphServingRequirement::CheckpointSafePoints);
    }
    if !capabilities
        .batch_mutation
        .missing_for_continuous_batching()
        .is_empty()
    {
        missing.push(FullGraphServingRequirement::BatchMutationProtocol);
    }
    if binding.binding_schema.is_none() {
        missing.push(FullGraphServingRequirement::VersionedBindingSchema);
    }
    missing
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capabilities::DeviceLimits;
    use crate::concurrency::{
        BatchMutationCapabilities, BatchMutationSafePoint, CompactionMode,
        ExecutionConcurrencyCapabilities, PreemptionCapabilities, PreemptionGranularity,
        PreemptionMechanism, StateMoveSemantics,
    };
    use crate::descriptor::ManagedGraphContract;
    use crate::isolation::{ExecutionIsolationCapabilities, ZeroizationCapabilities};
    use crate::profile::{CapabilitySource, ProfileLayer, ProfileLayerKind, ProfileStack};
    use crate::state::{
        AbiRef, AlignmentRequirement, AttemptRecoveryAssurance, AttemptRecoveryCapabilities,
        CheckpointGranularity, ErrorPropagationRuleId, KernelCapabilityId,
        PersistentIntegrityCapabilities, QualityConformanceProfileId, RecoveryDomainId,
        RepresentationUpdateProtocol, StateAccessOperation, StateBindingCapabilities,
        StateEncodingCapabilities, StateEncodingPhase, StateImportExportCapabilities,
        StateKernelAccessProfile, StateLayoutClass, StateTierCapabilities,
        StateTranscodeEdgeCapability,
    };
    use crate::topology::ResourceFootprintEnvelope;

    fn declaration(capabilities: DeviceCapabilities) -> CapabilityDeclaration {
        CapabilityDeclaration {
            capabilities,
            scopes: ConfirmedScopes::new(),
            profile: ResolvedProfile::empty(),
            adapter_class: AdapterClass::Programmable,
        }
    }

    fn defects(declaration: CapabilityDeclaration) -> CapabilityDefects {
        verify(declaration).expect_err("this declaration contradicts itself")
    }

    fn profile(name: &str) -> StateEncodingProfilePattern {
        StateEncodingProfilePattern::new(name, 1).expect("canonical")
    }

    /// A declaration that confirms full graph serving and actually has what that takes. Every
    /// refusal test below starts from this and removes exactly one thing.
    fn serving_capabilities() -> DeviceCapabilities {
        DeviceCapabilities {
            model_artifact_load: false,
            opened_device_identity: false,
            execution_isolation: ExecutionIsolationCapabilities::per_slot(),
            execution_concurrency: ExecutionConcurrencyCapabilities {
                request_slots: 1..=64,
                ragged_batching: true,
                dynamic_batching: true,
                max_contexts: 8,
                max_queues: 4,
                max_in_flight: 8,
                concurrent_graphs: true,
                preemption: PreemptionCapabilities {
                    mechanism: PreemptionMechanism::DispatchBoundary,
                    granularity: PreemptionGranularity::Dispatch,
                    checkpoint_cost_micros: Some(120),
                    resume_cost_micros: Some(90),
                    max_time_to_safe_point_micros: Some(2_000),
                    committed_safe_point: true,
                },
            },
            batch_mutation: BatchMutationCapabilities {
                safe_points: vec![BatchMutationSafePoint::CommittedSafePoint],
                active_mask: true,
                slot_remap: true,
                slot_permutation: true,
                compaction: CompactionMode::Deterministic,
                max_changes_per_step: 8,
                state_move: StateMoveSemantics::RemapOnly,
                deterministic_mutation: true,
            },
            state_binding: StateBindingCapabilities {
                external_state: true,
                block_addressable_state: true,
                block_tables: true,
                shared_immutable_prefix_blocks: true,
                copy_on_write_tail: true,
                import_export: StateImportExportCapabilities {
                    import: true,
                    export: true,
                    memory_abi: Some(AbiRef::new("memory-abi", 1).expect("canonical")),
                    state_abi: Some(AbiRef::new("state-abi", 1).expect("canonical")),
                },
                checkpoint_granularity: CheckpointGranularity::Block,
                private_generation_append: true,
                requires_contiguous_materialization: false,
                representation_update_protocol:
                    RepresentationUpdateProtocol::AtomicVersionPublication,
                logical_state_indirection: true,
                submit_version_preconditions: true,
                atomic_compare_and_resolve: true,
                binding_schema: Some(
                    crate::state::BindingSchemaRef::new("decode-batch", 3).expect("canonical"),
                ),
            },
            ..DeviceCapabilities::minimal()
        }
    }

    fn serving_declaration() -> CapabilityDeclaration {
        CapabilityDeclaration {
            capabilities: serving_capabilities(),
            scopes: ConfirmedScopes::from_iter([
                ComplianceScope::Discovery,
                ComplianceScope::MemoryAndCopy,
                ComplianceScope::ReferenceOps,
                ComplianceScope::CoreInference(
                    crate::compliance::OperatorProfileRef::new("llm-decoder", 1)
                        .expect("canonical"),
                ),
                ComplianceScope::FullGraphServing,
            ]),
            profile: ResolvedProfile::empty(),
            adapter_class: AdapterClass::Programmable,
        }
    }

    #[test]
    fn a_consistent_declaration_verifies_and_is_the_only_way_to_get_verified_capabilities() {
        let verified = verify(serving_declaration()).expect("this declaration is consistent");
        assert!(verified.confirms(&ComplianceScope::FullGraphServing));
        assert!(!verified.confirms(&ComplianceScope::Distributed));
        assert!(verified.profile().is_empty());
        assert!(!verified.adapter_class().is_managed_graph());

        // And the minimal declaration — everything refused — is consistent too, which is what makes
        // "declared nothing" a legal state rather than an error.
        assert!(verify(declaration(DeviceCapabilities::minimal())).is_ok());
    }

    #[test]
    fn shared_prefix_requires_block_addressable_state() {
        let capabilities = DeviceCapabilities {
            state_binding: StateBindingCapabilities {
                shared_immutable_prefix_blocks: true,
                block_addressable_state: false,
                ..StateBindingCapabilities::none()
            },
            ..DeviceCapabilities::minimal()
        };
        assert!(
            defects(declaration(capabilities))
                .contains(&CapabilityDefect::SharedPrefixWithoutBlockAddressableState)
        );
    }

    #[test]
    fn copy_on_write_requires_atomic_version_publication() {
        let capabilities = DeviceCapabilities {
            state_binding: StateBindingCapabilities {
                copy_on_write_tail: true,
                representation_update_protocol: RepresentationUpdateProtocol::InPlaceMutation,
                ..StateBindingCapabilities::none()
            },
            ..DeviceCapabilities::minimal()
        };
        assert!(
            defects(declaration(capabilities))
                .contains(&CapabilityDefect::CopyOnWriteWithoutAtomicVersionPublication)
        );
    }

    #[test]
    fn import_requires_compatible_abi() {
        let capabilities = DeviceCapabilities {
            state_binding: StateBindingCapabilities {
                import_export: StateImportExportCapabilities {
                    import: true,
                    export: false,
                    memory_abi: None,
                    state_abi: None,
                },
                ..StateBindingCapabilities::none()
            },
            ..DeviceCapabilities::minimal()
        };
        let found = defects(declaration(capabilities));
        assert!(found.contains(&CapabilityDefect::ImportExportWithoutAbi {
            missing: AbiSurface::Memory
        }));
        assert!(found.contains(&CapabilityDefect::ImportExportWithoutAbi {
            missing: AbiSurface::State
        }));
    }

    #[test]
    fn preemption_requires_committed_safe_point() {
        let capabilities = DeviceCapabilities {
            execution_concurrency: ExecutionConcurrencyCapabilities {
                preemption: PreemptionCapabilities {
                    mechanism: PreemptionMechanism::Hardware,
                    granularity: PreemptionGranularity::Workgroup,
                    checkpoint_cost_micros: Some(10),
                    resume_cost_micros: Some(10),
                    max_time_to_safe_point_micros: Some(10),
                    committed_safe_point: false,
                },
                ..ExecutionConcurrencyCapabilities::serial()
            },
            ..DeviceCapabilities::minimal()
        };
        assert!(defects(declaration(capabilities)).contains(
            &CapabilityDefect::PreemptionWithout {
                missing: PreemptionRequirement::CommittedSafePoint
            }
        ));
    }

    #[test]
    fn continuous_batching_requires_batch_mutation_protocol() {
        // Continuous batching is claimed by declaring dynamic batching over more than one slot;
        // there is no flag to set, which is why this declaration cannot dodge the rule.
        let capabilities = DeviceCapabilities {
            batch_mutation: BatchMutationCapabilities::none(),
            ..serving_capabilities()
        };
        assert!(capabilities.claims_continuous_batching());
        let found = defects(declaration(capabilities));
        assert!(
            found.contains(&CapabilityDefect::ContinuousBatchingWithout {
                missing: BatchMutationRequirement::SafePoint
            })
        );
        assert!(
            found.contains(&CapabilityDefect::ContinuousBatchingWithout {
                missing: BatchMutationRequirement::ActiveMask
            })
        );
        assert!(
            found.contains(&CapabilityDefect::ContinuousBatchingWithout {
                missing: BatchMutationRequirement::ChangeBudget
            })
        );
        assert!(
            found.contains(&CapabilityDefect::ContinuousBatchingWithout {
                missing: BatchMutationRequirement::StateMove
            })
        );
    }

    #[test]
    fn per_slot_requires_every_isolation_guarantee() {
        let capabilities = DeviceCapabilities {
            execution_isolation: ExecutionIsolationCapabilities {
                zeroization: ZeroizationCapabilities {
                    on_release: true,
                    proof_on_reuse: false,
                },
                ..ExecutionIsolationCapabilities::per_slot()
            },
            ..DeviceCapabilities::minimal()
        };
        assert!(
            defects(declaration(capabilities)).contains(&CapabilityDefect::PerSlotWithout {
                missing: IsolationGuarantee::ProvenZeroization
            })
        );
    }

    #[test]
    fn cross_tenant_batching_requires_per_slot() {
        // A device that batches one context at a time cannot batch two tenants, whatever it says.
        let single = DeviceCapabilities {
            execution_isolation: ExecutionIsolationCapabilities {
                cross_tenant_batching: true,
                ..ExecutionIsolationCapabilities::single_context()
            },
            ..DeviceCapabilities::minimal()
        };
        assert!(
            defects(declaration(single))
                .contains(&CapabilityDefect::CrossTenantBatchingWithoutPerSlot)
        );

        // Per-slot without proven zeroization does not earn it either: the next tenant would read
        // the previous one's bytes.
        let unproven = DeviceCapabilities {
            execution_isolation: ExecutionIsolationCapabilities {
                cross_tenant_batching: true,
                zeroization: ZeroizationCapabilities::none(),
                ..ExecutionIsolationCapabilities::per_slot()
            },
            ..DeviceCapabilities::minimal()
        };
        assert!(
            defects(declaration(unproven)).contains(&CapabilityDefect::PerSlotWithout {
                missing: IsolationGuarantee::ProvenZeroization
            })
        );

        // And with the full set of guarantees it is legal, which is what makes the refusal a rule
        // rather than a prohibition.
        let legal = DeviceCapabilities {
            execution_isolation: ExecutionIsolationCapabilities {
                cross_tenant_batching: true,
                ..ExecutionIsolationCapabilities::per_slot()
            },
            ..DeviceCapabilities::minimal()
        };
        assert!(verify(declaration(legal)).is_ok());
    }

    #[test]
    fn state_encoding_requires_access_profile_or_transcode_path() {
        let capabilities = DeviceCapabilities {
            state_encoding: StateEncodingCapabilities {
                supported_profiles: vec![profile("kv-int4")],
                direct_access: vec![StateKernelAccessProfile {
                    operation: StateAccessOperation::Read,
                    encoding: profile("kv-fp16"),
                    phase: StateEncodingPhase::InUse,
                    layout: StateLayoutClass::Blocked,
                    alignment: AlignmentRequirement(256),
                    mutable_access: false,
                }],
                ..StateEncodingCapabilities::none()
            },
            ..DeviceCapabilities::minimal()
        };
        assert!(defects(declaration(capabilities)).contains(
            &CapabilityDefect::StateEncodingUnreachable {
                profile: profile("kv-int4")
            }
        ));
    }

    #[test]
    fn lossy_transcode_requires_quality_profile() {
        let quality = QualityConformanceProfileId::new("kv-quality", 1).expect("canonical");
        let lossy = |quality_profile: Option<QualityConformanceProfileId>,
                     propagation: Option<ErrorPropagationRuleId>| {
            StateEncodingCapabilities {
                supported_profiles: vec![profile("kv-fp16")],
                direct_access: vec![StateKernelAccessProfile {
                    operation: StateAccessOperation::Read,
                    encoding: profile("kv-fp16"),
                    phase: StateEncodingPhase::InUse,
                    layout: StateLayoutClass::Blocked,
                    alignment: AlignmentRequirement(256),
                    mutable_access: false,
                }],
                transcode_edges: vec![StateTranscodeEdgeCapability {
                    source: profile("kv-fp16"),
                    target: profile("kv-int4"),
                    exactness: TranscodeCapabilityExactness::Lossy {
                        error_contract: crate::state::StateErrorContractTemplateId::new(
                            "kv-error", 1,
                        )
                        .expect("canonical"),
                        quality_profile,
                    },
                    supported_phases: vec![StateEncodingPhase::AtRest],
                    error_propagation: propagation,
                    kernel: KernelCapabilityId::new("kv-transcode", 1).expect("canonical"),
                }],
                numerical_profiles: vec![quality.clone()],
                ..StateEncodingCapabilities::none()
            }
        };

        // No quality profile at all.
        let without_quality = DeviceCapabilities {
            state_encoding: lossy(
                None,
                Some(ErrorPropagationRuleId::new("additive", 1).expect("canonical")),
            ),
            ..DeviceCapabilities::minimal()
        };
        assert!(defects(declaration(without_quality)).contains(
            &CapabilityDefect::LossyTranscodeWithoutQualityProfile {
                source: profile("kv-fp16"),
                target: profile("kv-int4"),
            }
        ));

        // A quality profile the adapter never declared conformance to is not a quality profile.
        let undeclared = DeviceCapabilities {
            state_encoding: StateEncodingCapabilities {
                numerical_profiles: Vec::new(),
                ..lossy(
                    Some(quality.clone()),
                    Some(ErrorPropagationRuleId::new("additive", 1).expect("canonical")),
                )
            },
            ..DeviceCapabilities::minimal()
        };
        assert!(defects(declaration(undeclared)).contains(
            &CapabilityDefect::LossyTranscodeQualityProfileUndeclared {
                source: profile("kv-fp16"),
                target: profile("kv-int4"),
            }
        ));

        // And an error that composes by no stated rule cannot be bounded downstream.
        let without_propagation = DeviceCapabilities {
            state_encoding: lossy(Some(quality.clone()), None),
            ..DeviceCapabilities::minimal()
        };
        assert!(defects(declaration(without_propagation)).contains(
            &CapabilityDefect::LossyTranscodeWithoutErrorPropagation {
                source: profile("kv-fp16"),
                target: profile("kv-int4"),
            }
        ));

        // With both, the edge is legal.
        let complete = DeviceCapabilities {
            state_encoding: lossy(
                Some(quality.clone()),
                Some(ErrorPropagationRuleId::new("additive", 1).expect("canonical")),
            ),
            ..DeviceCapabilities::minimal()
        };
        assert!(verify(declaration(complete)).is_ok());
    }

    #[test]
    fn persistent_tier_requires_integrity_and_atomic_manifest() {
        let capabilities = DeviceCapabilities {
            state_tiering: StateTierCapabilities {
                tiers: vec![StateTierKind::DeviceLocal, StateTierKind::LocalPersistent],
                persistent_integrity: PersistentIntegrityCapabilities {
                    checksum: true,
                    write_ahead_log: true,
                    atomic_manifest_publication: false,
                    crypto_erase: true,
                },
                ..StateTierCapabilities::none()
            },
            ..DeviceCapabilities::minimal()
        };
        assert!(defects(declaration(capabilities)).contains(
            &CapabilityDefect::PersistentTierWithout {
                tier: StateTierKind::LocalPersistent,
                missing: PersistenceGuarantee::AtomicManifestPublication
            }
        ));
    }

    #[test]
    fn full_graph_serving_requires_per_slot_isolation() {
        let mut declaration = serving_declaration();
        declaration.capabilities.execution_isolation =
            ExecutionIsolationCapabilities::single_context();
        assert!(
            defects(declaration).contains(&CapabilityDefect::FullGraphServingWithout {
                missing: FullGraphServingRequirement::PerSlotIsolation
            })
        );

        // Per-slot with a guarantee missing is not per-slot for this purpose either.
        let mut half = serving_declaration();
        half.capabilities.execution_isolation = ExecutionIsolationCapabilities {
            slot_fault_containment: false,
            ..ExecutionIsolationCapabilities::per_slot()
        };
        let found = defects(half);
        assert!(found.contains(&CapabilityDefect::FullGraphServingWithout {
            missing: FullGraphServingRequirement::PerSlotIsolation
        }));
        assert!(found.contains(&CapabilityDefect::PerSlotWithout {
            missing: IsolationGuarantee::SlotFaultContainment
        }));
    }

    #[test]
    fn full_graph_serving_requires_state_indirection_and_preconditions() {
        // Every requirement chapter 11.4 lists, removed one at a time. The earlier version of this
        // test walked five of the twelve, so six branches of the crate's largest rule had no
        // refusal test at all and a regression that stopped pushing any of them would have passed.
        type Removal = (&'static str, fn(&mut CapabilityDeclaration));
        let removals: [(Removal, FullGraphServingRequirement); 13] = [
            (
                ("indirection", |declaration| {
                    declaration
                        .capabilities
                        .state_binding
                        .logical_state_indirection = false;
                }),
                FullGraphServingRequirement::LogicalStateIndirection,
            ),
            (
                ("preconditions", |declaration| {
                    declaration
                        .capabilities
                        .state_binding
                        .submit_version_preconditions = false;
                }),
                FullGraphServingRequirement::SubmitVersionPreconditions,
            ),
            (
                ("compare-and-resolve", |declaration| {
                    declaration
                        .capabilities
                        .state_binding
                        .atomic_compare_and_resolve = false;
                }),
                FullGraphServingRequirement::AtomicCompareAndResolve,
            ),
            (
                ("block-state", |declaration| {
                    declaration
                        .capabilities
                        .state_binding
                        .block_addressable_state = false;
                }),
                FullGraphServingRequirement::BlockAddressableState,
            ),
            (
                ("slots", |declaration| {
                    declaration.capabilities.execution_concurrency.request_slots = 1..=1;
                }),
                FullGraphServingRequirement::RequestSlots,
            ),
            (
                ("per-slot isolation", |declaration| {
                    declaration.capabilities.execution_isolation =
                        ExecutionIsolationCapabilities::single_context();
                }),
                FullGraphServingRequirement::PerSlotIsolation,
            ),
            (
                ("atomic version publication", |declaration| {
                    declaration
                        .capabilities
                        .state_binding
                        .representation_update_protocol =
                        RepresentationUpdateProtocol::InPlaceMutation;
                }),
                FullGraphServingRequirement::AtomicVersionPublication,
            ),
            (
                ("copy-on-write tail", |declaration| {
                    declaration.capabilities.state_binding.copy_on_write_tail = false;
                }),
                FullGraphServingRequirement::CopyOnWriteTail,
            ),
            (
                ("shared prefix blocks", |declaration| {
                    declaration
                        .capabilities
                        .state_binding
                        .shared_immutable_prefix_blocks = false;
                }),
                FullGraphServingRequirement::SharedPrefixBlocks,
            ),
            (
                ("export", |declaration| {
                    declaration.capabilities.state_binding.import_export.export = false;
                }),
                FullGraphServingRequirement::ImportExport,
            ),
            (
                ("checkpoint safe points", |declaration| {
                    declaration
                        .capabilities
                        .state_binding
                        .checkpoint_granularity = CheckpointGranularity::None;
                }),
                FullGraphServingRequirement::CheckpointSafePoints,
            ),
            (
                ("the batch mutation protocol", |declaration| {
                    declaration.capabilities.batch_mutation = BatchMutationCapabilities::none();
                }),
                FullGraphServingRequirement::BatchMutationProtocol,
            ),
            (
                ("the binding schema", |declaration| {
                    declaration.capabilities.state_binding.binding_schema = None;
                }),
                FullGraphServingRequirement::VersionedBindingSchema,
            ),
        ];

        // The table has to cover the whole requirement list: a thirteenth requirement added to
        // `full_graph_serving_gaps` without a row here would otherwise ship untested.
        let mut stripped = serving_declaration();
        stripped.capabilities = DeviceCapabilities::minimal();
        let every_requirement = full_graph_serving_gaps(&stripped.capabilities);
        assert_eq!(
            every_requirement.len(),
            removals.len(),
            "every requirement of chapter 11.4 needs its own removal row"
        );

        for ((label, remove), expected) in removals {
            let mut declaration = serving_declaration();
            remove(&mut declaration);
            assert!(
                defects(declaration)
                    .contains(&CapabilityDefect::FullGraphServingWithout { missing: expected }),
                "removing {label} must refuse full graph serving"
            );
        }
    }

    #[test]
    fn every_declared_property_needs_the_property_it_depends_on() {
        // One row per field that used to be written and never read. Each row is a declaration that
        // says yes to one thing and no to the thing that makes it possible, and each has to be
        // refused by name.
        type Break = fn(&mut DeviceCapabilities);
        let rows: [(&str, Break, CapabilityDefect); 12] = [
            (
                "peer atomics without peer access",
                |capabilities| {
                    capabilities.peer_access.peer_atomics = true;
                },
                CapabilityDefect::DeclaredWithout {
                    claim: DeclaredProperty::PeerAtomics,
                    missing: DeclaredProperty::PeerAccess,
                },
            ),
            (
                "device-direct RDMA without registration",
                |capabilities| {
                    capabilities.rdma.device_direct = true;
                },
                CapabilityDefect::DeclaredWithout {
                    claim: DeclaredProperty::RdmaDeviceDirect,
                    missing: DeclaredProperty::RdmaMemoryRegistration,
                },
            ),
            (
                "a registration limit without registration",
                |capabilities| {
                    capabilities.rdma.max_registered_bytes = 1 << 30;
                },
                CapabilityDefect::DeclaredWithout {
                    claim: DeclaredProperty::RdmaRegisteredBytes,
                    missing: DeclaredProperty::RdmaMemoryRegistration,
                },
            ),
            (
                "block tables without blocks",
                |capabilities| {
                    capabilities.state_binding.block_tables = true;
                },
                CapabilityDefect::DeclaredWithout {
                    claim: DeclaredProperty::BlockTables,
                    missing: DeclaredProperty::BlockAddressableState,
                },
            ),
            (
                "private generation append without blocks",
                |capabilities| {
                    capabilities.state_binding.private_generation_append = true;
                },
                CapabilityDefect::DeclaredWithout {
                    claim: DeclaredProperty::PrivateGenerationAppend,
                    missing: DeclaredProperty::BlockAddressableState,
                },
            ),
            (
                "import without externally owned state",
                |capabilities| {
                    capabilities.state_binding.import_export = StateImportExportCapabilities {
                        import: true,
                        export: false,
                        memory_abi: Some(AbiRef::new("memory-abi", 1).expect("canonical")),
                        state_abi: Some(AbiRef::new("state-abi", 1).expect("canonical")),
                    };
                },
                CapabilityDefect::DeclaredWithout {
                    claim: DeclaredProperty::StateImport,
                    missing: DeclaredProperty::ExternalState,
                },
            ),
            (
                "contiguous materialization beside shared prefix blocks",
                |capabilities| {
                    capabilities.state_binding.block_addressable_state = true;
                    capabilities.state_binding.shared_immutable_prefix_blocks = true;
                    capabilities
                        .state_binding
                        .requires_contiguous_materialization = true;
                },
                CapabilityDefect::ContradictoryDeclaration {
                    claim: DeclaredProperty::ContiguousMaterialization,
                    contradicts: DeclaredProperty::SharedPrefixBlocks,
                },
            ),
            (
                "asynchronous prefetch with one tier",
                |capabilities| {
                    capabilities.state_tiering = StateTierCapabilities {
                        tiers: vec![StateTierKind::DeviceLocal],
                        async_prefetch: true,
                        ..StateTierCapabilities::none()
                    };
                },
                CapabilityDefect::DeclaredWithout {
                    claim: DeclaredProperty::AsyncPrefetch,
                    missing: DeclaredProperty::TwoStateTiers,
                },
            ),
            (
                "cross-tier copy with one tier",
                |capabilities| {
                    capabilities.state_tiering = StateTierCapabilities {
                        tiers: vec![StateTierKind::DeviceLocal],
                        cross_tier_copy: true,
                        ..StateTierCapabilities::none()
                    };
                },
                CapabilityDefect::DeclaredWithout {
                    claim: DeclaredProperty::CrossTierCopy,
                    missing: DeclaredProperty::TwoStateTiers,
                },
            ),
            (
                "component selectors over no schema",
                |capabilities| {
                    let mut selectors = tenta_core_types::CapabilitySet::new();
                    selectors.declare(
                        CapabilityId::new("state-component", "key-cache", 1).expect("canonical"),
                    );
                    capabilities.state_encoding.component_selectors = selectors;
                },
                CapabilityDefect::DeclaredWithout {
                    claim: DeclaredProperty::ComponentSelectors,
                    missing: DeclaredProperty::StateEncodingSchemas,
                },
            ),
            (
                "online calibration over no profile",
                |capabilities| {
                    capabilities.state_encoding.online_calibration =
                        crate::state::OnlineCalibrationCapabilities {
                            online: true,
                            derivable: false,
                        };
                },
                CapabilityDefect::DeclaredWithout {
                    claim: DeclaredProperty::OnlineCalibration,
                    missing: DeclaredProperty::StateEncodingProfiles,
                },
            ),
            (
                "ragged sequences without dynamic shapes",
                |capabilities| {
                    capabilities.shape_support = crate::capabilities::ShapeCapabilities {
                        dynamic_shapes: false,
                        ragged_sequences: true,
                        max_rank: 4,
                    };
                },
                CapabilityDefect::DeclaredWithout {
                    claim: DeclaredProperty::RaggedSequences,
                    missing: DeclaredProperty::DynamicShapes,
                },
            ),
        ];

        for (label, break_it, expected) in rows {
            let mut capabilities = DeviceCapabilities::minimal();
            break_it(&mut capabilities);
            assert!(
                defects(declaration(capabilities)).contains(&expected),
                "{label} must be refused"
            );
        }

        // And dynamic shapes with a maximum rank of zero supports nothing, so it is not dynamic
        // shapes.
        let mut hollow = DeviceCapabilities::minimal();
        hollow.shape_support = crate::capabilities::ShapeCapabilities {
            dynamic_shapes: true,
            ragged_sequences: false,
            max_rank: 0,
        };
        assert!(
            defects(declaration(hollow)).contains(&CapabilityDefect::DeclaredWithout {
                claim: DeclaredProperty::DynamicShapes,
                missing: DeclaredProperty::NonZeroMaxRank,
            })
        );
    }

    #[test]
    fn a_confirmed_scope_needs_the_capability_it_is_defined_by() {
        // `DynamicShapes` was confirmable while `shape_support.dynamic_shapes` was false, and
        // nothing objected — the scope and the capability group were two places nobody compared.
        let mut dynamic = declaration(DeviceCapabilities::minimal());
        dynamic.scopes = ConfirmedScopes::from_iter([
            ComplianceScope::Discovery,
            ComplianceScope::MemoryAndCopy,
            ComplianceScope::DynamicShapes,
        ]);
        assert!(
            defects(dynamic).contains(&CapabilityDefect::ConfirmedScopeWithoutCapability {
                scope: ComplianceScope::DynamicShapes,
                missing: DeclaredProperty::DynamicShapes,
            })
        );

        // The same for the scope whose own definition is "peer-to-peer, memory registration and
        // the required collectives".
        let mut distributed = declaration(DeviceCapabilities::minimal());
        distributed.scopes = ConfirmedScopes::from_iter([
            ComplianceScope::Discovery,
            ComplianceScope::MemoryAndCopy,
            ComplianceScope::Distributed,
        ]);
        let found = defects(distributed);
        assert!(
            found.contains(&CapabilityDefect::ConfirmedScopeWithoutCapability {
                scope: ComplianceScope::Distributed,
                missing: DeclaredProperty::PeerAccess,
            })
        );
        assert!(
            found.contains(&CapabilityDefect::ConfirmedScopeWithoutCapability {
                scope: ComplianceScope::Distributed,
                missing: DeclaredProperty::RdmaMemoryRegistration,
            })
        );

        // Declared properly, the same scopes verify.
        let mut honest = declaration(DeviceCapabilities {
            shape_support: crate::capabilities::ShapeCapabilities {
                dynamic_shapes: true,
                ragged_sequences: true,
                max_rank: 4,
            },
            peer_access: crate::capabilities::PeerAccessCapabilities {
                peer_access: true,
                peers: Vec::new(),
                peer_atomics: false,
            },
            rdma: crate::capabilities::RdmaCapabilities {
                memory_registration: true,
                device_direct: false,
                max_registered_bytes: 1 << 30,
            },
            ..DeviceCapabilities::minimal()
        });
        honest.scopes = ConfirmedScopes::from_iter([
            ComplianceScope::Discovery,
            ComplianceScope::MemoryAndCopy,
            ComplianceScope::DynamicShapes,
            ComplianceScope::Distributed,
        ]);
        assert!(verify(honest).is_ok());
    }

    #[test]
    fn recovery_attempt_requires_durable_domain_and_lease() {
        let capabilities = DeviceCapabilities {
            attempt_recovery: AttemptRecoveryCapabilities {
                query: AttemptRecoveryAssurance::Durable,
                dedupe: AttemptRecoveryAssurance::Durable,
                ..AttemptRecoveryCapabilities::none()
            },
            ..DeviceCapabilities::minimal()
        };
        let found = defects(declaration(capabilities));
        for missing in [
            RecoveryRequirement::DurableDomain,
            RecoveryRequirement::Retention,
            RecoveryRequirement::PositiveLease,
            RecoveryRequirement::FiniteMaxResolution,
        ] {
            assert!(found.contains(&CapabilityDefect::RecoveryAttemptWithout { missing }));
        }

        // Complete, and a takeover that cannot carry the position says so.
        let complete = DeviceCapabilities {
            attempt_recovery: AttemptRecoveryCapabilities {
                query: AttemptRecoveryAssurance::Durable,
                dedupe: AttemptRecoveryAssurance::Durable,
                durable_domain: Some(RecoveryDomainId::new("local-wal", 1).expect("canonical")),
                retention_seconds: Some(3_600),
                lease_millis: 5_000,
                max_resolution_millis: Some(30_000),
                takeover_portable_semantics: false,
                ambiguous_on_takeover: true,
            },
            ..DeviceCapabilities::minimal()
        };
        assert!(verify(declaration(complete)).is_ok());

        // A takeover that neither carries the position nor admits ambiguity is refused.
        let silent = DeviceCapabilities {
            attempt_recovery: AttemptRecoveryCapabilities {
                ambiguous_on_takeover: false,
                ..AttemptRecoveryCapabilities::none()
            },
            ..DeviceCapabilities::minimal()
        };
        assert!(
            defects(declaration(silent)).contains(&CapabilityDefect::RecoveryAttemptWithout {
                missing: RecoveryRequirement::AmbiguousOnTakeover
            })
        );
    }

    #[test]
    fn concurrency_has_single_source_of_truth() {
        // No concurrency is stated by the ranges and the limits, and it verifies.
        let serial = DeviceCapabilities::minimal();
        assert!(serial.execution_concurrency.is_serial());
        assert!(verify(declaration(serial)).is_ok());

        // A profile that declares a concurrency flag beside the typed group is refused: two places
        // that have to agree is exactly the arrangement that fails.
        let flag = CapabilityId::new(RESERVED_CONCURRENCY_NAMESPACE, "concurrent-execution", 1)
            .expect("canonical");
        let mut layer = ProfileLayer::new(ProfileLayerKind::Discovery, None);
        layer.declare(flag.clone(), FactValue::Boolean(true));
        let mut stack = ProfileStack::new();
        stack.push(layer);
        let resolved = stack.resolve().expect("one layer cannot conflict");
        assert_eq!(
            resolved.source_of(&flag),
            Some(&CapabilitySource {
                layer: ProfileLayerKind::Discovery,
                selector: None,
                correction: None
            })
        );

        let found = defects(CapabilityDeclaration {
            profile: resolved,
            ..declaration(DeviceCapabilities::minimal())
        });
        assert!(found.contains(&CapabilityDefect::DuplicateConcurrencySource { fact: flag }));

        // And a declaration that contradicts itself inside the one source is refused too.
        let contradictory = DeviceCapabilities {
            execution_concurrency: ExecutionConcurrencyCapabilities {
                dynamic_batching: true,
                ..ExecutionConcurrencyCapabilities::serial()
            },
            ..DeviceCapabilities::minimal()
        };
        assert!(defects(declaration(contradictory)).contains(
            &CapabilityDefect::ConcurrencyInconsistent {
                defect: ConcurrencyDefect::BatchingWithoutSlots
            }
        ));
    }

    #[test]
    fn managed_graph_adapter_serves_one_request() {
        let contract = ManagedGraphContract {
            envelope: ResourceFootprintEnvelope {
                bandwidth_domains: Vec::new(),
                contention_domains: Vec::new(),
                max_memory_bytes: 1 << 30,
                max_concurrent_invocations: 1,
            },
            placement_report: true,
            host_observable_completion: false,
        };
        let managed = CapabilityDeclaration {
            capabilities: DeviceCapabilities {
                execution_concurrency: ExecutionConcurrencyCapabilities {
                    request_slots: 1..=16,
                    ..ExecutionConcurrencyCapabilities::serial()
                },
                ..DeviceCapabilities::minimal()
            },
            adapter_class: AdapterClass::ManagedGraph(contract.clone()),
            ..declaration(DeviceCapabilities::minimal())
        };
        let found = defects(managed);
        assert!(
            found.contains(&CapabilityDefect::ManagedGraphBeyondSingleInvocation {
                detail: ManagedGraphDefect::MultipleRequestSlots
            })
        );
        assert!(
            found.contains(&CapabilityDefect::ManagedGraphBeyondSingleInvocation {
                detail: ManagedGraphDefect::NoHostObservableCompletion
            })
        );

        // With one request per invocation and an observable completion it verifies, and the
        // envelope it had to carry is still there.
        let honest = CapabilityDeclaration {
            adapter_class: AdapterClass::ManagedGraph(ManagedGraphContract {
                host_observable_completion: true,
                ..contract
            }),
            ..declaration(DeviceCapabilities::minimal())
        };
        let verified = verify(honest).expect("one request, one completion");
        match verified.adapter_class() {
            AdapterClass::ManagedGraph(contract) => {
                assert_eq!(contract.envelope.max_memory_bytes, 1 << 30);
            }
            other => panic!("expected a managed graph adapter, got {other:?}"),
        }
    }

    #[test]
    fn every_defect_of_one_declaration_is_reported_together() {
        let capabilities = DeviceCapabilities {
            state_binding: StateBindingCapabilities {
                shared_immutable_prefix_blocks: true,
                copy_on_write_tail: true,
                ..StateBindingCapabilities::none()
            },
            execution_isolation: ExecutionIsolationCapabilities {
                cross_tenant_batching: true,
                ..ExecutionIsolationCapabilities::single_context()
            },
            ..DeviceCapabilities::minimal()
        };
        let found = defects(declaration(capabilities));
        assert_eq!(found.len(), 3, "{found}");
        assert!(found.to_string().contains("shared prefix blocks"));
    }

    #[test]
    fn per_slot_defects_are_reported_once_even_with_cross_tenant_batching() {
        // The case the count above avoided: cross-tenant batching *and* per-slot isolation with a
        // guarantee missing. Each missing guarantee is one defect, not two.
        let capabilities = DeviceCapabilities {
            execution_isolation: ExecutionIsolationCapabilities {
                cross_tenant_batching: true,
                slot_fault_containment: false,
                zeroization: ZeroizationCapabilities::none(),
                ..ExecutionIsolationCapabilities::per_slot()
            },
            ..DeviceCapabilities::minimal()
        };
        let found = defects(declaration(capabilities));
        assert_eq!(
            found
                .iter()
                .filter(|defect| matches!(
                    defect,
                    CapabilityDefect::PerSlotWithout {
                        missing: IsolationGuarantee::SlotFaultContainment
                    }
                ))
                .count(),
            1,
            "{found}"
        );
        assert_eq!(found.len(), 2, "{found}");
    }

    #[test]
    fn a_profile_contradicting_the_declaration_is_refused() {
        // The other half of `static_profile_cannot_contradict_discovery`: the profile layer agrees
        // with itself and disagrees with the typed declaration the adapter handed over.
        let async_copy = CapabilityId::new("execution", "async-copy", 1).expect("canonical");
        let queue_depth = CapabilityId::new("limits", "max-queue-depth", 1).expect("canonical");
        let unknown = CapabilityId::new("vendor", "wave-size", 1).expect("canonical");
        let mut layer = ProfileLayer::new(ProfileLayerKind::Discovery, None);
        layer.declare(async_copy.clone(), FactValue::Boolean(true));
        layer.declare(queue_depth.clone(), FactValue::Integer(64));
        layer.declare(unknown, FactValue::Integer(32));
        let mut stack = ProfileStack::new();
        stack.push(layer);
        let resolved = stack.resolve().expect("one layer cannot conflict");

        let capabilities = DeviceCapabilities {
            async_copy: false,
            limits: DeviceLimits {
                max_queue_depth: 64,
                ..DeviceLimits::zero()
            },
            ..DeviceCapabilities::minimal()
        };
        let found = defects(CapabilityDeclaration {
            profile: resolved,
            ..declaration(capabilities)
        });
        assert!(
            found.contains(&CapabilityDefect::ProfileContradictsCapabilities {
                fact: async_copy,
                declared: FactValue::Boolean(true),
                capability: FactValue::Boolean(false),
            })
        );
        // The agreeing fact and the fact this crate does not type are both left alone.
        assert_eq!(found.len(), 1, "{found}");
    }

    #[test]
    fn a_declared_correction_of_the_adapter_is_not_a_contradiction() {
        // The verifier has to be able to tell "the profile corrects a known driver defect" from
        // "the profile contradicts the device". The correction names the value it replaces, so the
        // difference is in the data rather than in a reviewer's head.
        let async_copy = CapabilityId::new("execution", "async-copy", 1).expect("canonical");
        let mut discovery = ProfileLayer::new(ProfileLayerKind::Discovery, None);
        discovery.declare(async_copy.clone(), FactValue::Boolean(true));
        let mut vendor = ProfileLayer::new(ProfileLayerKind::Vendor, Some("amd".to_owned()));
        vendor
            .correct(
                async_copy.clone(),
                FactValue::Boolean(true),
                FactValue::Boolean(false),
                "vendor defect 4711",
            )
            .expect("a static layer may correct");
        let mut stack = ProfileStack::new();
        stack.push(discovery);
        stack.push(vendor);
        let resolved = stack.resolve().expect("the correction applies");

        // The adapter's typed declaration still says what the driver reported.
        let capabilities = DeviceCapabilities {
            async_copy: true,
            ..DeviceCapabilities::minimal()
        };
        assert!(
            verify(CapabilityDeclaration {
                profile: resolved,
                ..declaration(capabilities.clone())
            })
            .is_ok(),
            "a correction naming exactly the reported value is not a contradiction"
        );

        // A correction whose replaced value is not what the adapter declared is still a
        // contradiction: the profile is correcting a driver that is not this one.
        let queue_depth = CapabilityId::new("limits", "max-queue-depth", 1).expect("canonical");
        let mut other_discovery = ProfileLayer::new(ProfileLayerKind::Discovery, None);
        other_discovery.declare(queue_depth.clone(), FactValue::Integer(64));
        let mut confused = ProfileLayer::new(ProfileLayerKind::Vendor, Some("amd".to_owned()));
        confused
            .correct(
                queue_depth.clone(),
                FactValue::Integer(64),
                FactValue::Integer(32),
                "vendor defect 4711",
            )
            .expect("a static layer may correct");
        let mut divergent = ProfileStack::new();
        divergent.push(other_discovery);
        divergent.push(confused);
        let resolved = divergent.resolve().expect("the correction applies");
        let found = defects(CapabilityDeclaration {
            profile: resolved,
            ..declaration(DeviceCapabilities {
                limits: DeviceLimits {
                    max_queue_depth: 128,
                    ..DeviceLimits::zero()
                },
                ..DeviceCapabilities::minimal()
            })
        });
        assert!(
            found.contains(&CapabilityDefect::ProfileContradictsCapabilities {
                fact: queue_depth,
                declared: FactValue::Integer(32),
                capability: FactValue::Integer(128),
            }),
            "a correction of a value the adapter does not report is still refused: {found}"
        );
    }
}
