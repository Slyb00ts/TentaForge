// =============================================================================
// File: api.rs
// Description: The function tables themselves. One macro writes the struct, the size check and the
//              presence lookup together, so a table cannot disagree with the group table.
// Example: table.core.present(GroupFunction::Submit)
// =============================================================================

use crate::plugin::error::{PluginRefusal, PluginResult};
use crate::plugin::groups::{FunctionGroup, GroupFunction};
use crate::plugin::repr::DiskDirectoryRepr;
use crate::plugin::repr::GreedyPickRepr;
use crate::plugin::repr::LentRegionRepr;
use crate::plugin::repr::PrefillChunkRepr;
use crate::plugin::repr::StepSideRowsRepr;
use crate::plugin::repr::{
    ArtifactRepr, AttemptRecoveryOperationCapabilityRepr, BackendAttemptStatusRepr, BackendHandle,
    BackendSubmitIdentity, BatchedStepRepr, ContentHashRepr, DeviceHandle, DurabilityProofRepr,
    EventHandle, ExecutableHandle, ExecutionBufferRepr, KvBlockBytesRepr,
    ModelArtifactLoadCapabilityRepr, ModelHandle, ModelLoadContextRepr, ModelLoadHandle,
    ModelLoadWorkspacePairRepr, ModelShapeRepr, ModelSnapshotRepr, MutSliceRepr,
    OperationAttemptKeyRepr, PlacementCapabilitiesRepr, PlacementLedgerRepr, PlacementReportRepr,
    PrefixContextRepr, ProfileRefRepr, QueueHandle, RecoveryDomainPositionRepr, SeatCapacityRepr,
    SeatContextRepr, SeatReservationRepr, SecurityEnvelope, SliceRepr, StateHandle,
    StateRepresentationRequirementRepr, StoreHandle, StreamingWindowRepr, WeightTiersRepr,
    WeightsOnDiskRepr, WorkingSetRepr, WorkspaceCapacityRepr, WorkspaceHandle, WorkspacePolicyRepr,
};
use crate::plugin::repr::{
    CacheEncodingRowRepr, EncodeInputRepr, SourceOperationContext, SourceParentEndpoint,
};
use crate::plugin::repr::{ChainedStepRepr, StepStateRepr, SynthesisRequestRepr, VoiceInfoRepr};
use crate::plugin::repr::{CommitVerifiedRepr, DeviceStageRepr, VerifyRunRepr};
use crate::plugin::repr::{CrossRegionRepr, FeatureWindowRepr};
use crate::plugin::repr::{
    DraftProposalRepr, SampledPickRepr, SamplingParamsRepr, SpeculativePickRepr,
};
use crate::plugin::repr::{GraphLoadAnswerRepr, GraphLoadRepr, GraphRequestRepr};
use crate::plugin::repr::{
    PrecisionCapabilityRepr, PrecisionRoleRepr, PrefixHoldingRepr, PrefixShareRepr,
    PrefixTransferRepr, RefusalReasonRepr, SeatAcquireRepr, SeatSupplyRepr, SnapshotStoreRepr,
    SynthesisAnswerRepr,
};
use crate::plugin::repr::{SeatImageAnswerRepr, SeatImageLimitsRepr, SeatImageRepr};
use crate::plugin::repr::{
    SpeechPatchesInfoRepr, SpeechPrefillAnswerRepr, SpeechPrefillRowRepr, SpeechStepAnswerRepr,
    SpeechStepRowRepr,
};
use crate::plugin::repr::{
    TensorCompositionRepr, TensorLinkRepr, TensorMemberRepr, TensorPlacementQueryRepr,
    TensorPlacementRepr, TensorRankRepr,
};
use crate::plugin::repr::{
    TransferAnswerRepr, TransferAsyncLimitsRepr, TransferSegmentRepr, TransferStateRepr,
};
use crate::plugin::repr::{UnitHomesRepr, UnitTierLedgerRepr, UnitTierPlanRepr};
use crate::plugin::status::Status;
use crate::plugin::version::{AbiVersion, admit_struct_size};

/// What a backend is created with.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct BackendCreateInfo {
    pub struct_size: usize,
    pub abi_version: u32,
    pub generation: u32,
    pub security: SecurityEnvelope,
}

/// One device, as it crosses.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct DeviceEntryRepr {
    pub physical_device: u64,
    pub adapter_instance: u64,
    pub adapter_path_kind: [u8; 32],
    pub adapter_path_kind_len: u32,
    pub adapter_path_version: u32,
}

/// A list of devices the plugin owns until `free_device_list`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct DeviceListRepr {
    pub devices: SliceRepr<DeviceEntryRepr>,
}

/// What a backend declares it can do, as a bitset over the presence predicates.
///
/// One flag per [`crate::plugin::groups::CapabilityPredicate`], which is why the predicate list is
/// the ABI's list too: a capability that has no predicate cannot gate a group, and a predicate that
/// has no flag cannot cross.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct CapabilityBlobRepr {
    pub struct_size: usize,
    /// One bit per predicate, bits 0 to 63 of `CapabilityPredicate::bit`. A `u64` since ABI 30 (ADR-0058),
    /// whose `batched-prefill` is the first predicate past bit 31.
    pub predicates: u64,
    /// **Bits 64 to 127 (ABI 87, ADR-0013 amendment of 2026-12-17 on speech patches)**: predicate bit `64 + n` is bit
    /// `n` of this word, `speech-patches` its bit 0. A bit no predicate names must be zero, as in `predicates`.
    pub predicates_high: u64,
    pub compliance_scopes: u32,
    /// Must be zero (ABI 30).
    pub reserved: u32,
}

impl CapabilityBlobRepr {
    /// A blob declaring `predicates` (both words) and `compliance_scopes`, its size written and its
    /// reserved word zero: the one constructor every backend answers `get_capabilities` with.
    #[must_use]
    pub const fn new(predicates: u128, compliance_scopes: u32) -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            predicates: predicates as u64,
            predicates_high: (predicates >> 64) as u64,
            compliance_scopes,
            reserved: 0,
        }
    }

    /// **Both predicate words as one set of 128 bits** (ABI 87): `predicates` the low word, `predicates_high` the high.
    #[must_use]
    pub const fn predicate_bits(&self) -> u128 {
        (self.predicates as u128) | ((self.predicates_high as u128) << 64)
    }

    /// Writes a set of 128 predicate bits into both words (ABI 87).
    pub const fn set_predicate_bits(&mut self, bits: u128) {
        self.predicates = bits as u64;
        self.predicates_high = (bits >> 64) as u64;
    }

    /// Whether the blob declares `predicate`, in whichever word its bit lies.
    #[must_use]
    pub const fn declares(&self, predicate: crate::plugin::groups::CapabilityPredicate) -> bool {
        self.predicate_bits() & predicate.mask() != 0
    }
}

/// What one execute carries, per submission and never cached.
///
/// `inputs` and `outputs` are what makes this a workload rather than a description of one. Until
/// they existed the whole ABI could name a submission, its preconditions and its publication
/// contracts, and could not name a single byte for the backend to read or a single place to put a
/// result — so `TF-P02-029` was unreachable and the second backend
/// (`evidence/TF-P02-028/abi-gaps.md`, G1) had to derive its inputs from the content address of the
/// region and hand its results back through a function that is not part of this ABI.
///
/// Both are slices of [`ExecutionBufferRepr`], which names a range of a plugin allocation rather
/// than a host address. Host memory reaches a device through
/// [`crate::plugin::groups::GroupFunction::CopyFromHost`] and comes back through
/// [`crate::plugin::groups::GroupFunction::CopyToHost`]; keeping those separate from the execute is
/// what stops a plugin holding a host pointer after the call it was lent for.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct ExecuteInfoRepr {
    pub struct_size: usize,
    pub identity: BackendSubmitIdentity,
    pub exact_preconditions: SliceRepr<StateRepresentationRequirementRepr>,
    pub publication_contracts: SliceRepr<ContentHashRepr>,
    /// The buffers this execution reads. Every entry must pass [`ExecutionBufferRepr::admit`] and
    /// must be readable.
    pub inputs: SliceRepr<ExecutionBufferRepr>,
    /// The buffers this execution writes. Every entry must pass [`ExecutionBufferRepr::admit`] and
    /// must be writable.
    pub outputs: SliceRepr<ExecutionBufferRepr>,
}

/// What an execute answered.
///
/// The event is the answer; the other two fields are what make the "a plugin does not cache
/// preconditions" rule checkable instead of asserted. A plugin reports which submission's
/// preconditions it applied and the digest of what it applied, and the core compares both with what
/// it sent. A plugin that reuses the previous submission's preconditions says so in `observed_*`,
/// and a plugin that lies about it is lying about an identity it also has to echo in its callback —
/// which is where chapter 15 already required the truth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct ExecuteResultRepr {
    pub struct_size: usize,
    pub event: EventHandle,
    pub observed_submission_intent: u64,
    pub observed_precondition_digest: ContentHashRepr,
    /// The security envelope the plugin resolved this execute under.
    ///
    /// Invariant 18 says the context and the tenant survive every handle resolution and every
    /// binding. Echoing them is what makes "survive" a comparison: the core sends an envelope and
    /// checks the one that comes back, so a swap in transit — or a plugin that resolved a handle
    /// under somebody else's context — is a refusal rather than a silent cross-tenant execution.
    pub observed_security: SecurityEnvelope,
    /// How many bytes the plugin wrote across the declared output buffers.
    ///
    /// Not a courtesy number. The core declared the output ranges, so it knows how many bytes it
    /// offered; a plugin that reports more than that is reporting a write it was not given room
    /// for, and a plugin that reports zero for a non-empty output declaration did not produce a
    /// result. Both are refusals in [`crate::plugin::binding::ExecuteRequest::confirm`], which is
    /// where "did you actually answer" stops being a hope.
    pub output_bytes_written: u64,
}

impl ExecuteResultRepr {
    /// The witness value: an execute that answers `Ok` without writing leaves this behind, and
    /// [`crate::plugin::ffi::call_out`] turns that into a refusal.
    #[must_use]
    pub const fn unwritten() -> Self {
        Self {
            struct_size: 0,
            event: EventHandle::NULL,
            observed_submission_intent: 0,
            observed_precondition_digest: ContentHashRepr::ZERO,
            observed_security: SecurityEnvelope {
                security_context: 0,
                tenant: 0,
            },
            output_bytes_written: 0,
        }
    }
}

/// What one bind carries: the stable constraint, the allocations it is stable over, and nothing
/// that belongs to a submission.
///
/// `allocations` is the *stable* half of the execution I/O that `ExecuteInfoRepr` carries the
/// per-submission half of. An executable is bound to the allocations its binding schema names once;
/// which ranges of them a given submission reads and writes is the submission's business. Splitting
/// it that way is the same split chapter 34 makes between a constraint and a precondition, and it
/// is why a tier relocation does not reissue the handle.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct BindInfoRepr {
    pub struct_size: usize,
    pub constraint_profile: ProfileRefRepr,
    pub carries_exact_requirement: u32,
    pub security: SecurityEnvelope,
    /// The allocations this executable is bound over. May be empty for an executable that reads and
    /// writes nothing, which is a legal if unusual thing to compile.
    pub allocations: SliceRepr<ExecutionBufferRepr>,
}

/// One transition of a maintenance commit.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct StateTransitionRepr {
    pub from: ProfileRefRepr,
    pub to: ProfileRefRepr,
    pub is_lossy: u32,
    pub admission: ContentHashRepr,
    pub durability_class: u32,
    pub orphan_ref: ContentHashRepr,
}

/// A maintenance commit, whole.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct MaintenanceCommitInfoRepr {
    pub struct_size: usize,
    pub transitions: SliceRepr<StateTransitionRepr>,
    pub safe_point: ContentHashRepr,
    pub security: SecurityEnvelope,
}

/// What an asynchronous state operation answered with.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct AsyncStateResultRepr {
    pub struct_size: usize,
    pub event: EventHandle,
    pub block_replica_leases: SliceRepr<u64>,
    pub representation_generation_lease: u64,
}

/// A block range for the tiering and persistent groups.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct BlockRangeRepr {
    pub first_block: u64,
    pub block_count: u64,
    pub tier: u32,
    pub reserved: u32,
}

/// One health report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct HealthRepr {
    pub struct_size: usize,
    pub healthy: u32,
    pub incarnation: u64,
    pub reset_count: u64,
}

/// What one backend was told to do to its own answers, as it crosses.
///
/// **This is a health statement, not a metric.** Nine environment variables of this workspace drop,
/// narrow or reorder work and every one of them makes the answer wrong on purpose; they are admitted
/// by one guard, and the guard writes the record so the two cannot drift. A backend reached through
/// this ABI has to be able to say what it admitted, because a core that prints a result without that
/// line is a core reporting a number it cannot attribute — which is the failure the guard exists for.
///
/// The names travel in a buffer the *caller* lends for the duration of the call, the way
/// [`crate::plugin::groups::GroupFunction::CopyToHost`] does. The alternative — a `SliceRepr` the
/// plugin owns — would need a matching free function and would put a second lifetime rule into a
/// group that has none.
///
/// **Empty is an answer and absence is not.** A backend with no probes answers `declared = 0`,
/// `probe_count = 0`, `name_bytes = 0`: a positive statement that it admitted nothing. A backend
/// that does not implement the surface leaves the function pointer null, and because
/// [`crate::plugin::groups::GroupFunction::WrongAnswerProbes`] is not optional the registry refuses
/// that registration. There is no third state and no default: nothing on this side ever turns a
/// missing function into "no probes declared".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct WrongAnswerDeclarationRepr {
    pub struct_size: usize,
    /// Non-zero exactly when this backend's run declared that a wrong answer is acceptable at all.
    ///
    /// Separate from `probe_count` because the declaration alone already changes what the engines
    /// refuse: a run that sets it and uses no probe is still not a result, and flattening the two
    /// into one number would lose exactly that run.
    pub declared: u32,
    /// How many probes were admitted. Zero beside a non-zero `declared` is legal and meaningful.
    pub probe_count: u32,
    /// How many bytes of the lent buffer hold the names, as comma-separated ASCII.
    pub name_bytes: usize,
    /// How many bytes the names need, whether or not they fitted.
    ///
    /// A plugin whose names do not fit writes `name_bytes = 0` and the true size here, and this side
    /// refuses. Truncating would hand back a shorter list of admitted probes than the backend
    /// admitted, which is the silent loss this whole surface exists to prevent.
    pub required_name_bytes: usize,
}

impl WrongAnswerDeclarationRepr {
    /// The most name bytes this ABI version carries in one call.
    ///
    /// A single call rather than a size-then-fetch pair: two calls could straddle an admission and
    /// report a count from one and names from the other. The limit is stated here, it is part of the
    /// contract artifact, and exceeding it is a refusal.
    pub const MAX_NAME_BYTES: usize = 4096;

    /// The witness [`crate::plugin::ffi::call_out`] arms the slot with. No plugin writes it: a
    /// declaration needing `usize::MAX` bytes of names does not fit in memory.
    #[must_use]
    pub const fn witness() -> Self {
        Self {
            struct_size: 0,
            declared: u32::MAX,
            probe_count: u32::MAX,
            name_bytes: usize::MAX,
            required_name_bytes: usize::MAX,
        }
    }
}

/// The identity kind of a PCI address in an [`OpenedDeviceIdentityReport`].
pub const IDENTITY_KIND_PCI: u32 = 1;

/// The identity kind of an Apple Metal device's registry ID in an
/// [`OpenedDeviceIdentityReport`] (`MTLDevice.registryID`).
///
/// Defined by report format version 2. The value 3 stays reserved (for a platform LUID) so a later
/// version does not reallocate it; version 2 refuses it exactly like 0 or any other value, and
/// names no constant and no byte rule for it.
pub const IDENTITY_KIND_APPLE_REGISTRY: u32 = 2;

/// The identity a plugin says the retained opened context of one device handle belongs to: a PCI
/// address, or an Apple Metal registry ID.
///
/// **Descriptive, never authority.** The report is exactly as trustworthy as the plugin that wrote
/// it: the host validates its structure, sizes and ranges and nothing else. It is not a credential,
/// a reservation, a registry key, an ownership or a deduplication proof, and it carries no path, no
/// generation, no kernel- or driver-assigned number and no software version (ADR-0030, ADR-0031).
/// The adapter path kind and version come from `get_descriptor` on the same handle, and the
/// generation from the host-validated [`DeviceHandle`]. (An Apple registry ID is a number the
/// platform assigned to the device for this boot; it names the opened device in the report and
/// nothing more.)
///
/// Layout (64-bit little-endian): `struct_size` at 0, `version` at 8, `identity_kind` at 12 and
/// `identity` at 16, 32 bytes with alignment 8 and no implicit padding, so derived equality is
/// byte-wise. The PCI identity bytes are the domain as `u16` little-endian (0-1), bus (2), device
/// at most 31 (3), function at most 7 (4) and an all-zero tail (5-15). `0000:00:00.0` is valid. The
/// Apple registry identity bytes are the registry ID as `u64` little-endian (0-7) and an all-zero
/// tail (8-15); an ID of zero is not a registry ID and is refused.
///
/// Every change to this type — a field, a wider domain, defining a reserved kind, a changed byte
/// rule — is a new report type and a new ABI version, not an edit. Version 2 (ABI 29) defined kind
/// 2; version 1 (ABIs 10 to 28) defined only PCI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct OpenedDeviceIdentityReport {
    /// Exactly 32.
    pub struct_size: usize,
    /// The report's own format version inside ABI 29: exactly 2.
    pub version: u32,
    /// [`IDENTITY_KIND_PCI`] or [`IDENTITY_KIND_APPLE_REGISTRY`].
    pub identity_kind: u32,
    /// The canonical identity bytes of that kind.
    pub identity: [u8; 16],
}

impl OpenedDeviceIdentityReport {
    /// The only report format version this build defines.
    pub const VERSION: u32 = 2;

    /// The host's out-slot witness: every field zero. [`Self::admit`] refuses it, so an admitted
    /// report never equals it and a callback that answers `OK` without writing is detectable.
    pub const UNWRITTEN: Self = Self {
        struct_size: 0,
        version: 0,
        identity_kind: 0,
        identity: [0; 16],
    };

    /// The one encoder of a PCI identity, so a producer never assembles identity bytes by hand.
    ///
    /// Applies the same byte rules as [`Self::admit`]: a device above 31 or a function above 7 is
    /// refused with `MalformedBuffer { function: GetOpenedDeviceIdentity }`.
    pub const fn pci(domain: u16, bus: u8, device: u8, function: u8) -> PluginResult<Self> {
        let domain = domain.to_le_bytes();
        let mut identity = [0_u8; 16];
        identity[0] = domain[0];
        identity[1] = domain[1];
        identity[2] = bus;
        identity[3] = device;
        identity[4] = function;
        if !pci_identity_is_canonical(&identity) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetOpenedDeviceIdentity,
            });
        }
        Ok(Self {
            struct_size: std::mem::size_of::<Self>(),
            version: Self::VERSION,
            identity_kind: IDENTITY_KIND_PCI,
            identity,
        })
    }

    /// The one encoder of an Apple registry identity: refused with `MalformedBuffer
    /// { function: GetOpenedDeviceIdentity }` for a registry ID of zero.
    pub const fn apple_registry(registry_id: u64) -> PluginResult<Self> {
        if registry_id == 0 {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetOpenedDeviceIdentity,
            });
        }
        let [a, b, c, d, e, f, g, h] = registry_id.to_le_bytes();
        let identity = [a, b, c, d, e, f, g, h, 0, 0, 0, 0, 0, 0, 0, 0];
        Ok(Self {
            struct_size: std::mem::size_of::<Self>(),
            version: Self::VERSION,
            identity_kind: IDENTITY_KIND_APPLE_REGISTRY,
            identity,
        })
    }

    /// The registry ID of an admitted Apple registry report, or `None` for any other kind.
    #[must_use]
    pub fn registry_id(&self) -> Option<u64> {
        if self.identity_kind != IDENTITY_KIND_APPLE_REGISTRY {
            return None;
        }
        let [a, b, c, d, e, f, g, h, ..] = self.identity;
        Some(u64::from_le_bytes([a, b, c, d, e, f, g, h]))
    }

    /// Admits a report, or refuses it with `MalformedBuffer { function: GetOpenedDeviceIdentity }`.
    ///
    /// In this order: `struct_size` is exactly 32, `version` is exactly 2, `identity_kind` is PCI
    /// or an Apple registry ID, and that kind's bytes are canonical. There is no prefix read, no
    /// "at least" and no second decoder; the reserved kind 3 is refused like any other.
    pub fn admit(&self) -> PluginResult<()> {
        let malformed = PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetOpenedDeviceIdentity,
        };
        if self.struct_size != std::mem::size_of::<Self>() {
            return Err(malformed);
        }
        if self.version != Self::VERSION {
            return Err(malformed);
        }
        let canonical = match self.identity_kind {
            IDENTITY_KIND_PCI => pci_identity_is_canonical(&self.identity),
            IDENTITY_KIND_APPLE_REGISTRY => apple_registry_identity_is_canonical(&self.identity),
            _ => false,
        };
        if !canonical {
            return Err(malformed);
        }
        Ok(())
    }
}

/// The PCI byte rule: any domain and bus, device at most 31, function at most 7, and bytes 5 to 15
/// zero. Range and zero-tail checks only; an all-zero address is legal.
const fn pci_identity_is_canonical(identity: &[u8; 16]) -> bool {
    let [_domain_low, _domain_high, _bus, device, function, tail @ ..] = identity;
    if *device > 31 || *function > 7 {
        return false;
    }
    let mut rest: &[u8] = tail;
    while let [byte, remaining @ ..] = rest {
        if *byte != 0 {
            return false;
        }
        rest = remaining;
    }
    true
}

/// The Apple registry byte rule: a registry ID that is not zero in bytes 0 to 7 and bytes 8 to 15
/// zero.
const fn apple_registry_identity_is_canonical(identity: &[u8; 16]) -> bool {
    let [a, b, c, d, e, f, g, h, tail @ ..] = identity;
    if u64::from_le_bytes([*a, *b, *c, *d, *e, *f, *g, *h]) == 0 {
        return false;
    }
    let mut rest: &[u8] = tail;
    while let [byte, remaining @ ..] = rest {
        if *byte != 0 {
            return false;
        }
        rest = remaining;
    }
    true
}

/// A generated function-table contract used by the portable optional wrapper.
pub trait ApiTableContract: Copy {
    fn admit_size(&self) -> PluginResult<()>;
    fn is_empty(&self) -> bool;
}

/// An optional group table with an explicit C representation.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct OptionalApiTable<T: Copy> {
    pub present: u32,
    pub reserved: u32,
    pub table: T,
}

impl<T: ApiTableContract> OptionalApiTable<T> {
    #[must_use]
    pub const fn absent(table: T) -> Self {
        Self {
            present: 0,
            reserved: 0,
            table,
        }
    }

    #[must_use]
    pub const fn present(table: T) -> Self {
        Self {
            present: 1,
            reserved: 0,
            table,
        }
    }

    pub fn admit(&self) -> PluginResult<()> {
        if self.present > 1 || self.reserved != 0 {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::Create,
            });
        }
        self.table.admit_size()?;
        if self.present == 0 && !self.table.is_empty() {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::Create,
            });
        }
        Ok(())
    }

    /// Validates the wrapper before exposing its optional payload to callback selection.
    pub fn as_ref(&self) -> PluginResult<Option<&T>> {
        self.admit()?;
        Ok((self.present == 1).then_some(&self.table))
    }

    /// Validates the wrapper before exposing its mutable payload to a producer.
    pub fn as_mut(&mut self) -> PluginResult<Option<&mut T>> {
        self.admit()?;
        Ok((self.present == 1).then_some(&mut self.table))
    }

    pub fn is_some(&self) -> PluginResult<bool> {
        self.admit()?;
        Ok(self.present == 1)
    }
}

/// Declares a `#[repr(C)]` function table together with its size check and its presence lookup.
///
/// The three things a table needs are written from one list: the struct, the `struct_size` this
/// build defines, and the answer to "is this group's function present". That answer is what the
/// registry checks against a declared capability, so a table whose fields and whose group's
/// function list disagreed would be a registry that validates the wrong thing — which is why the
/// mapping is generated rather than maintained.
macro_rules! api_table {
    (
        $(#[$meta:meta])*
        $name:ident, $label:expr, $group:expr, {
            $($field:ident : $signature:ty => $function:path),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy)]
        #[repr(C)]
        pub struct $name {
            /// The size of this struct as the plugin's build defines it.
            pub struct_size: usize,
            $(pub $field: Option<$signature>,)*
        }

        impl $name {
            /// The name of this table in a refusal and in the contract artifact.
            pub const LABEL: &'static str = $label;

            /// The group this table serves.
            #[must_use]
            pub const fn group() -> FunctionGroup {
                $group
            }

            /// An empty table: every function null. It is what a plugin that does not serve this
            /// group offers, and the registry is what decides whether that is legal.
            #[must_use]
            pub const fn empty() -> Self {
                Self {
                    struct_size: std::mem::size_of::<Self>(),
                    $($field: None,)*
                }
            }

            /// Refuses a table whose declared size is not the size this build defines.
            pub fn admit_size(&self) -> PluginResult<()> {
                admit_struct_size(Self::LABEL, std::mem::size_of::<Self>(), self.struct_size)
            }

            /// Whether a function of this group is present, or `None` if it is not a function of
            /// this group at all.
            #[must_use]
            pub fn present(&self, function: GroupFunction) -> Option<bool> {
                match function {
                    $($function => Some(self.$field.is_some()),)*
                    _ => None,
                }
            }

            /// Every function this table has a field for, in declaration order.
            #[must_use]
            pub const fn functions() -> &'static [GroupFunction] {
                &[$($function,)*]
            }
        }

        impl ApiTableContract for $name {
            fn admit_size(&self) -> PluginResult<()> {
                self.admit_size()
            }

            fn is_empty(&self) -> bool {
                $(self.$field.is_none())&&*
            }
        }

        impl std::fmt::Debug for $name {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                let mut list = formatter.debug_struct(Self::LABEL);
                list.field("struct_size", &self.struct_size);
                $(list.field(stringify!($field), &self.$field.is_some());)*
                list.finish()
            }
        }
    };
}

/// The core's completion handler, as it crosses C.
///
/// Named here rather than in each backend, because it is the ABI's type: it is what
/// `register_callback` takes and what a completion is delivered through. Two backends had written
/// the same alias, which is two definitions of one contract and the duplicate detector was right to
/// say so.
///
/// The identity pointer is borrowed for the duration of the call. A handler that keeps it keeps a
/// pointer into the caller's frame.
pub type CoreCompletionCallback = extern "C" fn(*const BackendSubmitIdentity, u32) -> Status;

api_table! {
    /// Bounded model artifact loading, present only with an explicit model-load capability.
    ModelArtifactLoadApi, "ModelArtifactLoadApi", FunctionGroup::ModelArtifactLoad, {
        get_model_load_capability: extern "C" fn(DeviceHandle, *const ProfileRefRepr, *const SourceOperationContext, *mut ModelArtifactLoadCapabilityRepr) -> Status => GroupFunction::GetModelLoadCapability,
        begin_model_load: extern "C" fn(DeviceHandle, *const ModelLoadContextRepr, *const ArtifactRepr, *const ModelSnapshotRepr, *const WorkspacePolicyRepr, *mut ModelLoadWorkspacePairRepr) -> Status => GroupFunction::BeginModelLoad,
        write_model_chunk: extern "C" fn(ModelLoadHandle, *const ModelLoadContextRepr, u32, u64, SliceRepr<u8>, ContentHashRepr) -> Status => GroupFunction::WriteModelChunk,
        seal_model: extern "C" fn(ModelLoadHandle, WorkspaceHandle, *const ModelLoadContextRepr, *mut ModelHandle) -> Status => GroupFunction::SealModel,
        abort_model_load: extern "C" fn(ModelLoadHandle, WorkspaceHandle, *const ModelLoadContextRepr) -> Status => GroupFunction::AbortModelLoad,
        release_model: extern "C" fn(ModelHandle, *const ModelLoadContextRepr) -> Status => GroupFunction::ReleaseModel,
        attach_workspace: extern "C" fn(ModelHandle, *const ModelLoadContextRepr, *const WorkspacePolicyRepr, *mut WorkspaceHandle) -> Status => GroupFunction::AttachWorkspace,
        get_workspace_capacity: extern "C" fn(WorkspaceHandle, *const ModelLoadContextRepr, *mut WorkspaceCapacityRepr) -> Status => GroupFunction::GetWorkspaceCapacity,
        release_workspace: extern "C" fn(WorkspaceHandle, *const ModelLoadContextRepr) -> Status => GroupFunction::ReleaseWorkspace,
        install_source_parent: extern "C" fn(DeviceHandle, *const SourceParentEndpoint, *const SourceOperationContext) -> Status => GroupFunction::InstallSourceParent,
    }
}

api_table! {
    /// Core: always present.
    BackendApi, "BackendApi", FunctionGroup::Core, {
        create: extern "C" fn(*const BackendCreateInfo, *mut BackendHandle) -> Status => GroupFunction::Create,
        destroy: extern "C" fn(BackendHandle) -> Status => GroupFunction::Destroy,
        probe: extern "C" fn(BackendHandle, *mut DeviceListRepr) -> Status => GroupFunction::Probe,
        free_device_list: extern "C" fn(BackendHandle, DeviceListRepr) -> Status => GroupFunction::FreeDeviceList,
        get_descriptor: extern "C" fn(DeviceHandle, *mut DeviceEntryRepr) -> Status => GroupFunction::GetDescriptor,
        get_capabilities: extern "C" fn(DeviceHandle, *mut CapabilityBlobRepr) -> Status => GroupFunction::GetCapabilities,
        open_device: extern "C" fn(BackendHandle, u64, *const SecurityEnvelope, *mut DeviceHandle) -> Status => GroupFunction::OpenDevice,
        close_device: extern "C" fn(DeviceHandle) -> Status => GroupFunction::CloseDevice,
        set_lifecycle_phase: extern "C" fn(BackendHandle, u32) -> Status => GroupFunction::SetLifecyclePhase,
    }
}

api_table! {
    /// Memory: present with `MemoryAndCopy`.
    MemoryApi, "MemoryApi", FunctionGroup::Memory, {
        alloc: extern "C" fn(DeviceHandle, u64, *mut u64) -> Status => GroupFunction::Alloc,
        free: extern "C" fn(DeviceHandle, u64) -> Status => GroupFunction::Free,
        copy: extern "C" fn(DeviceHandle, u64, u64, u64, *mut EventHandle) -> Status => GroupFunction::Copy,
        residency: extern "C" fn(DeviceHandle, u64, u32, *mut EventHandle) -> Status => GroupFunction::Residency,
        import_external_memory: extern "C" fn(DeviceHandle, u64, *mut u64) -> Status => GroupFunction::ImportExternalMemory,
        copy_from_host: extern "C" fn(DeviceHandle, u64, u64, SliceRepr<u8>, *mut EventHandle) -> Status => GroupFunction::CopyFromHost,
        copy_to_host: extern "C" fn(DeviceHandle, u64, u64, MutSliceRepr<u8>, *mut EventHandle) -> Status => GroupFunction::CopyToHost,
    }
}

api_table! {
    /// Queues and events: present with `MemoryAndCopy`. This is where TF-P02-009's contract crosses.
    QueuesEventsApi, "QueuesEventsApi", FunctionGroup::QueuesEvents, {
        create_queue: extern "C" fn(DeviceHandle, u32, *mut QueueHandle) -> Status => GroupFunction::CreateQueue,
        destroy_queue: extern "C" fn(QueueHandle) -> Status => GroupFunction::DestroyQueue,
        submit: extern "C" fn(QueueHandle, *const BackendSubmitIdentity, *mut EventHandle) -> Status => GroupFunction::Submit,
        query_event: extern "C" fn(EventHandle, *mut u32) -> Status => GroupFunction::QueryEvent,
        wait_event: extern "C" fn(EventHandle, u64) -> Status => GroupFunction::WaitEvent,
        cancel_event: extern "C" fn(EventHandle) -> Status => GroupFunction::CancelEvent,
        register_callback: extern "C" fn(DeviceHandle, CoreCompletionCallback, u64) -> Status => GroupFunction::RegisterCallback,
        unregister_callback: extern "C" fn(DeviceHandle, u64) -> Status => GroupFunction::UnregisterCallback,
    }
}

api_table! {
    /// Attempt recovery: present with a durable query level. Chapter 34's own table, in full.
    BackendAttemptRecoveryApi, "BackendAttemptRecoveryApi", FunctionGroup::AttemptRecovery, {
        get_backend_incarnation: extern "C" fn(BackendHandle, *mut u64) -> Status => GroupFunction::GetBackendIncarnation,
        get_recovery_domain: extern "C" fn(BackendHandle, *mut u64) -> Status => GroupFunction::GetRecoveryDomain,
        get_recoverable_incarnations: extern "C" fn(BackendHandle, *mut SliceRepr<u64>) -> Status => GroupFunction::GetRecoverableIncarnations,
        free_recoverable_incarnations: extern "C" fn(BackendHandle, SliceRepr<u64>) -> Status => GroupFunction::FreeRecoverableIncarnations,
        get_recovery_position: extern "C" fn(BackendHandle, *mut RecoveryDomainPositionRepr) -> Status => GroupFunction::GetRecoveryPosition,
        get_operation_capability: extern "C" fn(BackendHandle, u32, *mut AttemptRecoveryOperationCapabilityRepr) -> Status => GroupFunction::GetOperationCapability,
        query_attempt_status: extern "C" fn(BackendHandle, *const OperationAttemptKeyRepr, *mut BackendAttemptStatusRepr) -> Status => GroupFunction::QueryAttemptStatus,
        dispatch_deduplicated: extern "C" fn(BackendHandle, *const OperationAttemptKeyRepr, *const BackendSubmitIdentity, *mut EventHandle) -> Status => GroupFunction::DispatchDeduplicated,
        free_attempt_result: extern "C" fn(BackendHandle, u64) -> Status => GroupFunction::FreeAttemptResult,
    }
}

api_table! {
    /// Executable: present with any `CoreInference` profile.
    ExecutableApi, "ExecutableApi", FunctionGroup::Executable, {
        compile_region: extern "C" fn(DeviceHandle, *const ArtifactRepr, *mut ExecutableHandle) -> Status => GroupFunction::CompileRegion,
        load_region: extern "C" fn(DeviceHandle, *const ArtifactRepr, *mut ExecutableHandle) -> Status => GroupFunction::LoadRegion,
        unload_region: extern "C" fn(ExecutableHandle) -> Status => GroupFunction::UnloadRegion,
        get_binding_schema: extern "C" fn(ExecutableHandle, *mut ContentHashRepr) -> Status => GroupFunction::GetBindingSchema,
        bind: extern "C" fn(ExecutableHandle, *const BindInfoRepr) -> Status => GroupFunction::Bind,
        prepare_rebind: extern "C" fn(ExecutableHandle, *const BindInfoRepr, *mut ExecutableHandle) -> Status => GroupFunction::PrepareRebind,
        publish_rebind: extern "C" fn(ExecutableHandle, ExecutableHandle) -> Status => GroupFunction::PublishRebind,
        abort_rebind: extern "C" fn(ExecutableHandle) -> Status => GroupFunction::AbortRebind,
        execute: extern "C" fn(ExecutableHandle, *const ExecuteInfoRepr, *mut ExecuteResultRepr) -> Status => GroupFunction::Execute,
        invalidate_executable: extern "C" fn(ExecutableHandle) -> Status => GroupFunction::InvalidateExecutable,
    }
}

api_table! {
    /// State: present with state binding.
    StateApi, "StateApi", FunctionGroup::State, {
        materialize_state: extern "C" fn(DeviceHandle, *const StateRepresentationRequirementRepr, *mut StateHandle) -> Status => GroupFunction::MaterializeState,
        bind_state: extern "C" fn(StateHandle, ExecutableHandle) -> Status => GroupFunction::BindState,
        fork_state: extern "C" fn(StateHandle, *mut StateHandle) -> Status => GroupFunction::ForkState,
        append_state: extern "C" fn(StateHandle, *const BlockRangeRepr, *mut AsyncStateResultRepr) -> Status => GroupFunction::AppendState,
        checkpoint_state: extern "C" fn(StateHandle, *mut ContentHashRepr) -> Status => GroupFunction::CheckpointState,
        export_state: extern "C" fn(StateHandle, *mut AsyncStateResultRepr) -> Status => GroupFunction::ExportState,
        import_state: extern "C" fn(DeviceHandle, *const ContentHashRepr, *mut AsyncStateResultRepr) -> Status => GroupFunction::ImportState,
        release_state: extern "C" fn(StateHandle) -> Status => GroupFunction::ReleaseState,
        maintenance_commit: extern "C" fn(StateHandle, *const MaintenanceCommitInfoRepr, *mut EventHandle) -> Status => GroupFunction::MaintenanceCommit,
    }
}

api_table! {
    /// State encoding: present with declared encoding profiles.
    StateEncodingApi, "StateEncodingApi", FunctionGroup::StateEncoding, {
        enumerate_profile_patterns: extern "C" fn(DeviceHandle, *mut SliceRepr<ProfileRefRepr>) -> Status => GroupFunction::EnumerateProfilePatterns,
        query_kernel_access: extern "C" fn(DeviceHandle, *const ProfileRefRepr, *mut u32) -> Status => GroupFunction::QueryKernelAccess,
        enumerate_transcode_graph: extern "C" fn(DeviceHandle, *mut SliceRepr<StateTransitionRepr>) -> Status => GroupFunction::EnumerateTranscodeGraph,
        validate_instance: extern "C" fn(DeviceHandle, *const ProfileRefRepr, *const ContentHashRepr) -> Status => GroupFunction::ValidateInstance,
        transcode: extern "C" fn(StateHandle, *const StateTransitionRepr, *mut AsyncStateResultRepr) -> Status => GroupFunction::Transcode,
        query_lineage: extern "C" fn(StateHandle, *mut ContentHashRepr) -> Status => GroupFunction::QueryLineage,
    }
}

api_table! {
    /// State tiering: present with declared tiers.
    StateTieringApi, "StateTieringApi", FunctionGroup::StateTiering, {
        enumerate_tiers: extern "C" fn(DeviceHandle, *mut SliceRepr<u32>) -> Status => GroupFunction::EnumerateTiers,
        reserve_blocks: extern "C" fn(DeviceHandle, *const BlockRangeRepr, *mut u64) -> Status => GroupFunction::ReserveBlocks,
        prefetch_blocks: extern "C" fn(StateHandle, *const BlockRangeRepr, *mut AsyncStateResultRepr) -> Status => GroupFunction::PrefetchBlocks,
        writeback_blocks: extern "C" fn(StateHandle, *const BlockRangeRepr, *mut AsyncStateResultRepr) -> Status => GroupFunction::WritebackBlocks,
        evict_blocks: extern "C" fn(StateHandle, *const BlockRangeRepr, *mut AsyncStateResultRepr) -> Status => GroupFunction::EvictBlocks,
        query_residency: extern "C" fn(StateHandle, *const BlockRangeRepr, *mut u32) -> Status => GroupFunction::QueryResidency,
        repair_replica: extern "C" fn(StateHandle, *const BlockRangeRepr, *mut AsyncStateResultRepr) -> Status => GroupFunction::RepairReplica,
    }
}

api_table! {
    /// Persistent state: present with a persistent tier.
    PersistentStateApi, "PersistentStateApi", FunctionGroup::PersistentState, {
        open_store: extern "C" fn(DeviceHandle, u64, *mut StoreHandle) -> Status => GroupFunction::OpenStore,
        close_store: extern "C" fn(StoreHandle) -> Status => GroupFunction::CloseStore,
        commit_manifest: extern "C" fn(StoreHandle, *const ContentHashRepr, *mut DurabilityProofRepr) -> Status => GroupFunction::CommitManifest,
        read_block: extern "C" fn(StoreHandle, *const BlockRangeRepr, *mut SliceRepr<u8>) -> Status => GroupFunction::ReadBlock,
        write_block: extern "C" fn(StoreHandle, *const BlockRangeRepr, *const SliceRepr<u8>, *mut DurabilityProofRepr) -> Status => GroupFunction::WriteBlock,
        durability_proof: extern "C" fn(StoreHandle, *const ContentHashRepr, *mut DurabilityProofRepr) -> Status => GroupFunction::DurabilityProof,
        crypto_erase: extern "C" fn(StoreHandle, *const ContentHashRepr) -> Status => GroupFunction::CryptoErase,
    }
}

api_table! {
    /// Batch mutation: present with declared safe points.
    BatchMutationApi, "BatchMutationApi", FunctionGroup::BatchMutation, {
        prepare_batch_change: extern "C" fn(ExecutableHandle, *const ContentHashRepr, *mut u64) -> Status => GroupFunction::PrepareBatchChange,
        commit_batch_change: extern "C" fn(ExecutableHandle, u64, *mut EventHandle) -> Status => GroupFunction::CommitBatchChange,
        query_safe_points: extern "C" fn(ExecutableHandle, *mut SliceRepr<u32>) -> Status => GroupFunction::QuerySafePoints,
    }
}

api_table! {
    /// Managed graph: present for a managed graph accelerator.
    ManagedGraphApi, "ManagedGraphApi", FunctionGroup::ManagedGraph, {
        compile_managed_graph: extern "C" fn(DeviceHandle, *const ContentHashRepr, *mut ExecutableHandle) -> Status => GroupFunction::CompileManagedGraph,
        destroy_managed_graph: extern "C" fn(ExecutableHandle) -> Status => GroupFunction::DestroyManagedGraph,
        execute_managed_graph: extern "C" fn(ExecutableHandle, *const ExecuteInfoRepr, *mut ExecuteResultRepr) -> Status => GroupFunction::ExecuteManagedGraph,
        managed_placement_report: extern "C" fn(ExecutableHandle, *mut ContentHashRepr) -> Status => GroupFunction::ManagedPlacementReport,
    }
}

api_table! {
    /// Distributed and interop: present with `Distributed` or a declared interop capability.
    DistributedInteropApi, "DistributedInteropApi", FunctionGroup::DistributedInterop, {
        enable_peer_access: extern "C" fn(DeviceHandle, u64) -> Status => GroupFunction::EnablePeerAccess,
        register_memory: extern "C" fn(DeviceHandle, u64, u64, *mut u64) -> Status => GroupFunction::RegisterMemory,
        transfer: extern "C" fn(DeviceHandle, u64, u64, u64, *mut EventHandle) -> Status => GroupFunction::Transfer,
        collective: extern "C" fn(DeviceHandle, u32, *const SliceRepr<u64>, *mut EventHandle) -> Status => GroupFunction::Collective,
        import_fence: extern "C" fn(DeviceHandle, u64, *mut EventHandle) -> Status => GroupFunction::ImportFence,
    }
}

api_table! {
    /// Telemetry and health: always present. Metrics may be null; health may not.
    TelemetryHealthApi, "TelemetryHealthApi", FunctionGroup::TelemetryHealth, {
        device_metrics: extern "C" fn(DeviceHandle, *mut SliceRepr<u64>) -> Status => GroupFunction::DeviceMetrics,
        utilization: extern "C" fn(DeviceHandle, *mut u32) -> Status => GroupFunction::Utilization,
        health: extern "C" fn(DeviceHandle, *mut HealthRepr) -> Status => GroupFunction::Health,
        subscribe_events: extern "C" fn(DeviceHandle, extern "C" fn(u32, u64) -> Status, u64) -> Status => GroupFunction::SubscribeEvents,
        wrong_answer_probes: extern "C" fn(DeviceHandle, MutSliceRepr<u8>, *mut WrongAnswerDeclarationRepr) -> Status => GroupFunction::WrongAnswerProbes,
    }
}

api_table! {
    /// Opened device identity: present with `opened-device-identity`.
    OpenedDeviceIdentityApi, "OpenedDeviceIdentityApi", FunctionGroup::OpenedDeviceIdentity, {
        get_opened_device_identity: extern "C" fn(DeviceHandle, *mut OpenedDeviceIdentityReport) -> Status => GroupFunction::GetOpenedDeviceIdentity,
    }
}

api_table! {
    /// **Live seat, pool and prefix state of a loaded model (ADR-0034 Stage 2).**
    ///
    /// Present with `model-artifact-load and model-execution-state`.
    ///
    /// `get_seat_capacity` answers two structures in one call and that is the design rather than a
    /// hedge: the seat's figures and the workspace's pool figures are read under the same lock at
    /// the same instant, so a caller cannot take a pool figure at one moment and a seat figure at
    /// another and print a line whose halves never coexisted.
    ///
    /// `bind_model` associates an executable with a `(model, workspace)` pair. It is a binding and
    /// not an authorization: the envelope must be unchanged on return and no token crosses.
    ModelExecutionStateApi, "ModelExecutionStateApi", FunctionGroup::ModelExecutionState, {
        bind_model: extern "C" fn(ExecutableHandle, *const SeatContextRepr) -> Status => GroupFunction::BindModel,
        reserve_seat: extern "C" fn(*const SeatContextRepr, u64, *mut SeatReservationRepr) -> Status => GroupFunction::ReserveSeat,
        truncate_seat: extern "C" fn(*const SeatContextRepr, u64, *mut u64) -> Status => GroupFunction::TruncateSeat,
        get_seat_capacity: extern "C" fn(*const SeatContextRepr, *mut SeatCapacityRepr, *mut PlacementReportRepr) -> Status => GroupFunction::GetSeatCapacity,
        park_prefix: extern "C" fn(*const PrefixContextRepr, *mut u32) -> Status => GroupFunction::ParkPrefix,
        unpark_prefix: extern "C" fn(*const PrefixContextRepr, *mut u64) -> Status => GroupFunction::UnparkPrefix,
        drop_parked_prefix: extern "C" fn(*const PrefixContextRepr, *mut u32) -> Status => GroupFunction::DropParkedPrefix,
        read_parked_prefix: extern "C" fn(*const PrefixContextRepr, MutSliceRepr<u8>, *mut u64) -> Status => GroupFunction::ReadParkedPrefix,
        admit_parked_prefix: extern "C" fn(*const PrefixContextRepr, SliceRepr<u8>, *mut u32) -> Status => GroupFunction::AdmitParkedPrefix,
        restore_prefix_bytes: extern "C" fn(*const PrefixContextRepr, SliceRepr<u8>, *mut u32) -> Status => GroupFunction::RestorePrefixBytes,
        graft_prefix_bytes: extern "C" fn(*const PrefixContextRepr, SliceRepr<u8>, *mut u32) -> Status => GroupFunction::GraftPrefixBytes,
        decode_batched: extern "C" fn(ExecutableHandle, *const SeatContextRepr, SliceRepr<BatchedStepRepr>, MutSliceRepr<u8>, *mut u64) -> Status => GroupFunction::DecodeBatched,
        release_seat: extern "C" fn(*const SeatContextRepr) -> Status => GroupFunction::ReleaseSeat,
    }
}

api_table! {
    /// **What the serving adapter needs and no earlier word carries (ADR-0037).**
    ///
    /// Present with `model-artifact-load and model-execution-state and serving-support`.
    ///
    /// Every function names a seat context. `set_prefix_store_budget` and `get_placement_ledger`
    /// act on the context's workspace and the backend ignores which of its seats is named, as
    /// group 15's store operations do; `last_step_occupancy` answers for the named seat.
    ///
    /// * `set_prefix_store_budget` sets the host bytes the workspace's prefix store may hold. Zero
    ///   switches the store off, so every park is a miss. A backend refuses it `BUSY` while any
    ///   prefix is parked: the serving core owns the records of those handles, and a store that
    ///   dropped their bytes under it would answer a record with nothing.
    /// * `get_placement_ledger` answers the figures of the operator's placement line.
    /// * `last_step_occupancy` answers the doorbell-to-completion device time of the last step the
    ///   seat ran, in nanoseconds, or `u64::MAX` when no step has run on it since it was last
    ///   released or the backend cannot say.
    ///
    /// Descriptive or configuration only: no token crosses and nothing is granted.
    ServingSupportApi, "ServingSupportApi", FunctionGroup::ServingSupport, {
        set_prefix_store_budget: extern "C" fn(*const SeatContextRepr, u64) -> Status => GroupFunction::SetPrefixStoreBudget,
        get_placement_ledger: extern "C" fn(*const SeatContextRepr, *mut PlacementLedgerRepr) -> Status => GroupFunction::GetPlacementLedger,
        last_step_occupancy: extern "C" fn(*const SeatContextRepr, *mut u64) -> Status => GroupFunction::LastStepOccupancy,
    }
}

api_table! {
    /// **One decode step, or a batch of them, answered into rows the caller owns (ADR-0038).**
    ///
    /// Present with `model-artifact-load and model-execution-state and model-step-rows`.
    ///
    /// `step_rows` runs one decode step for each entry of `steps`, on the seat that entry names,
    /// and writes each answered row into **its own destination**: `rows[i]` is where step `i`'s row
    /// goes, and each destination must be exactly one vocabulary wide. `rows.len()` must equal
    /// `steps.len()`; anything else is refused before any step runs. `presence` is one byte per
    /// step, as group 15's `decode_batched` uses it, and the out parameter answers how many rows
    /// were written.
    ///
    /// **One destination per row and not one span**, and that is measured rather than stylistic: a
    /// caller hands out each row on its own, so a single span would have to be cut up afterwards —
    /// one more copy of every row, which at eight Qwen rows is 147 µs a step, larger than
    /// everything this group removes.
    ///
    /// **Complete on return.** No event is minted and there is nothing to wait on. That is the
    /// whole of why the group exists: the road it replaces is `copy_from_host`, a wait, `execute`,
    /// a wait, `copy_to_host` and a wait — six host calls serialized between two device operations
    /// where one is needed, and one extra copy of every row
    /// (`evidence/TF-P02-029/stage3-h2-attribution-2026-09-23.md`).
    ///
    /// **One step and many are one word.** A batch of one is a serial step and a batch of several
    /// is a batched dispatch; that is the mapping a backend already makes between its own two
    /// roads, and the caller does not choose it. Nothing here is an authorization: the executable
    /// must be bound to the `(model, workspace)` pair the seat names, exactly as `decode_batched`
    /// requires, and no token crosses.
    ModelStepRowsApi, "ModelStepRowsApi", FunctionGroup::ModelStepRows, {
        step_rows: extern "C" fn(ExecutableHandle, *const SeatContextRepr, SliceRepr<BatchedStepRepr>, SliceRepr<MutSliceRepr<f32>>, MutSliceRepr<u8>, *mut u64) -> Status => GroupFunction::StepRows,
    }
}

api_table! {
    /// **What a device is, for placement, answered before anything is loaded on it (ADR-0039).**
    ///
    /// Present with `placement-capabilities`, alone: every word takes a device handle and nothing a
    /// model group mints.
    ///
    /// * `get_placement_capabilities` answers the tiers, the allocation granule, the alignment, the
    ///   driver's headroom and the positions one pool block holds.
    /// * `get_kv_block_bytes` answers what one block of a key and value pool costs, in the encoding
    ///   pair named by two explicit tags, for the model shape given — and how many layers of that
    ///   shape hold a cache.
    /// * `working_set_bytes` answers the working set the engine that runs the given shape opens for
    ///   `seats` seats over `positions` positions, cut for prefill chunks of `chunk_tokens` — the
    ///   figure the placement ledger's `working` reports once the engine is open. A backend answers
    ///   for the chunk it cuts and refuses another.
    ///
    /// **Descriptive, and nothing more.** No word reserves memory, opens an engine or grants a
    /// placement; no policy moves into a backend with them. A host holds these figures against a
    /// budget it was given and decides nothing on a backend's behalf.
    PlacementCapabilitiesApi, "PlacementCapabilitiesApi", FunctionGroup::PlacementCapabilities, {
        get_placement_capabilities: extern "C" fn(DeviceHandle, *mut PlacementCapabilitiesRepr) -> Status => GroupFunction::GetPlacementCapabilities,
        get_kv_block_bytes: extern "C" fn(DeviceHandle, *const ModelShapeRepr, u32, u32, *mut KvBlockBytesRepr) -> Status => GroupFunction::GetKvBlockBytes,
        working_set_bytes: extern "C" fn(DeviceHandle, *const ModelShapeRepr, u64, u64, u64, *mut WorkingSetRepr) -> Status => GroupFunction::WorkingSetBytes,
        get_cache_encodings: extern "C" fn(DeviceHandle, *mut CacheEncodingRowRepr) -> Status => GroupFunction::GetCacheEncodings,
    }
}

api_table! {
    /// **Weights the card and host tiers cannot hold, streamed from a spill file (ADR-0040).**
    ///
    /// Present with `model-artifact-load` and `weight-streaming` together: the second word names a
    /// loading handle, which group 13 mints.
    ///
    /// * `streaming_window_bytes` answers what a window of `slots` host-memory slots costs for a
    ///   model shape — each slot as large as the largest layer a model of that shape can have in
    ///   any encoding the backend admits — how many layers can stream, and, for the manifest the
    ///   load will begin with, the bytes of its arena that never stream and stay in host memory.
    ///   Answerable before any load; it reads no device.
    /// * `set_weight_tiers` sets, on a load before its first write, the most of the host tier its
    ///   weights may take (the window included), the most of the disk the spill file may take, and
    ///   the directory the backend makes the file in. A load no tiers were set on places its
    ///   weights as every load before ABI 15 did.
    /// * `get_weights_on_disk` answers, on a seat, the bytes of its model the spill file streams:
    ///   the one figure the placement ledger does not carry, so the host holds the ledger's host
    ///   part to the byte for every load.
    ///
    /// **The host keeps the policy, the backend reports its own cost** (ADR-0039's precedent): the
    /// window is a list of that backend's buffers, so a host that computed it would be a second
    /// copy of the backend; which ceiling and which directory are the host's to say. Nothing here
    /// grants, reserves or authorizes anything.
    ///
    /// **ABI 47 appends three words, mandatory under `unit-tiers`** (and null without it;
    /// ADR-0068 section 13.2), for a profile whose weights are placed by unit:
    ///
    /// * `plan_unit_tiers` answers, before any load, per unit class (expert units, n-gram table
    ///   rows, embedding rows) a unit's bytes and the count, the bytes that never move, and how
    ///   many counts of the routing profile it read (`profile`, one `u32` an expert unit, empty for
    ///   none, at most [`crate::plugin::repr::UNIT_PROFILE_MAX_COUNTS`]).
    /// * `set_unit_homes` sets, on a load before its first write and once, how many units of each
    ///   class the card, host and disk homes hold, the card pool's and the host cache's slots and
    ///   the profile's content address; homes that do not add up to the model's units are refused
    ///   `INVALID` with no effect.
    /// * `get_unit_tiers` answers, on a seat, its model's homes and caches by class in bytes, held
    ///   against the ledger as `get_weights_on_disk` is, and descriptive counters since the load.
    WeightStreamingApi, "WeightStreamingApi", FunctionGroup::WeightStreaming, {
        streaming_window_bytes: extern "C" fn(DeviceHandle, *const ModelShapeRepr, *const ArtifactRepr, u64, *mut StreamingWindowRepr) -> Status => GroupFunction::StreamingWindowBytes,
        set_weight_tiers: extern "C" fn(ModelLoadHandle, *const ModelLoadContextRepr, *const WeightTiersRepr) -> Status => GroupFunction::SetWeightTiers,
        get_weights_on_disk: extern "C" fn(*const SeatContextRepr, *mut WeightsOnDiskRepr) -> Status => GroupFunction::GetWeightsOnDisk,
        plan_unit_tiers: extern "C" fn(DeviceHandle, *const ModelShapeRepr, *const ArtifactRepr, SliceRepr<u32>, *mut UnitTierPlanRepr) -> Status => GroupFunction::PlanUnitTiers,
        set_unit_homes: extern "C" fn(ModelLoadHandle, *const ModelLoadContextRepr, *const UnitHomesRepr) -> Status => GroupFunction::SetUnitHomes,
        get_unit_tiers: extern "C" fn(*const SeatContextRepr, *mut UnitTierLedgerRepr) -> Status => GroupFunction::GetUnitTiers,
    }
}

api_table! {
    /// **A non-generating forward pass, answered into rows the caller owns (ADR-0043).**
    ///
    /// Present with `model-artifact-load and model-execution-state and model-encode`.
    ///
    /// `encode` runs each entry of `inputs` as a whole sequence from position zero, on the seat the
    /// context names, and writes each answer into **its own destination**: `outputs[i]` is input
    /// `i`'s, exactly the model's hidden width for [`crate::plugin::repr::ENCODE_OUTPUT_HIDDEN`]
    /// and exactly `select.len()` wide for
    /// [`crate::plugin::repr::ENCODE_OUTPUT_SELECTED_LOGITS`]. `outputs.len()` must equal
    /// `inputs.len()`; anything else is refused before any work. The out parameter answers how many
    /// destinations were written, which must be all of them.
    ///
    /// **The seat is scratch, never state.** It must hold no positions on entry and holds none on
    /// return, whatever the outcome: no key or value survives, nothing is parked, published or
    /// retained. The executable must be bound to the seat's `(model, workspace)` pair, exactly as
    /// `decode_batched` requires.
    ///
    /// **Complete on return**, as group 17 is: no event is minted. Several inputs are one call —
    /// a backend may run them as one varlen batch or one after another, and the caller does not
    /// choose. Nothing here is an authorization and no token crosses.
    ModelEncodeApi, "ModelEncodeApi", FunctionGroup::ModelEncode, {
        encode: extern "C" fn(ExecutableHandle, *const SeatContextRepr, SliceRepr<EncodeInputRepr>, SliceRepr<MutSliceRepr<f32>>, *mut u64) -> Status => GroupFunction::Encode,
    }
}

api_table! {
    /// **A loaded tensor graph run on caller-owned tensors (ADR-0045).**
    ///
    /// Present with `model-artifact-load and tensor-graph`.
    ///
    /// `begin_graph_load` begins a group-13 load of a specialised graph: the same load context and
    /// artifact as `begin_model_load`, and a [`GraphLoadRepr`] naming its ports in place of a
    /// decoder's snapshot and policy. It answers the load and workspace handles and one seat's
    /// arena bytes. The backend recomputes the signature from the ports it received and refuses
    /// (`INVALID`) an artifact that declares other ports; it refuses (`UNSUPPORTED`) an operator,
    /// attribute or dtype it has no kernel for, at load and never at run. The load's chunks, seal,
    /// abort and releases are group 13's own words.
    ///
    /// `run_graph` runs one to `max_requests` independent requests on the slot the seat context
    /// names (`slot < seats`). Each request carries one tensor per input port and one caller-owned
    /// output per output port, in port order; the backend writes each output's `rank`, `shape`,
    /// `written` and bytes, never more than `written`. All or nothing: a refusal writes no
    /// `written`, and the out parameter is the number of requests answered, all of them on `OK`.
    /// Nothing survives a call, no event is minted, and `run_graph` is safe to call from several
    /// threads on distinct slots.
    TensorGraphApi, "TensorGraphApi", FunctionGroup::TensorGraph, {
        begin_graph_load: extern "C" fn(DeviceHandle, *const ModelLoadContextRepr, *const ArtifactRepr, *const GraphLoadRepr, *mut GraphLoadAnswerRepr) -> Status => GroupFunction::BeginGraphLoad,
        run_graph: extern "C" fn(*const SeatContextRepr, SliceRepr<GraphRequestRepr>, *mut u64) -> Status => GroupFunction::RunGraph,
    }
}

api_table! {
    /// **Speculative decoding on a live seat (ABI 20, ADR-0038 amendment of 2026-10-13).**
    ///
    /// Present with `model-artifact-load and model-execution-state and speculative-verify`;
    /// `attach_drafter` and `draft` are mandatory only under `speculative-draft` and may be null
    /// without it, in which case the host refuses them before crossing.
    ///
    /// `verify_rows` is batched as `step_rows` is: the context names the model and workspace and
    /// every [`VerifyRunRepr`] names its own seat, at most once. A run checks one to
    /// [`crate::plugin::repr::SPECULATIVE_VERIFY_MAX_TOKENS`] tokens on a seat that holds exactly
    /// `first_position` positions and is not verify-pending, with `first_position + len` inside the
    /// seat's reservation; the call answers at most the model's verify-call rows in all
    /// (`verify_call_rows`, ABI 84; [`crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS`] where it answers zero). `rows` holds one
    /// destination per token, in run order then token order, each one vocabulary wide exactly as
    /// `step_rows` requires, and each receives — bit for bit, whatever the other runs are — the
    /// row a single `step_rows` of `(slot, token, position)` answers after the earlier tokens were
    /// stepped one at a time. On `OK` the out parameter is the number of rows; every named seat's
    /// cache holds `first_position + len` positions and the seat is **verify-pending**: a model
    /// whose shape declares recurrence still holds the recurrent state at `first_position`. While
    /// pending, every word naming the seat but `commit_verified` and `release_seat` is refused
    /// `BUSY`.
    ///
    /// `commit_verified` ends the pending verify of every seat a [`CommitVerifiedRepr`] names
    /// (each at most once), keeping `kept <= n` of its `n` tokens — and a run of one token keeps
    /// it, `kept == 1`: that run is an ordinary step, which a recurrent seat folds as it runs and
    /// cannot take back. The seat then holds
    /// `first_position + kept` positions, and a recurrent state is bit for bit the state after
    /// decoding only the kept tokens. The out parameter is the number of seats committed. It is the
    /// one word that ends a verify on every model, and it also cuts an attached drafter's context
    /// to the kept positions.
    ///
    /// `attach_drafter` associates the drafter model its second context names with the target model
    /// its first names (both `slot == 0`): slot `s` of the target's workspace drafts with slot `s`
    /// of the drafter's. Refused unless every target seat holds no positions; a drafter context
    /// whose model handle is null detaches. `draft` proposes up to `out.len()` tokens following
    /// `last_token` — the committed token at position `p`, not yet fed — on a seat holding `p`
    /// positions and not verify-pending, and never changes the target seat; refused when no drafter
    /// is attached.
    ///
    /// **ABI 84: `verify_call_rows`**, mandatory with the group: the most rows one verify call of the model its context
    /// names takes (`slot == 0`), the same bound on the runs or commits one call of `verify_rows`, `verify_greedy`,
    /// `verify_sampled`, `verify_speculative` and `commit_verified` names. Zero is the default,
    /// [`crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS`]; any other answer lies from it to
    /// [`crate::plugin::repr::SPECULATIVE_VERIFY_MOST_ROWS`] (read by
    /// [`crate::plugin::repr::verify_call_rows_of`]), and one outside them is a broken bound. The answer is the model's
    /// for as long as it is loaded; the host asks it once a model and holds every verify word to it before crossing. A
    /// verify row's bits stay the row its plain step answers, at any width the answer allows.
    ///
    /// **ABI 86: `let_go_drafting`**, mandatory with the group: the host's gate let the request on the seat its context
    /// names go (`slot` the seat): it asks no draft for that seat again in its request. From the call on the backend
    /// feeds the seat's rows to no drafter, lets the seat's drafter context go and keeps no rule of a seat that may draft
    /// for it (a chained step it held back for a draft, a chain it broke for one), until the seat's next request starts
    /// at position zero. A seat whose step is in flight is let go at the backend's next pass boundary, never inside that
    /// step; the word reads no ticket and changes no row of any step. `OK` with no effect where no drafter is attached
    /// or the seat holds no context; a `draft` naming the seat afterwards writes nothing. The host may send it at a
    /// request's open, before its prompt (2026-12-17, the break-even row at the seating): a backend that keeps the seat
    /// out until its promise is given back (AMD) captures nothing of that prompt, and one that starts it again at the
    /// prompt's run from position zero feeds it until its idle rule, as before the word; no draft is asked of it.
    ///
    /// **ABI 92: `hold_drafting`**, mandatory with the group: a request waits for room that the seat's drafts hold. `held = 1`
    /// takes the verify records the backend keeps ahead for the seat out of its promise; the request goes on undrafted, and
    /// its drafter context stays fed however long nobody asks it. `held = 0` promises them again where the budget holds them
    /// beside every other promise. The out parameter is the bytes of records the word moved. After a hold zero says that
    /// nothing was given and the seat drafts on (a backend that keeps no records ahead for a seat, or one whose verify still
    /// waits for its commit), any other answer that it is held. After a release zero says that the seat stays held, any other
    /// answer that it drafts again. A release that finds no room is `OK` and zero: it is no `BUSY` and writes no group 39
    /// record, so nobody gives room for a draft. The hold ends with the request or with its `let_go_drafting`. No row of any
    /// step changes.
    ///
    /// **Complete on return**, as group 17 is: no event is minted and no token is an authorization.
    SpeculativeVerifyApi, "SpeculativeVerifyApi", FunctionGroup::SpeculativeVerify, {
        verify_rows: extern "C" fn(ExecutableHandle, *const SeatContextRepr, SliceRepr<VerifyRunRepr>, SliceRepr<MutSliceRepr<f32>>, *mut u64) -> Status => GroupFunction::VerifyRows,
        commit_verified: extern "C" fn(*const SeatContextRepr, SliceRepr<CommitVerifiedRepr>, *mut u64) -> Status => GroupFunction::CommitVerified,
        attach_drafter: extern "C" fn(*const SeatContextRepr, *const SeatContextRepr) -> Status => GroupFunction::AttachDrafter,
        draft: extern "C" fn(ExecutableHandle, *const SeatContextRepr, u32, MutSliceRepr<u32>, *mut u64) -> Status => GroupFunction::Draft,
        verify_call_rows: extern "C" fn(*const SeatContextRepr, *mut u64) -> Status => GroupFunction::VerifyCallRows,
        let_go_drafting: extern "C" fn(*const SeatContextRepr) -> Status => GroupFunction::LetGoDrafting,
        hold_drafting: extern "C" fn(*const SeatContextRepr, u32, *mut u64) -> Status => GroupFunction::HoldDrafting,
    }
}

api_table! {
    /// **One model split by layer range across several devices of one backend instance (ABI 21,
    /// ADR-0013 amendment of 2026-10-14).**
    ///
    /// Present with `model-artifact-load and model-execution-state and device-span`; both words are
    /// mandatory under it.
    ///
    /// `span_model` declares that the model the loading handle is loading is split across the
    /// [`DeviceStageRepr`]s it names: stage `i` holds layers `[stages[i - 1].layer_end,
    /// stages[i].layer_end)`, stage zero from layer zero. It is called after `begin_model_load` and
    /// before the first `write_model_chunk`, at most once; the backend refuses it otherwise. The host
    /// admits the list before crossing ([`crate::plugin::repr::admit_device_span`]): two to
    /// thirty-two stages (ABI 24; eight before it), layer ends strictly increasing and past zero,
    /// reserved words zero, no device named twice. The backend checks that stage zero's device is the loading device, that every device
    /// is open on this backend instance, and that the last layer end is the model's layer count —
    /// which it may know only once the load's metadata is read, and then refuses at plan time,
    /// poisoning the load as ADR-0012 allows. A refused span has no effect. Chunks are still
    /// written once, to the loading handle; the backend routes each source to the stage that holds
    /// it.
    ///
    /// `get_stage_ledger` answers stage `stage`'s placement ledger of the sealed model a seat
    /// context names, held to the rules `get_placement_ledger` holds a ledger to. A stage at or
    /// past the model's stage count is `INVALID`; a model loaded without a span has one stage, and
    /// its stage zero is the whole model's ledger. The model is named by a seat context rather
    /// than a bare model handle so the host and the backend authenticate the caller exactly as
    /// they do for `get_placement_ledger`.
    ///
    /// `plan_stage_working_set` (ABI 56, under `stage-working-set`) answers, before any load, one working set a stage of
    /// the span `stages` describes (the rules `span_model` holds a span to), each under the plan as
    /// `plan_working_set_bytes` answers a whole model's, its parts ABI 51's, a pipeline seam's slots counted in the
    /// receiving stage's `exchange_bytes`; the destination holds exactly one a stage. Since ABI 57 it is asked beside the
    /// model's manifest as `plan_working_set_bytes` is (an [`ArtifactRepr`] after the shape, `ArtifactRepr::NULL` to price
    /// from the shape alone), and since ABI 58 beside its resident metadata too (a second [`ArtifactRepr`] after the
    /// manifest's, as `plan_working_set_bytes` takes it).
    DeviceSpanApi, "DeviceSpanApi", FunctionGroup::DeviceSpan, {
        span_model: extern "C" fn(ModelLoadHandle, *const ModelLoadContextRepr, SliceRepr<DeviceStageRepr>) -> Status => GroupFunction::SpanModel,
        get_stage_ledger: extern "C" fn(*const SeatContextRepr, u32, *mut PlacementLedgerRepr) -> Status => GroupFunction::GetStageLedger,
        plan_stage_working_set: extern "C" fn(DeviceHandle, *const ModelShapeRepr, *const ArtifactRepr, *const ArtifactRepr, u64, u64, SliceRepr<PrecisionRoleRepr>, SliceRepr<DeviceStageRepr>, MutSliceRepr<WorkingSetRepr>) -> Status => GroupFunction::PlanStageWorkingSet,
    }
}

api_table! {
    /// **The compute-precision plan of a model (ABI 22, ADR-0050).**
    ///
    /// Present with `model-artifact-load and model-execution-state and compute-precision`; all four
    /// words are mandatory under it.
    ///
    /// A plan is a list of [`PrecisionRoleRepr`]s: a role id, preferred or required, the numeric
    /// format the role is computed in as a NumericRegistry encoding code (or `NATIVE`, the model's
    /// own arithmetic) and a small parameter vector.
    ///
    /// `get_precision_capabilities` writes one [`PrecisionCapabilityRepr`] per role this backend
    /// computes, roles strictly increasing, at most
    /// [`crate::plugin::repr::PRECISION_PLAN_MAX_ROLES`], and the count. A backend advertises only
    /// what it computes.
    ///
    /// `plan_working_set_bytes` answers ABI 14's `working_set_bytes` for a shape, seats and
    /// positions under a plan: the prompt pass the plan's `prompt-pass` names (or the backend's
    /// default for the plan) and every buffer a lossy role adds. **Since ABI 57 the model's manifest is asked beside the
    /// shape** (an [`ArtifactRepr`]: its content address and its bytes, borrowed for the call), so a backend can price what
    /// the shape does not carry (an encoder's geometry, the weights as it uploads them, `WorkingSetRepr::device_weight_bytes`);
    /// `ArtifactRepr::NULL` asks the shape alone, as before. The callee verifies the address against the bytes and refuses a
    /// mismatch `INVALID`. **Since ABI 58 the model's resident metadata is asked beside the manifest** (a second
    /// [`ArtifactRepr`], right after the manifest's: the encoded resident metadata under the address the manifest's
    /// resident-metadata section names), where the geometry the manifest does not carry lives (attention kinds, head
    /// counts, window radius, score scale, rope kind, the per-layer embedding); `ArtifactRepr::NULL` asks without it.
    /// Metadata beside no manifest, metadata whose bytes are not its address's digest and metadata the manifest's section
    /// does not name are refused `INVALID`.
    ///
    /// `set_precision_plan` requests the plan of the model the loading handle is loading, after
    /// `begin_model_load` and before the first `write_model_chunk`, at most once. The host admits
    /// the request before crossing ([`crate::plugin::repr::admit_precision_plan`]). The backend
    /// writes one answer per request into the destination of the request's length: the encoding
    /// and parameters it will compute, with a reason where they differ. A required entry it cannot
    /// compute refuses the call `UNSUPPORTED` with no effect; a preferred one is answered with what
    /// it computes instead; an unknown role is answered `NATIVE`, `REASON_UNKNOWN_ROLE`. **Since ABI 69 the answer carries
    /// the arena a seat takes under the plan** (the last argument, ADR-0013 amendment of 2026-12-02 on the graph arena after
    /// the plan): for a graph load (group 21's `begin_graph_load`), the bytes one seat's activation arena takes as the plan
    /// placed it, never zero, which is `begin_graph_load`'s `arena_bytes_per_seat` where the plan changed nothing; for any
    /// other load, zero. The host charges its account by this figure, not the begin's, and refuses an answer that breaks it
    /// ([`crate::plugin::graph::admit_planned_arena`]).
    ///
    /// `get_precision_plan` answers the effective plan of the sealed model a seat context names:
    /// one entry per role of the backend's capability rows, as everything since the load decided it.
    ComputePrecisionApi, "ComputePrecisionApi", FunctionGroup::ComputePrecision, {
        get_precision_capabilities: extern "C" fn(DeviceHandle, MutSliceRepr<PrecisionCapabilityRepr>, *mut u64) -> Status => GroupFunction::GetPrecisionCapabilities,
        plan_working_set_bytes: extern "C" fn(DeviceHandle, *const ModelShapeRepr, *const ArtifactRepr, *const ArtifactRepr, u64, u64, SliceRepr<PrecisionRoleRepr>, *mut WorkingSetRepr) -> Status => GroupFunction::PlanWorkingSetBytes,
        set_precision_plan: extern "C" fn(ModelLoadHandle, *const ModelLoadContextRepr, SliceRepr<PrecisionRoleRepr>, MutSliceRepr<PrecisionRoleRepr>, *mut u64) -> Status => GroupFunction::SetPrecisionPlan,
        get_precision_plan: extern "C" fn(*const SeatContextRepr, MutSliceRepr<PrecisionRoleRepr>, *mut u64) -> Status => GroupFunction::GetPrecisionPlan,
    }
}

api_table! {
    /// **One model as a tensor-parallel group of devices of one backend instance (ABI 23, ADR-0013
    /// amendment of 2026-10-22).**
    ///
    /// Present with `model-artifact-load and model-execution-state and device-span and
    /// tensor-span`; all three words are mandatory under it.
    ///
    /// `span_tensor` declares that the model the loading handle is loading runs as a tensor group of
    /// the [`TensorRankRepr`]s it names, in rank order: every rank runs every layer and holds its
    /// shards of the split tensors and every replicated tensor, and rank zero answers the rows. It is
    /// called after `begin_model_load` and before the first `write_model_chunk`, at most once, and
    /// never beside group 23's `span_model`: a load is split by layers or run as a group, not both.
    /// The host admits the list before crossing ([`crate::plugin::repr::admit_tensor_span`]): two to
    /// eight ranks, reserved words zero, no device named twice. The backend checks that rank zero's
    /// device is the loading device, that every device is open on this backend instance and that its
    /// engines run the model as a group of this size — refusing by name a group they do not run, at
    /// the call or, once the load's metadata is read, at plan time, poisoning the load as ADR-0012
    /// allows. A refused span has no effect. Chunks are still written once, to the loading handle.
    /// Group 23's `get_stage_ledger` answers rank `r`'s ledger as stage `r`.
    ///
    /// `get_tensor_placement` answers, before any load, what every rank of a group of
    /// `query.ranks` cards holds of a model of `shape` whose manifest `manifest` names, beside the
    /// resident metadata that manifest's section names (ABI 83, [`ArtifactRepr::NULL`] for none, held
    /// as the working-set words hold it, ABI 58): one
    /// [`TensorPlacementRepr`] a rank, in rank order, and the count. Beside an empty plan the
    /// working set is ABI 14's at the query's pass; beside a nonempty one it is ABI 22's under the
    /// plan, and the query's pass is zero (a backend without group 24 refuses a plan `UNSUPPORTED`).
    /// A group whose model its engines cannot split is refused by name, `UNSUPPORTED`.
    ///
    /// `get_tensor_links` answers the links between the ranks of the sealed model a seat context
    /// names — one a pair, `(0, 1), (0, 2), .., (n − 2, n − 1)` — as the backend's load measured
    /// them, and the count: nothing for a model that is not a tensor group.
    TensorSpanApi, "TensorSpanApi", FunctionGroup::TensorSpan, {
        span_tensor: extern "C" fn(ModelLoadHandle, *const ModelLoadContextRepr, SliceRepr<TensorRankRepr>) -> Status => GroupFunction::SpanTensor,
        get_tensor_placement: extern "C" fn(DeviceHandle, *const ModelShapeRepr, *const ArtifactRepr, *const ArtifactRepr, *const TensorPlacementQueryRepr, SliceRepr<PrecisionRoleRepr>, MutSliceRepr<TensorPlacementRepr>, *mut u64) -> Status => GroupFunction::GetTensorPlacement,
        get_tensor_links: extern "C" fn(*const SeatContextRepr, MutSliceRepr<TensorLinkRepr>, *mut u64) -> Status => GroupFunction::GetTensorLinks,
    }
}

api_table! {
    /// **What a sealed model is composed as (ABI 24, the ADR-0013 amendment of 2026-10-22 on the
    /// tensor composition).**
    ///
    /// Present with `model-artifact-load and model-execution-state and device-span and
    /// tensor-span and tensor-composition`; its one word is mandatory under it.
    ///
    /// `get_tensor_composition` answers, for the sealed model a seat context names, the facts of
    /// its composition that decide its arithmetic ([`TensorCompositionRepr`]): the tensor
    /// group's size (one for a model that is no group: one card, or a span of layer stages), its
    /// attention layout and grid, its sum rule, the canonical depth of its MXFP4 contractions, the
    /// exchange algorithm each pass class runs as the load's startup measurement chose it, and the
    /// precision its partials cross in. An answer
    /// [`crate::plugin::repr::TensorCompositionRepr::admit`] refuses fences. The host records
    /// the composition with the model's pinned versions, so a result or a cache keyed by them never
    /// mixes two compositions of one model.
    TensorCompositionApi, "TensorCompositionApi", FunctionGroup::TensorComposition, {
        get_tensor_composition: extern "C" fn(*const SeatContextRepr, *mut TensorCompositionRepr) -> Status => GroupFunction::GetTensorComposition,
    }
}

api_table! {
    /// **One member of a tensor-parallel group composed across plugin instances (ABI 25, ADR-0049
    /// slice S24-13).**
    ///
    /// Present with `model-artifact-load and model-execution-state and device-span and
    /// tensor-span and tensor-composition and tensor-exchange`; its one word is mandatory under it.
    ///
    /// `join_tensor_group` declares that the model the loading handle is loading is one member of a
    /// tensor group of `member.ranks` cards ([`TensorMemberRepr`]): ranks `member.first_rank ..
    /// member.first_rank + n` are the `n` [`TensorRankRepr`]s it lists, in list order, and every
    /// other rank runs in another plugin instance — another process, and by the same wire another
    /// machine — reached through the exchange link the host names (ABI 25: the host's local relay
    /// socket, the member proving a one-time key). It is called after `begin_model_load` and before
    /// the first `write_model_chunk`, at most once, and in place of `span_tensor` and `span_model`:
    /// a load joins a group, runs a group of its own devices or is split by layers, never two of
    /// them. The host admits the member and its list before crossing
    /// ([`crate::plugin::repr::admit_tensor_member`]): one to thirty-one listed devices of a group
    /// of two to thirty-two, the member's ranks inside it, reserved words zero, the one link kind,
    /// a bounded join timeout, a key that is not all zero, an absolute relay path, no device named
    /// twice. The backend checks that the first listed device is the loading device, that every
    /// device is open on this backend instance and that its engines run the model as a group of
    /// this size, refusing by name what they do not run. A refused join has no effect. The member
    /// meets the other members at the seal, through the link, within the join timeout. Once sealed
    /// the model answers group 26's composition as the whole group's, group 23's `get_stage_ledger`
    /// its local ranks as stages `0 .. n`, and group 25's `get_tensor_links` every pair of the
    /// group, a pair with a remote rank on the remote road.
    TensorExchangeApi, "TensorExchangeApi", FunctionGroup::TensorExchange, {
        join_tensor_group: extern "C" fn(ModelLoadHandle, *const ModelLoadContextRepr, *const TensorMemberRepr, SliceRepr<TensorRankRepr>) -> Status => GroupFunction::JoinTensorGroup,
    }
}

api_table! {
    /// **Prefix blocks shared between seats (ABI 26, ADR-0052).**
    ///
    /// Present with `model-artifact-load and model-execution-state and cache-sharing`; its first four
    /// words are mandatory under it, `spill_prefix` under `prefix-spill` too. Every word carries one [`PrefixShareRepr`], admitted by
    /// [`PrefixShareRepr::admit`] on both sides before the call.
    ///
    /// - `publish_prefix` freezes the first `positions` positions of the seat `slot` — a positive
    ///   whole number of the backend's blocks, every one held by the seat — as the handle the host
    ///   names, owned by `owner_tenant`/`owner_context` under `scope`. Answers 1 published, or 0
    ///   when this backend does not share that seat's prefix (an engine without sharing, a spanned
    ///   model, a seat holding fewer, a count that is not whole blocks, a full handle table): a miss
    ///   with no effect. A handle already live is refused `INVALID`.
    /// - `attach_prefix` maps the first `positions` positions of the handle into the seat `slot`,
    ///   which must hold nothing (`INVALID` otherwise); the seat then stands at `positions` and its
    ///   first write lands in a fresh block. Answers the positions attached, or 0 for a handle this
    ///   backend does not hold **or one whose scope does not admit the owner fields** — one answer,
    ///   so a foreign attach learns nothing an absent one would not.
    /// - `drop_prefix` gives the handle's reference back; a block is freed with its last holder.
    ///   Answers 1 when the handle was held. `positions` must be zero.
    /// - `get_prefix_holding` answers how many blocks the handle and the seat are each the last
    ///   holder of ([`PrefixHoldingRepr`]): what a drop and a cut to nothing would free. A read;
    ///   `positions` must be zero.
    /// - `spill_prefix` (ABI 59, mandatory under `prefix-spill`, null without it) asks the backend to move up to `blocks`
    ///   of the handle's blocks that no seat maps, oldest first, into the model's host key/value store, and answers in
    ///   `moved` the blocks it **planned**: the move is asynchronous, and the blocks leave the card when a later word of the
    ///   model settles it, the freed room showing in the placement and seat-capacity figures as it lands. A `drop_prefix`
    ///   while it is in flight voids the dropped blocks' moves. Fewer, or zero, when the store is full, the handle is held
    ///   by a move or no block of it is unmapped; zero where the model has no store; **zero, `OK`, for a foreign or absent
    ///   handle**, as `attach_prefix` answers. The handle stays the same handle: an attach maps its store blocks in place
    ///   and an export images them. `positions` must be zero; zero `blocks` is answered zero by the host before the
    ///   backend, and an answer past `blocks` fences.
    CacheSharingApi, "CacheSharingApi", FunctionGroup::CacheSharing, {
        publish_prefix: extern "C" fn(*const PrefixShareRepr, *mut u32) -> Status => GroupFunction::PublishPrefix,
        attach_prefix: extern "C" fn(*const PrefixShareRepr, *mut u64) -> Status => GroupFunction::AttachPrefix,
        drop_prefix: extern "C" fn(*const PrefixShareRepr, *mut u32) -> Status => GroupFunction::DropPrefix,
        get_prefix_holding: extern "C" fn(*const PrefixShareRepr, *mut PrefixHoldingRepr) -> Status => GroupFunction::GetPrefixHolding,
        spill_prefix: extern "C" fn(*const PrefixShareRepr, u64, *mut u64) -> Status => GroupFunction::SpillPrefix,
    }
}

api_table! {
    /// **Recurrent-state snapshots for the prefix cache (ABI 27, ADR-0053).**
    ///
    /// Present with `model-artifact-load and model-execution-state and cache-sharing and
    /// recurrent-snapshots`; both words are mandatory under it. Each names a seat context, acts on
    /// its workspace, and the backend ignores which of its seats is named, as group 16's do.
    ///
    /// Where the group is declared, group 28's words on a seat that folds a recurrence carry one
    /// snapshot page with each handle: the seat's recurrent state and convolution window at exactly
    /// the handle's positions, so an attached seat stands there with its state folded there.
    ///
    /// * `set_snapshot_budget` sets the host bytes the workspace's snapshot store may hold. Zero
    ///   switches it off, so every publication from a seat that cannot rewind is a miss. A backend
    ///   refuses it `BUSY` while any snapshot is held: the host owns the records of those handles,
    ///   and a store that dropped their pages under it would answer an attach with no state.
    /// * `get_snapshot_store` answers the store's shape ([`SnapshotStoreRepr`]): what one page
    ///   costs summed over every card of the model, how many the budget holds, how many live
    ///   handles hold now, the grid a seat is snapshotted on and where the pages reside. A read.
    ///
    /// Descriptive or configuration only: no token crosses and nothing is granted.
    RecurrentSnapshotsApi, "RecurrentSnapshotsApi", FunctionGroup::RecurrentSnapshots, {
        set_snapshot_budget: extern "C" fn(*const SeatContextRepr, u64) -> Status => GroupFunction::SetSnapshotBudget,
        get_snapshot_store: extern "C" fn(*const SeatContextRepr, *mut SnapshotStoreRepr) -> Status => GroupFunction::GetSnapshotStore,
    }
}

api_table! {
    /// **A prefix handle's transfer image out of and into the backend (ABI 28, ADR-0054).**
    ///
    /// Present with `model-artifact-load and model-execution-state and cache-sharing and
    /// prefix-transfer`; both words are mandatory under it. Each names a
    /// [`PrefixTransferRepr`]: a group 28 share, where this call's window starts in the image
    /// (`offset`) and the whole image's length (`image_bytes`). Both sides admit it by
    /// [`PrefixTransferRepr::admit`] and hold the window to the image before the call. An image
    /// is the backend's own bytes — the handle's key/value blocks and, for a model that folds a
    /// recurrence, the snapshot group 29 keeps with it — opaque to the host, which only stores it
    /// and gives it back to the same model.
    ///
    /// * `export_prefix`, **query** (`image_bytes == 0`, `offset == 0`): the destination is empty
    ///   (the host refuses a non-empty one `INVALID` before the call). Where the handle is held,
    ///   its scope admits the owner fields, `share.positions` equals the handle's positions and the
    ///   backend transfers this model's prefixes, the backend stages the handle's whole image and
    ///   answers its length; otherwise it answers 0, a miss with no effect. One staged image per
    ///   workspace: a new query replaces it.
    /// * `export_prefix`, **read** (`image_bytes > 0`): `offset + destination.len() <=
    ///   image_bytes` (the host refuses otherwise). The backend copies that window of the staged
    ///   image and answers `image_bytes`, or answers 0 when it holds no staged image of that handle
    ///   and length (the staging was replaced or the handle dropped). The staging is released after
    ///   the window that reaches `image_bytes`. An `OK` read answering neither 0 nor `image_bytes`
    ///   breaks a bound.
    /// * `import_prefix`: windows in order, `source` never empty and `offset + source.len() <=
    ///   image_bytes` (the host refuses otherwise). `offset == 0` begins a new image for seat
    ///   `share.slot`, replacing a pending one; a later window's offset must equal the bytes
    ///   received so far of the pending image of the same slot, `image_bytes` and positions, or
    ///   the backend refuses it `INVALID`. Every window but the one reaching `image_bytes` answers
    ///   0. The completing window: the seat must hold nothing (`INVALID` otherwise); an image that
    ///   is not this model's image for `positions` is a miss (0, no effect); otherwise the backend
    ///   maps the seat's blocks, writes the image's key/value bytes and recurrent state, and the
    ///   seat stands at `positions` as after an attach — its blocks its own, not frozen — and the
    ///   word answers `positions`. An `OK` completing window answering neither 0 nor `positions`,
    ///   or a non-completing window answering anything but 0, breaks a bound.
    ///
    /// A bound broken fences the in-process adapter and retires a bridge client. The window a host
    /// uses is [`crate::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES`], below the worker bridge's
    /// payload cap, so an image larger than one frame crosses a worker in pieces. No authority
    /// crosses: an imported image grants the seat nothing a prefill would not.
    PrefixTransferApi, "PrefixTransferApi", FunctionGroup::PrefixTransfer, {
        export_prefix: extern "C" fn(*const PrefixTransferRepr, MutSliceRepr<u8>, *mut u64) -> Status => GroupFunction::ExportPrefix,
        import_prefix: extern "C" fn(*const PrefixTransferRepr, SliceRepr<u8>, *mut u64) -> Status => GroupFunction::ImportPrefix,
    }
}

api_table! {
    /// **Prompt chunks of several seats in one call (ABI 30, ADR-0058).**
    ///
    /// Present with `model-artifact-load and model-execution-state and batched-prefill`; the word
    /// is mandatory under it.
    ///
    /// `prefill_rows` is batched as `verify_rows` is: the context names the model and workspace and
    /// every [`PrefillChunkRepr`] names its own seat, at most once, one to
    /// [`crate::plugin::repr::BATCHED_PREFILL_MAX_CHUNKS`] of them. A chunk carries one to
    /// [`crate::plugin::repr::BATCHED_PREFILL_MAX_CHUNK_TOKENS`] tokens for a seat that holds
    /// exactly `first_position` positions and is not verify-pending, with `first_position + len`
    /// inside the seat's reservation; the call carries at most
    /// [`crate::plugin::repr::BATCHED_PREFILL_MAX_TOKENS`] tokens in all. Both sides admit the call
    /// with [`crate::plugin::repr::admit_prefill_rows`] before it crosses.
    ///
    /// **Each chunk is the ordinary prefill of that chunk, bit for bit, whatever the others are**:
    /// the seat's cache and recurrent state afterwards, and the row a deciding chunk answers, are
    /// what an `execute` with the seat step payload of the same tokens at the same first position
    /// leaves and answers. How the backend runs them — packed into one dispatch, several, or one
    /// after another — is its own; a backend whose engine cuts a prompt on its own grid cuts every
    /// chunk on that grid, so a chunk's arithmetic is a function of the chunk alone. A deciding
    /// chunk of one token is an ordinary decode step.
    ///
    /// `rows` holds one destination per deciding chunk, in chunk order, each exactly one
    /// vocabulary wide; the out parameter answers how many rows were written, which on `OK` is
    /// every one of them. A refusal before any chunk runs has no effect and answers the code of
    /// its refusal. A failure after a chunk began to run answers [`Status::PARTIAL`]: it leaves the
    /// named seats where nothing can say, and the host abandons every seat the call named. A
    /// call that may have moved a seat never answers another code; one that certainly moved none
    /// answers the code of its refusal.
    ///
    /// **Complete on return**, as group 17 is: no event is minted and no token is an authorization.
    BatchedPrefillApi, "BatchedPrefillApi", FunctionGroup::BatchedPrefill, {
        prefill_rows: extern "C" fn(ExecutableHandle, *const SeatContextRepr, SliceRepr<PrefillChunkRepr>, SliceRepr<MutSliceRepr<f32>>, *mut u64) -> Status => GroupFunction::PrefillRows,
    }
}

api_table! {
    /// **A speech encoder window and the cross-attention product it leaves in a seat (ABI 31,
    /// ADR-0060).**
    ///
    /// Present with `model-artifact-load and model-execution-state and speech-window`; all three
    /// words are mandatory under it.
    ///
    /// * `encode_features` runs the model's encoder on one [`FeatureWindowRepr`] and keeps its
    ///   cross keys and values for every decoder layer on the card, in the seat. The seat must hold
    ///   no cross region and no positions (`BUSY` otherwise: the host calls `drop_cross` between
    ///   windows). On `OK` the out parameter is the cross positions written. Complete on return, as
    ///   group 17 is: no event is minted. A failure inside the encoder leaves the seat with no
    ///   region. A window's product is a function of that window's frames alone. An image window may
    ///   carry a cut budget (ABI 91, [`FeatureWindowRepr`]): it then may answer `BUSY` recorded
    ///   `a step is in flight: a-tower-pass-cut`, nothing committed, and the same window goes on.
    /// * `get_cross_region` answers [`CrossRegionRepr`]: whether the model needs a region, how
    ///   many cross positions, the bytes a seat holds for it (what placement charges) and the
    ///   feature shape the encoder takes. A model that needs none answers zeros.
    /// * `drop_cross` releases the seat's cross region; a seat holding none is untouched.
    ///
    /// The decoder is no new word: `execute`, `step_rows` and `prefill_rows` on a seat holding a
    /// region attend to it in every layer the model declares cross-attention for, and refuse
    /// `INVALID` on a seat holding none when the model needs one.
    SpeechWindowApi, "SpeechWindowApi", FunctionGroup::SpeechWindow, {
        encode_features: extern "C" fn(ExecutableHandle, *const SeatContextRepr, *const FeatureWindowRepr, *mut u64) -> Status => GroupFunction::EncodeFeatures,
        get_cross_region: extern "C" fn(*const SeatContextRepr, *mut CrossRegionRepr) -> Status => GroupFunction::GetCrossRegion,
        drop_cross: extern "C" fn(*const SeatContextRepr) -> Status => GroupFunction::DropCross,
    }
}

api_table! {
    /// **Greedy picks in place of logits rows (ABI 32, ADR-0063).**
    ///
    /// Present with `model-artifact-load and model-execution-state and greedy-rows`; both words are
    /// mandatory under it.
    ///
    /// * `step_greedy` is `step_rows` with a flag a step: `steps` as `step_rows` takes them,
    ///   `picks` one byte a step (`0` answer the row, `1` answer the pick), `rows` one destination
    ///   a step flagged `0`, in step order, each exactly one vocabulary wide, `answers` one
    ///   [`GreedyPickRepr`] a step flagged `1`, in step order, and `presence` one byte a step,
    ///   written `1` for every step answered, as `step_rows` writes it. On `OK` the out parameter
    ///   is the number of steps answered. Every seat moves and every row is, bit for bit, what
    ///   `step_rows` of the same steps moves and answers.
    /// * `prefill_greedy` is `prefill_rows` with a flag a chunk: `picks` one byte a chunk, `1`
    ///   only on a deciding chunk; `rows` one destination a deciding chunk flagged `0`, `answers`
    ///   one record a deciding chunk flagged `1`, both in chunk order. On `OK` the out parameter is
    ///   the number of deciding chunks. Every seat, row and chunk is bit for bit what
    ///   `prefill_rows` of the same chunks leaves and answers.
    /// * `verify_greedy` (ABI 33, mandatory only under predicate `greedy-verify`) is `verify_rows`
    ///   with a flag a run: `runs` as `verify_rows` takes them, `picks` one byte a run (`0` answer
    ///   the run's rows, `1` answer its picks), `rows` one destination per row of the runs flagged
    ///   `0`, in run order then token order, each exactly one vocabulary wide, `answers` one
    ///   [`GreedyPickRepr`] per row of the runs flagged `1`, in the same order. On `OK` the out
    ///   parameter is the number of rows answered, rows and picks together. Every seat moves
    ///   exactly as `verify_rows` of the same runs moves it (verify-pending; `commit_verified`
    ///   is unchanged) and every row is, bit for bit, the row `verify_rows` answers.
    ///
    /// **The pick** of an entry is the scan of the row the ordinary word would have answered
    /// ([`GreedyPickRepr::of_row`]); how it is computed is the backend's. Every rule above is
    /// admitted on both sides before anything runs ([`crate::plugin::hosting::admit_step_greedy_request`],
    /// [`crate::plugin::hosting::admit_prefill_greedy_request`]); a failure after a step ran is
    /// `step_rows`'s or `prefill_rows`'s. **Complete on return**, as group 17 is: no event is
    /// minted.
    GreedyRowsApi, "GreedyRowsApi", FunctionGroup::GreedyRows, {
        step_greedy: extern "C" fn(ExecutableHandle, *const SeatContextRepr, SliceRepr<BatchedStepRepr>, SliceRepr<u8>, SliceRepr<MutSliceRepr<f32>>, MutSliceRepr<GreedyPickRepr>, MutSliceRepr<u8>, *mut u64) -> Status => GroupFunction::StepGreedy,
        prefill_greedy: extern "C" fn(ExecutableHandle, *const SeatContextRepr, SliceRepr<PrefillChunkRepr>, SliceRepr<u8>, SliceRepr<MutSliceRepr<f32>>, MutSliceRepr<GreedyPickRepr>, *mut u64) -> Status => GroupFunction::PrefillGreedy,
        verify_greedy: extern "C" fn(ExecutableHandle, *const SeatContextRepr, SliceRepr<VerifyRunRepr>, SliceRepr<u8>, SliceRepr<MutSliceRepr<f32>>, MutSliceRepr<GreedyPickRepr>, *mut u64) -> Status => GroupFunction::VerifyGreedy,
    }
}

api_table! {
    /// **A voice: ids in, audio samples out (ABI 35, ADR-0013 amendment of 2026-11-01).**
    ///
    /// Present with `model-artifact-load and speech-synthesis`; both words are mandatory under it.
    /// A voice owns no seat: the words take the sealed model of group 13 and its
    /// [`ModelLoadContextRepr`], so a voice has the tenant check and the stale-generation fence of
    /// every other model word.
    ///
    /// * `get_voice` answers [`VoiceInfoRepr`]: the sample rate, the id alphabet, the longest
    ///   request, the duration clamp in frames, the hop, the in-flight count, the working set one
    ///   request needs, and the scales' defaults and range.
    /// * `synthesize` runs one [`SynthesisRequestRepr`] and writes the mono samples into the
    ///   caller-owned destination; the out parameter is the count written, never above the
    ///   destination or above `ids x max_frames_per_id x hop`. Complete on return, as group 17 is:
    ///   no event is minted. A destination below that bound for the request is refused before any
    ///   work.
    SpeechSynthesisApi, "SpeechSynthesisApi", FunctionGroup::SpeechSynthesis, {
        get_voice: extern "C" fn(ModelHandle, *const ModelLoadContextRepr, *mut VoiceInfoRepr) -> Status => GroupFunction::GetVoice,
        synthesize: extern "C" fn(ModelHandle, *const ModelLoadContextRepr, *const SynthesisRequestRepr, MutSliceRepr<f32>, *mut u64) -> Status => GroupFunction::Synthesize,
    }
}

api_table! {
    /// **Asynchronous steps: accept now, answer later (ABI 36, ADR-0064).**
    ///
    /// Present with `model-artifact-load and model-execution-state and async-step`; all four words
    /// are mandatory under it.
    ///
    /// * `enqueue_step_rows` and `enqueue_encode_features` accept the arguments of
    ///   `step_rows` and `encode_features` (without their destinations) under a host-chosen
    ///   `ticket` and return at once. Every input is copied; a live ticket is refused `INVALID`
    ///   before any effect; a seat with a live ticket is `BUSY`.
    /// * `poll_step` answers [`StepStateRepr`]: `PENDING`, `DONE` or `FAILED(code)`. It never
    ///   retires the ticket.
    /// * `collect_step` waits for the ticket, writes its rows and presence bytes exactly as
    ///   `step_rows` would (for an encode ticket the out parameter is the cross positions), and
    ///   retires the ticket. A failed ticket answers the synchronous word's refusal.
    AsyncStepApi, "AsyncStepApi", FunctionGroup::AsyncStep, {
        enqueue_step_rows: extern "C" fn(ExecutableHandle, *const SeatContextRepr, SliceRepr<BatchedStepRepr>, u64) -> Status => GroupFunction::EnqueueStepRows,
        enqueue_encode_features: extern "C" fn(ExecutableHandle, *const SeatContextRepr, *const FeatureWindowRepr, u64) -> Status => GroupFunction::EnqueueEncodeFeatures,
        poll_step: extern "C" fn(ExecutableHandle, u64, *mut StepStateRepr) -> Status => GroupFunction::PollStep,
        collect_step: extern "C" fn(ExecutableHandle, u64, SliceRepr<MutSliceRepr<f32>>, MutSliceRepr<u8>, *mut u64) -> Status => GroupFunction::CollectStep,
    }
}

api_table! {
    /// **A vision tower lent to a text model (ABI 38, ADR-0013 amendment of 2026-11-01 on tower
    /// attachment, ADR-0065).**
    ///
    /// Present with `model-artifact-load and model-execution-state and speech-window and
    /// tower-attachment`; the one word is mandatory under it.
    ///
    /// `attach_tower` associates the tower model its second context names with the text model its
    /// first names (both `slot == 0`, two distinct models), exactly as `attach_drafter` does: slot
    /// `s` of the text model's workspace reads, in place, the image rows `encode_features` left in
    /// slot `s` of the tower's. A tower context whose model handle is null detaches. Refused
    /// `INVALID` with no effect when the second model is not a tower (`tower-not-a-tower`), the
    /// first takes no image rows (`text-without-images`), the row width or type differ from the
    /// text model's hidden width and activation type (`tower-mismatch`), the tower has fewer slots
    /// (`tower-seats`), the two belong to different plugin instances (`tower-other-backend`), or a
    /// text seat holds positions or a tower seat holds a region (`attach-busy`).
    ///
    /// **Complete on return**, as group 20 is: no event is minted.
    TowerAttachmentApi, "TowerAttachmentApi", FunctionGroup::TowerAttachment, {
        attach_tower: extern "C" fn(*const SeatContextRepr, *const SeatContextRepr) -> Status => GroupFunction::AttachTower,
    }
}

api_table! {
    /// **One weights span shared by several loads of one graph file (ABI 39, ADR-0013 amendment of
    /// 2026-11-01 on shared graph weights).**
    ///
    /// Present with `tensor-graph and shared-graph-weights`; the one word is mandatory under it.
    ///
    /// `share_graph_weights` is called between `begin_graph_load` and the first `write_model_chunk`,
    /// on a load that has written nothing. `from` is a sealed graph model of the same plugin
    /// instance and device incarnation. On `OK` the load holds a reference on the span of `from`
    /// instead of an allocation of its own and every leaf of its ledger is verified; a chunk the
    /// host writes anyway is verified against its hash and not written. Refused `INVALID` with no
    /// effect when the span root hash of the load's manifest is not that of `from`
    /// (`weights-differ`), `from` is not a graph model (`weights-not-graph`), the two are on
    /// another device incarnation (`weights-other-device`), a chunk was already written
    /// (`weights-after-write`) or the span is empty (`weights-empty`). The span is reference
    /// counted and released with its last holder, in any order; the class ledger charges it once.
    ///
    /// **Complete on return**: no event is minted.
    SharedGraphWeightsApi, "SharedGraphWeightsApi", FunctionGroup::SharedGraphWeights, {
        share_graph_weights: extern "C" fn(ModelLoadHandle, ModelHandle, *const ModelLoadContextRepr) -> Status => GroupFunction::ShareGraphWeights,
    }
}

api_table! {
    /// **Seats taken from the workspace's pools on demand (ABI 41, ADR-0013 amendment of
    /// 2026-11-03 on the seat lifecycle, ADR-0067 step 3).**
    ///
    /// Present with `model-artifact-load and model-execution-state and seat-lifecycle`; all three
    /// words are mandatory under it. Each names a seat context; `acquire_seat` and
    /// `get_seat_supply` act on the context's workspace and require its `slot` to be zero (no
    /// seat is named yet), `retire_seat` names the seat to give back.
    ///
    /// Where the group is declared the workspace allocates nothing per seat id until
    /// `acquire_seat`: the policy's `seats` is the upper bound of the id range, not a reservation.
    /// A plugin that does not declare it provisions every seat at load, as before.
    ///
    /// * `acquire_seat` takes the lowest free seat id and its per-sequence resources (block-table
    ///   row, step metadata, recurrent state pages on a model that folds a recurrence, a drafter
    ///   ring where the plugin keeps one) and answers [`SeatAcquireRepr`]: the id, or `OK` with the
    ///   code of the pool that could not give and **nothing taken**. A plain `BUSY` is a refusal
    ///   with nothing to say. A state page is zeroed before it is handed out again.
    /// * `retire_seat` gives all of it back. Refused `BUSY` with no effect while the seat holds
    ///   blocks, a park, a prefix attachment or a pending verify (the order of groups 15, 16 and 28
    ///   is unchanged: the host ends those first), `INVALID` for a seat never acquired or already
    ///   retired. It is not group 15's `release_seat`, which ends a request on a seat that stays; and `get_seat_supply` is not group 15's `get_seat_capacity`, which answers one existing seat's figures.
    /// * `get_seat_supply` answers [`SeatSupplyRepr`]: how many more seats `acquire_seat` could
    ///   take now, the bound of the id range and the bytes one seat costs. Advisory, never
    ///   authority; a read.
    ///
    /// **Complete on return**: no event is minted.
    SeatLifecycleApi, "SeatLifecycleApi", FunctionGroup::SeatLifecycle, {
        acquire_seat: extern "C" fn(*const SeatContextRepr, *mut SeatAcquireRepr) -> Status => GroupFunction::AcquireSeat,
        retire_seat: extern "C" fn(*const SeatContextRepr) -> Status => GroupFunction::RetireSeat,
        get_seat_supply: extern "C" fn(*const SeatContextRepr, *mut SeatSupplyRepr) -> Status => GroupFunction::GetSeatSupply,
        pin_seat: extern "C" fn(*const SeatContextRepr, u32) -> Status => GroupFunction::PinSeat,
        spill_seat: extern "C" fn(*const SeatContextRepr, u64, *mut u64) -> Status => GroupFunction::SpillSeat,
    }
}

api_table! {
    /// **Why the last refusal on a device happened (ABI 42, ADR-0013 amendment of 2026-11-04 on
    /// the refusal reason).**
    ///
    /// Present with `refusal-reason`; the one word is mandatory under it.
    ///
    /// * `get_refusal_reason` answers a [`RefusalReasonRepr`] for the device handle: the closed code
    ///   and the bounded UTF-8 detail of the **last** load, open or execution the device refused
    ///   (code [`RefusalReasonRepr::NONE`] when nothing was refused since the device opened). One
    ///   record per device, overwritten by the next refusal, held in a fixed buffer, so recording it
    ///   allocates nothing on the refusal path. A read: no event is minted, and asking changes
    ///   nothing.
    ///
    /// The status of the refused word is unchanged and stays authoritative; the record only says
    /// which rule refused. A host without the group, or a backend that does not declare it, still
    /// reports the bare status.
    RefusalReasonApi, "RefusalReasonApi", FunctionGroup::RefusalReason, {
        get_refusal_reason: extern "C" fn(DeviceHandle, *mut RefusalReasonRepr) -> Status => GroupFunction::GetRefusalReason,
    }
}

api_table! {
    /// **Several voice requests in one call (ABI 43, ADR-0013 amendment of 2026-11-04 on the speech
    /// batch).**
    ///
    /// Present with `model-artifact-load and speech-synthesis and speech-batch`; the one word is
    /// mandatory under it.
    ///
    /// * `synthesize_rows` takes a loaded voice's model handle and load context, `n` requests
    ///   (`1 <= n <=` [`crate::plugin::repr::SYNTHESIS_ROWS_MAX`]), `n` caller-owned destinations
    ///   and `n` answers. Row `i` is request `i` into destination `i`, answered in answer `i`
    ///   (the samples written and the status the single `synthesize` would have answered). Every
    ///   row is bit for bit what `synthesize` answers for it alone, whatever the other rows are,
    ///   its position and the participants the backend gave the call. A row's refusal is the
    ///   row's: its answer carries the status, the other rows run. The call is refused whole only
    ///   for its own shape (handle, context, `n`, the three arrays, overlap).
    ///
    /// **Complete on return**: no event is minted. A plugin that does not declare the group keeps
    /// the single word and the host calls that.
    SpeechBatchApi, "SpeechBatchApi", FunctionGroup::SpeechBatch, {
        synthesize_rows: extern "C" fn(ModelHandle, *const ModelLoadContextRepr, SliceRepr<SynthesisRequestRepr>, SliceRepr<MutSliceRepr<f32>>, MutSliceRepr<SynthesisAnswerRepr>) -> Status => GroupFunction::SynthesizeRows,
    }
}

api_table! {
    /// **Chained greedy steps (ABI 44, ADR-0013 amendment of 2026-11-06).**
    ///
    /// Present with `model-artifact-load and model-execution-state and async-step and
    /// greedy-rows and chained-greedy`; the two greedy words are mandatory under it.
    ///
    /// * `enqueue_step_greedy` accepts steps of one or two rounds of greedy decode: every step is
    ///   answered as a pick, and a step may take its input token from the pick the same seat's
    ///   previous step wrote on the device (`PREVIOUS_PICK`), so a seat may hold two live tickets.
    /// * `collect_step_greedy` waits for a ticket and writes one [`GreedyPickRepr`] per step, in
    ///   step order, and retires the ticket. `poll_step` (group 35) polls either word's ticket.
    ///
    /// **ABI 70 appends two words, mandatory under `chained-sampled`** (and null without it; ADR-0013
    /// amendment of 2026-12-04):
    ///
    /// * `enqueue_step_picks` is `enqueue_step_greedy` with a kind and a parameter record a step:
    ///   `kinds` one byte a step (`1` the greedy pick, `2` the sampled pick), `params` one
    ///   [`SamplingParamsRepr`] a step, all zero beside kind `1` and, beside kind `2`, admitted
    ///   against the vocabulary, its `position` the draw's counter as `step_sampled`'s is (the host's,
    ///   not the step's position). A `PREVIOUS_PICK` step reads the pick
    ///   its seat's previous chained step wrote, of either kind and either word; a seat holds two
    ///   live chained tickets of either word, as before.
    /// * `collect_step_picks` waits for a ticket of that word and writes one [`GreedyPickRepr`] a
    ///   step of kind `1` into `greedy` and one [`SampledPickRepr`] a step of kind `2` into
    ///   `sampled`, each in step order, and retires the ticket. Each pick is bit for bit
    ///   `step_sampled`'s for the same steps ([`SampledPickRepr::of_row`] under the step's own
    ///   parameters), so a chained sampled text is the unchained one at the same seed. `poll_step`
    ///   polls these tickets too; a ticket of one collect word is `INVALID` to the other and stays
    ///   live.
    /// * **A model whose engine draws no chained sampled pick** answers a round with a sampled step
    ///   `BUSY` with no effect and writes the group 39 record [`super::repr::CHAINED_PICKS_ABSENT`]
    ///   (`OTHER`, that whole sentence); the host reads it and asks that model no more, so the
    ///   predicate is the device's and the answer the model's.
    ChainedGreedyApi, "ChainedGreedyApi", FunctionGroup::ChainedGreedy, {
        enqueue_step_greedy: extern "C" fn(ExecutableHandle, *const SeatContextRepr, SliceRepr<ChainedStepRepr>, u64) -> Status => GroupFunction::EnqueueStepGreedy,
        collect_step_greedy: extern "C" fn(ExecutableHandle, u64, MutSliceRepr<GreedyPickRepr>, *mut u64) -> Status => GroupFunction::CollectStepGreedy,
        enqueue_step_picks: extern "C" fn(ExecutableHandle, *const SeatContextRepr, SliceRepr<ChainedStepRepr>, SliceRepr<u8>, SliceRepr<SamplingParamsRepr>, u64) -> Status => GroupFunction::EnqueueStepPicks,
        collect_step_picks: extern "C" fn(ExecutableHandle, u64, MutSliceRepr<GreedyPickRepr>, MutSliceRepr<SampledPickRepr>, *mut u64) -> Status => GroupFunction::CollectStepPicks,
    }
}

api_table! {
    /// **Sampled picks in place of logits rows (ABI 45, ADR-0013 amendment of 2026-11-10).**
    ///
    /// Present with `model-artifact-load and model-execution-state and greedy-rows and
    /// greedy-verify and sampled-rows`; both words are mandatory under it.
    ///
    /// * `step_sampled` is `step_rows` with a kind a step: `steps` as `step_rows` takes them,
    ///   `kinds` one byte a step (`0` answer the row, `1` answer the greedy pick, `2` answer the
    ///   sampled pick), `params` one [`SamplingParamsRepr`] a step (all zero beside kinds `0` and
    ///   `1`, admitted against the vocabulary beside kind `2`), `rows` one destination a step of
    ///   kind `0`, in step order, each exactly one vocabulary wide, `greedy` one
    ///   [`GreedyPickRepr`] a step of kind `1`, `sampled` one [`SampledPickRepr`] a step of kind
    ///   `2`, both in step order, and `presence` one byte a step, written as `step_rows` writes
    ///   it. On `OK` the out parameter is the number of steps answered. Every seat moves and every
    ///   row is, bit for bit, what `step_rows` of the same steps moves and answers.
    /// * `verify_sampled` is `verify_rows` with a kind a run: `runs` as `verify_rows` takes them,
    ///   `kinds` and `params` one a run, `rows` one destination per row of the runs of kind `0`,
    ///   `greedy` one record per row of the runs of kind `1`, `sampled` one record per row of the
    ///   runs of kind `2`, each in run order then token order. On `OK` the out parameter is the
    ///   number of rows answered, of every kind together. Every seat moves exactly as
    ///   `verify_rows` of the same runs moves it (verify-pending; `commit_verified` is unchanged).
    ///
    /// **The picks** of an entry are the definitions applied to the row the ordinary word would
    /// have answered: [`GreedyPickRepr::of_row`] for kind `1` and [`SampledPickRepr::of_row`] under
    /// the entry's parameters moved to the row ([`SamplingParamsRepr::at_row`], row `r` of a verify
    /// run at `r`, a step at zero) for kind `2`; how they are computed is the backend's. Every rule
    /// above is admitted on both sides before anything runs
    /// ([`crate::plugin::hosting::admit_step_sampled_request`],
    /// [`crate::plugin::hosting::admit_verify_sampled_request`]). **Complete on return**, as group
    /// 33 is: no event is minted.
    ///
    /// **ABI 46 appends two words, mandatory under `speculative-sampling`** (and null without it):
    ///
    /// * `verify_speculative` is `verify_sampled` with a fourth kind: a run of kind `3` hands one
    ///   [`DraftProposalRepr`] for each of its tokens after the first, in run order, and answers one
    ///   [`SpeculativePickRepr`] a row into `speculative` — row `r` before the last judging the
    ///   run's token `r + 1` by its proposal ([`SpeculativePickRepr::of_row`], rejection sampling
    ///   against the row under the parameters of row `r`), the last row the plain draw. The out
    ///   parameter counts the rows of every kind; every seat moves as `verify_rows` moves it.
    /// * `draft_sampled` is group 22's `draft` with a draw: the drafter's proposals for the seat
    ///   after `last_token`, each one a [`DraftProposalRepr`] whose token is drawn from its
    ///   candidates under `*params` moved to its row ([`DraftProposalRepr::drawn`]), and the next
    ///   proposal drafted after that token. The out parameter is the number of records written.
    SampledRowsApi, "SampledRowsApi", FunctionGroup::SampledRows, {
        step_sampled: extern "C" fn(ExecutableHandle, *const SeatContextRepr, SliceRepr<BatchedStepRepr>, SliceRepr<u8>, SliceRepr<SamplingParamsRepr>, SliceRepr<MutSliceRepr<f32>>, MutSliceRepr<GreedyPickRepr>, MutSliceRepr<SampledPickRepr>, MutSliceRepr<u8>, *mut u64) -> Status => GroupFunction::StepSampled,
        verify_sampled: extern "C" fn(ExecutableHandle, *const SeatContextRepr, SliceRepr<VerifyRunRepr>, SliceRepr<u8>, SliceRepr<SamplingParamsRepr>, SliceRepr<MutSliceRepr<f32>>, MutSliceRepr<GreedyPickRepr>, MutSliceRepr<SampledPickRepr>, *mut u64) -> Status => GroupFunction::VerifySampled,
        verify_speculative: extern "C" fn(ExecutableHandle, *const SeatContextRepr, SliceRepr<VerifyRunRepr>, SliceRepr<u8>, SliceRepr<SamplingParamsRepr>, SliceRepr<DraftProposalRepr>, SliceRepr<MutSliceRepr<f32>>, MutSliceRepr<GreedyPickRepr>, MutSliceRepr<SampledPickRepr>, MutSliceRepr<SpeculativePickRepr>, *mut u64) -> Status => GroupFunction::VerifySpeculative,
        draft_sampled: extern "C" fn(ExecutableHandle, *const SeatContextRepr, u32, *const SamplingParamsRepr, MutSliceRepr<DraftProposalRepr>, *mut u64) -> Status => GroupFunction::DraftSampled,
    }
}

api_table! {
    /// **Seat images (ABI 49, ADR-0013 amendment of 2026-11-14 on seat images).**
    ///
    /// Present with `model-artifact-load, model-execution-state, seat-lifecycle, prefix-transfer
    /// and seat-image`; the three words are mandatory under it.
    ///
    /// An image is the backend's own bytes for the positions `[start, start + len)` of one seat:
    /// group 30's layout (a header naming the engine, the range and every card's layout; the
    /// key/value blocks with their scales; for a model that folds a recurrence, the state page at
    /// the range's end), then a drafter section a backend may leave empty. It moves in windows of
    /// [`crate::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES`].
    ///
    /// * `export_seat` with `image_bytes == 0` and an empty destination answers the image's length
    ///   (0 a miss) and stages nothing; with `image_bytes` the length, it reads the window at
    ///   `offset` straight from the seat into the destination and answers `image_bytes` (0 when
    ///   the seat no longer holds that range at that length). The seat must be acquired, not
    ///   stepping and not verify-pending; export never changes it.
    /// * `import_seat` writes the windows in order; the completing one needs an acquired seat
    ///   standing at exactly `start`, takes the blocks and state before a byte is written and
    ///   answers a [`SeatImageAnswerRepr`]: `start + len` (the seat stands there as before the
    ///   export), 0 (a miss) or 0 with the exhausted pool's code (nothing taken).
    /// * `get_seat_image_limits` answers a [`SeatImageLimitsRepr`]: the window, whether a seat
    ///   moves by range, whether a drafter section is carried, whether a window is read without a
    ///   device-wide wait, whether a host tier frees device memory, and the largest image.
    SeatImageApi, "SeatImageApi", FunctionGroup::SeatImage, {
        export_seat: extern "C" fn(*const SeatImageRepr, MutSliceRepr<u8>, *mut u64) -> Status => GroupFunction::ExportSeat,
        import_seat: extern "C" fn(*const SeatImageRepr, SliceRepr<u8>, *mut SeatImageAnswerRepr) -> Status => GroupFunction::ImportSeat,
        get_seat_image_limits: extern "C" fn(*const SeatContextRepr, *mut SeatImageLimitsRepr) -> Status => GroupFunction::GetSeatImageLimits,
    }
}

api_table! {
    /// **Asynchronous prefix transfers (ABI 54, ADR-0013 amendment of 2026-11-17).**
    ///
    /// Present with `model-artifact-load, model-execution-state, prefix-transfer and prefix-transfer-async`; every word is
    /// mandatory under it but the two seat words, mandatory only under `seat-image`. Every word names its model by a seat
    /// context (the workspace's, `slot` zero, but the import of a prefix, whose transfer names its seat).
    ///
    /// * `register_region` registers host memory whose address and length are multiples of the limits' `alignment` and
    ///   answers its id; the backend registers it on every card of the model. `unregister_region` gives it up (`BUSY` while
    ///   a transfer uses it). The host writes no export segment, and rewrites no import segment, between enqueue and collect.
    /// * The four enqueue words move a whole image (group 30's for a handle, group 43's for a seat range) over up to
    ///   `max_segments` [`TransferSegmentRepr`]s concatenated in order, under a host-chosen ticket. A handle being exported
    ///   stays held (`drop_prefix` is `BUSY` until collect); a seat being exported is export-pending (its step, prefill,
    ///   verify and truncate words are `BUSY`), one being imported import-pending (every word naming it is `BUSY`). An
    ///   import's blocks are charged at its enqueue. A refused enqueue has no effect; a saturated copy engine is an ordinary
    ///   `BUSY`.
    /// * `poll_transfer` answers a [`TransferStateRepr`]; it, and any word of the model, may advance a transfer, with no
    ///   effect visible to any other word. `cancel_transfer` stops feeding one; it completes `FAILED` once its submitted part
    ///   drains. `collect_transfer` retires a `DONE` or `FAILED` ticket (`BUSY` while pending) and answers a
    ///   [`TransferAnswerRepr`]: `landed` 1 for a done move, 0 for a failed or cancelled one with an import's seat emptied
    ///   and an export's handle unchanged.
    /// * `get_transfer_async_limits` answers a [`TransferAsyncLimitsRepr`].
    PrefixTransferAsyncApi, "PrefixTransferAsyncApi", FunctionGroup::PrefixTransferAsync, {
        register_region: extern "C" fn(*const SeatContextRepr, MutSliceRepr<u8>, *mut u64) -> Status => GroupFunction::RegisterRegion,
        unregister_region: extern "C" fn(*const SeatContextRepr, u64) -> Status => GroupFunction::UnregisterRegion,
        enqueue_export_prefix: extern "C" fn(*const PrefixTransferRepr, SliceRepr<TransferSegmentRepr>, u64) -> Status => GroupFunction::EnqueueExportPrefix,
        enqueue_import_prefix: extern "C" fn(*const PrefixTransferRepr, SliceRepr<TransferSegmentRepr>, u64) -> Status => GroupFunction::EnqueueImportPrefix,
        enqueue_export_seat: extern "C" fn(*const SeatImageRepr, SliceRepr<TransferSegmentRepr>, u64) -> Status => GroupFunction::EnqueueExportSeat,
        enqueue_import_seat: extern "C" fn(*const SeatImageRepr, SliceRepr<TransferSegmentRepr>, u64) -> Status => GroupFunction::EnqueueImportSeat,
        poll_transfer: extern "C" fn(*const SeatContextRepr, u64, *mut TransferStateRepr) -> Status => GroupFunction::PollTransfer,
        cancel_transfer: extern "C" fn(*const SeatContextRepr, u64) -> Status => GroupFunction::CancelTransfer,
        collect_transfer: extern "C" fn(*const SeatContextRepr, u64, *mut TransferAnswerRepr) -> Status => GroupFunction::CollectTransfer,
        get_transfer_async_limits: extern "C" fn(*const SeatContextRepr, *mut TransferAsyncLimitsRepr) -> Status => GroupFunction::GetTransferAsyncLimits,
    }
}

api_table! {
    /// **Two graph calls in flight (ABI 67, ADR-0013 amendment of 2026-12-01 on graph calls in flight).**
    ///
    /// Present with `model-artifact-load`, `tensor-graph` and `tensor-graph-async` together: the words name a graph's seat.
    ///
    /// * `enqueue_graph` takes group 21's requests as `run_graph` does and answers before the device has finished: the
    ///   inputs are read before it returns, the outputs' pointers are never kept. Request `i` runs in seat `slot + i`,
    ///   `slot + n <= seats`, which holds its outputs until they are collected. The ticket is the caller's, unique among
    ///   the live ones (`INVALID` otherwise). A third call in flight on the backend, a seat a live ticket holds or an
    ///   executor another load's ticket holds is the ordinary `BUSY`, answered at once, never waited.
    /// * `poll_graph` answers whether the call is finished (`StepStateRepr`), with no wait; it never retires the ticket.
    /// * `collect_graph` waits for the device, writes the outputs into the destinations of its requests (which have no
    ///   inputs) exactly as `run_graph` would, and retires the ticket; the out parameter is the number of requests. A
    ///   failed call answers the refusal `run_graph` would have given.
    ///
    /// While a ticket of a load is live, `run_graph`, a release and an abort of that load are `BUSY` with no effect; there
    /// is no cancel word.
    TensorGraphAsyncApi, "TensorGraphAsyncApi", FunctionGroup::TensorGraphAsync, {
        enqueue_graph: extern "C" fn(*const SeatContextRepr, SliceRepr<GraphRequestRepr>, u64) -> Status => GroupFunction::EnqueueGraph,
        poll_graph: extern "C" fn(*const SeatContextRepr, u64, *mut StepStateRepr) -> Status => GroupFunction::PollGraph,
        collect_graph: extern "C" fn(*const SeatContextRepr, u64, SliceRepr<GraphRequestRepr>, *mut u64) -> Status => GroupFunction::CollectGraph,
    }
}

api_table! {
    /// **One seat's consecutive prompt chunks in one word (ABI 72, ADR-0013 amendment of 2026-12-04 on the prompt chunk
    /// run).**
    ///
    /// Present with `model-artifact-load and model-execution-state and batched-prefill and prompt-chunk-run`; the word is
    /// mandatory under it.
    ///
    /// `prefill_chunk_run` takes group 31's representation: one to
    /// [`crate::plugin::repr::BATCHED_PREFILL_MAX_CHUNKS`] [`PrefillChunkRepr`]s of **one seat**, each beginning where the
    /// one before it ends, all of one `prompt_end`, none but the last deciding and none marked a decode row, at most
    /// [`crate::plugin::repr::BATCHED_PREFILL_MAX_TOKENS`] tokens in all; `rows` holds one destination, one vocabulary
    /// wide, exactly when the last chunk decides. Both sides admit the run with
    /// [`crate::plugin::repr::admit_prefill_chunk_run`] before it crosses, and a refusal there has no effect.
    ///
    /// **Chunk `i` is, bit for bit, the `prefill_rows` call of that one chunk issued after chunks `0..i`**: a backend that
    /// cuts a prompt on its own pass grid cuts each chunk from its own first position, and joins chunks into one run of
    /// passes only where the cut is the same.
    ///
    /// **The out parameter is the number of chunks written whole**, written on every answer past admission. The run is
    /// the sequence of one-chunk calls stopped at the first one that does not answer `OK`:
    /// * `OK`: every chunk, and the deciding row;
    /// * an ordinary refusal code: chunks `0..completed` written whole and the seat standing exactly at their end; the
    ///   failing chunk and every one after it had no effect, and no row is written;
    /// * [`Status::PARTIAL`]: chunks `0..completed` written whole, the seat where nothing can say; the host abandons it.
    ///
    /// **Complete on return**, as groups 17 and 31 are: no event is minted and no ticket is taken.
    PromptChunkRunApi, "PromptChunkRunApi", FunctionGroup::PromptChunkRun, {
        prefill_chunk_run: extern "C" fn(ExecutableHandle, *const SeatContextRepr, SliceRepr<PrefillChunkRepr>, SliceRepr<MutSliceRepr<f32>>, *mut u64) -> Status => GroupFunction::PrefillChunkRun,
    }
}

api_table! {
    /// **Regions the backend lends the host (ABI 76, ADR-0013 amendment of 2026-12-08 on lent regions).**
    ///
    /// Present with `model-artifact-load, model-execution-state, prefix-transfer, prefix-transfer-async and
    /// region-lending`; the word is mandatory under it. The context names the workspace, `slot` zero, as group 44's words.
    ///
    /// `lend_region` allocates `bytes` (a nonzero multiple of group 44's `alignment`) of memory the backend owns and the
    /// system's reclaim never takes, mapped into every card of the model and into the process, and answers a
    /// [`LentRegionRepr`]: the region's id, the host address of its first byte (a multiple of the `alignment`) and its
    /// bytes, exactly those asked. The region is a group 44 region from then on, counted against
    /// `max_registered_bytes`: moves name it in their segments, and group 44's `unregister_region` gives it back, after
    /// which the backend frees the memory. **The memory stays mapped, readable and writable by the host at that address
    /// until its unregister answered `OK`**: a backend never frees a lent region on its own, a released model's
    /// included. A refusal allocates nothing.
    RegionLendingApi, "RegionLendingApi", FunctionGroup::RegionLending, {
        lend_region: extern "C" fn(*const SeatContextRepr, u64, *mut LentRegionRepr) -> Status => GroupFunction::LendRegion,
    }
}

api_table! {
    /// **The host's side rows of a step (ABI 78, ADR-0013 amendment of 2026-12-08 on step side rows).**
    ///
    /// Present with `model-artifact-load, model-execution-state, model-step-rows and step-side-rows`; the word is
    /// mandatory under it. The context names the workspace, `slot` zero.
    ///
    /// `stage_side_rows` hands the device, for every row of the **next row-carrying step word on the workspace**
    /// (`step_rows`, `step_greedy`, `step_sampled`, `prefill_rows`, `prefill_greedy`, `enqueue_step_rows`,
    /// `enqueue_step_greedy`, `prefill_chunk_run`, `verify_rows`), keyed by its slot, token and position, `heads` rows of
    /// `row_bytes` bytes ([`StepSideRowsRepr`]): a routed-stream model's n-gram table rows, gathered by the host from the
    /// model's file. A stage replaces the one before it. A step row whose key was not staged is refused (`INVALID`, no
    /// effect), and a staged row is consumed by the pass that reads it. A model whose step reads no side rows, or rows of
    /// another shape than its own, refuses the word with no effect.
    ///
    /// **ABI 79: `stage_side_rows_behind`**, present under `side-rows-behind` and null otherwise: the side rows of the
    /// chained call `ticket` (group 41) already enqueued on the workspace, whose steps read their tokens from the previous
    /// picks (`PREVIOUS_PICK`) of a model whose step reads side rows. Such a call's pass waits on the device, before the
    /// first layer that reads side rows, until this word lands them. Keyed as `stage_side_rows`, each row's token the
    /// pick the host collected for that row's source (a given step's own token); a row whose source pick was no token
    /// takes none. Admitted whole before any effect: a ticket that is not the oldest live call of the model, one already
    /// staged or one that waits for none, and a payload that misses or adds a row, are refused (`INVALID`). A call whose
    /// rows never land fails at its collect.
    StepSideRowsApi, "StepSideRowsApi", FunctionGroup::StepSideRows, {
        stage_side_rows: extern "C" fn(*const SeatContextRepr, *const StepSideRowsRepr) -> Status => GroupFunction::StageSideRows,
        stage_side_rows_behind: extern "C" fn(*const SeatContextRepr, u64, *const StepSideRowsRepr) -> Status => GroupFunction::StageSideRowsBehind,
    }
}

api_table! {
    /// **A seated speech model streamed a patch at a time (ABI 87, ADR-0013 amendment of 2026-12-17 on speech
    /// patches).**
    ///
    /// Present with `model-artifact-load, model-execution-state, seat-lifecycle and speech-patches`; all four words are
    /// mandatory under it. Every word is complete on return: no event is minted.
    ///
    /// * `get_speech_patches` (seatless, the sealed model and its load context as group 34's words take them) answers
    ///   [`SpeechPatchesInfoRepr`]; the host writes [`SpeechPatchesInfoRepr::UNWRITTEN`] first and refuses an answer
    ///   with a field left unwritten.
    /// * `encode_reference` (seatless) reads a reference's mono samples at `reference_sample_rate`, a whole number of
    ///   `reference_patch_samples` and at most `max_patches` patches, writes the VAE encoder's latents
    ///   (`patch_frames x latent_width` floats a patch, `(patch, frame, channel)` order) and answers the patch count. A
    ///   destination shorter than the input's patches is refused before any work.
    /// * `prefill_speech` (ABI 88) runs, for each [`SpeechPrefillRowRepr`] (at most 32, each slot once, their positions
    ///   together at most `max_prompt_positions`; the context names the workspace, as `step_speech_rows`'), the seat, which
    ///   holds no position, over the row's prompt and leaves it at patch 0 with the request's constants, answering
    ///   [`SpeechPrefillAnswerRepr`]. The seats are promised in row order: a row the pool cannot promise now answers
    ///   `BUSY`, and so does every row after it, untried, holding nothing. A row's other refusal is the row's (a seat
    ///   holding positions is `INVALID`); the call is refused whole only for its own shape. A seat's state is bit for
    ///   bit what the call naming its row alone leaves. A call whose rows failed after they began to run answers
    ///   `PARTIAL`, and the host releases every seat the call named.
    /// * `step_speech_rows` makes, for each [`SpeechStepRowRepr`] (at most 32, each slot once; the context names the
    ///   workspace, as group 17's `step_rows`), the seat's next patch from the row's noise into the row's destination
    ///   and answers [`SpeechStepAnswerRepr`]. A row's refusal is the row's; the call is refused whole only for its own
    ///   shape. A row's samples and stop flag are bit for bit what the call naming that row alone answers. A step whose
    ///   rows failed after they began to run answers `PARTIAL`, and the host releases every seat the call named.
    SpeechPatchesApi, "SpeechPatchesApi", FunctionGroup::SpeechPatches, {
        get_speech_patches: extern "C" fn(ModelHandle, *const ModelLoadContextRepr, *mut SpeechPatchesInfoRepr) -> Status => GroupFunction::GetSpeechPatches,
        encode_reference: extern "C" fn(ModelHandle, *const ModelLoadContextRepr, SliceRepr<f32>, MutSliceRepr<f32>, *mut u64) -> Status => GroupFunction::EncodeReference,
        prefill_speech: extern "C" fn(ExecutableHandle, *const SeatContextRepr, SliceRepr<SpeechPrefillRowRepr>, MutSliceRepr<SpeechPrefillAnswerRepr>) -> Status => GroupFunction::PrefillSpeech,
        step_speech_rows: extern "C" fn(ExecutableHandle, *const SeatContextRepr, SliceRepr<SpeechStepRowRepr>, SliceRepr<MutSliceRepr<f32>>, MutSliceRepr<SpeechStepAnswerRepr>) -> Status => GroupFunction::StepSpeechRows,
    }
}

api_table! {
    /// **The load's own disk directory (ABI 66, ADR-0013 amendment of 2026-11-22 on the disk directory).**
    ///
    /// Present with `model-artifact-load` and `disk-directory` together: the word names a loading handle, which group 13
    /// mints.
    ///
    /// * `set_disk_directory` sets, on a load between its begin and its first write and once, the directory the backend
    ///   makes the load's own unnamed disk files in (today the key/value disk tier's, plan role `kv-disk-store`). It is
    ///   `INVALID` for a load already written to or whose directory was already set, with no effect.
    ///
    /// **Policy input, never authority**, as group 19's spill directory: the backend refuses a directory it cannot make an
    /// unnamed file in and falls back to no other.
    DiskDirectoryApi, "DiskDirectoryApi", FunctionGroup::DiskDirectory, {
        set_disk_directory: extern "C" fn(ModelLoadHandle, *const ModelLoadContextRepr, *const DiskDirectoryRepr) -> Status => GroupFunction::SetDiskDirectory,
    }
}

/// Everything one plugin offers.
///
/// A group is offered by a wrapper with `present == 1`; absence uses `present == 0` and an empty
/// payload. Admission validates the top-level version and size, each wrapper tag and reserved word,
/// then nested sizes and canonical absence before any function pointer is exposed or invoked.
/// [`PluginTables::admit`] and the wrapper accessors are fallible admission paths.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct PluginTables {
    pub struct_size: usize,
    pub abi_version: AbiVersion,
    pub core: BackendApi,
    pub telemetry_health: TelemetryHealthApi,
    pub memory: OptionalApiTable<MemoryApi>,
    pub queues_events: OptionalApiTable<QueuesEventsApi>,
    pub attempt_recovery: OptionalApiTable<BackendAttemptRecoveryApi>,
    pub executable: OptionalApiTable<ExecutableApi>,
    pub state: OptionalApiTable<StateApi>,
    pub state_encoding: OptionalApiTable<StateEncodingApi>,
    pub state_tiering: OptionalApiTable<StateTieringApi>,
    pub persistent_state: OptionalApiTable<PersistentStateApi>,
    pub batch_mutation: OptionalApiTable<BatchMutationApi>,
    pub managed_graph: OptionalApiTable<ManagedGraphApi>,
    pub distributed_interop: OptionalApiTable<DistributedInteropApi>,
    pub model_artifact_load: OptionalApiTable<ModelArtifactLoadApi>,
    pub opened_device_identity: OptionalApiTable<OpenedDeviceIdentityApi>,
    pub model_execution_state: OptionalApiTable<ModelExecutionStateApi>,
    pub serving_support: OptionalApiTable<ServingSupportApi>,
    pub model_step_rows: OptionalApiTable<ModelStepRowsApi>,
    pub placement_capabilities: OptionalApiTable<PlacementCapabilitiesApi>,
    pub weight_streaming: OptionalApiTable<WeightStreamingApi>,
    pub model_encode: OptionalApiTable<ModelEncodeApi>,
    pub tensor_graph: OptionalApiTable<TensorGraphApi>,
    pub speculative_verify: OptionalApiTable<SpeculativeVerifyApi>,
    pub device_span: OptionalApiTable<DeviceSpanApi>,
    pub compute_precision: OptionalApiTable<ComputePrecisionApi>,
    pub tensor_span: OptionalApiTable<TensorSpanApi>,
    pub tensor_composition: OptionalApiTable<TensorCompositionApi>,
    pub tensor_exchange: OptionalApiTable<TensorExchangeApi>,
    pub cache_sharing: OptionalApiTable<CacheSharingApi>,
    pub recurrent_snapshots: OptionalApiTable<RecurrentSnapshotsApi>,
    pub prefix_transfer: OptionalApiTable<PrefixTransferApi>,
    pub batched_prefill: OptionalApiTable<BatchedPrefillApi>,
    pub speech_window: OptionalApiTable<SpeechWindowApi>,
    pub greedy_rows: OptionalApiTable<GreedyRowsApi>,
    pub speech_synthesis: OptionalApiTable<SpeechSynthesisApi>,
    pub async_step: OptionalApiTable<AsyncStepApi>,
    pub tower_attachment: OptionalApiTable<TowerAttachmentApi>,
    pub shared_graph_weights: OptionalApiTable<SharedGraphWeightsApi>,
    pub seat_lifecycle: OptionalApiTable<SeatLifecycleApi>,
    pub refusal_reason: OptionalApiTable<RefusalReasonApi>,
    pub speech_batch: OptionalApiTable<SpeechBatchApi>,
    pub chained_greedy: OptionalApiTable<ChainedGreedyApi>,
    pub sampled_rows: OptionalApiTable<SampledRowsApi>,
    pub seat_image: OptionalApiTable<SeatImageApi>,
    /// ABI 54 group 44: asynchronous prefix transfers.
    pub prefix_transfer_async: OptionalApiTable<PrefixTransferAsyncApi>,
    /// ABI 66 group 46: the load's own disk directory.
    pub disk_directory: OptionalApiTable<DiskDirectoryApi>,
    /// ABI 67 group 47: two graph calls in flight.
    pub tensor_graph_async: OptionalApiTable<TensorGraphAsyncApi>,
    /// ABI 72 group 48: one seat's consecutive prompt chunks in one word.
    pub prompt_chunk_run: OptionalApiTable<PromptChunkRunApi>,
    /// ABI 76 group 49: regions the backend lends the host.
    pub region_lending: OptionalApiTable<RegionLendingApi>,
    /// ABI 78 group 50: the host's side rows of a step.
    pub step_side_rows: OptionalApiTable<StepSideRowsApi>,
    /// ABI 87 group 51: a seated speech model streamed a patch at a time.
    pub speech_patches: OptionalApiTable<SpeechPatchesApi>,
}

impl PluginTables {
    pub const LABEL: &'static str = "PluginTables";

    /// A plugin offering the two groups that are always present and nothing else.
    #[must_use]
    pub const fn minimal(core: BackendApi, telemetry_health: TelemetryHealthApi) -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            abi_version: AbiVersion::SUPPORTED,
            core,
            telemetry_health,
            memory: OptionalApiTable::absent(MemoryApi::empty()),
            queues_events: OptionalApiTable::absent(QueuesEventsApi::empty()),
            attempt_recovery: OptionalApiTable::absent(BackendAttemptRecoveryApi::empty()),
            executable: OptionalApiTable::absent(ExecutableApi::empty()),
            state: OptionalApiTable::absent(StateApi::empty()),
            state_encoding: OptionalApiTable::absent(StateEncodingApi::empty()),
            state_tiering: OptionalApiTable::absent(StateTieringApi::empty()),
            persistent_state: OptionalApiTable::absent(PersistentStateApi::empty()),
            batch_mutation: OptionalApiTable::absent(BatchMutationApi::empty()),
            managed_graph: OptionalApiTable::absent(ManagedGraphApi::empty()),
            distributed_interop: OptionalApiTable::absent(DistributedInteropApi::empty()),
            model_artifact_load: OptionalApiTable::absent(ModelArtifactLoadApi::empty()),
            opened_device_identity: OptionalApiTable::absent(OpenedDeviceIdentityApi::empty()),
            model_execution_state: OptionalApiTable::absent(ModelExecutionStateApi::empty()),
            serving_support: OptionalApiTable::absent(ServingSupportApi::empty()),
            model_step_rows: OptionalApiTable::absent(ModelStepRowsApi::empty()),
            placement_capabilities: OptionalApiTable::absent(PlacementCapabilitiesApi::empty()),
            weight_streaming: OptionalApiTable::absent(WeightStreamingApi::empty()),
            model_encode: OptionalApiTable::absent(ModelEncodeApi::empty()),
            tensor_graph: OptionalApiTable::absent(TensorGraphApi::empty()),
            speculative_verify: OptionalApiTable::absent(SpeculativeVerifyApi::empty()),
            device_span: OptionalApiTable::absent(DeviceSpanApi::empty()),
            compute_precision: OptionalApiTable::absent(ComputePrecisionApi::empty()),
            tensor_span: OptionalApiTable::absent(TensorSpanApi::empty()),
            tensor_composition: OptionalApiTable::absent(TensorCompositionApi::empty()),
            tensor_exchange: OptionalApiTable::absent(TensorExchangeApi::empty()),
            cache_sharing: OptionalApiTable::absent(CacheSharingApi::empty()),
            recurrent_snapshots: OptionalApiTable::absent(RecurrentSnapshotsApi::empty()),
            prefix_transfer: OptionalApiTable::absent(PrefixTransferApi::empty()),
            batched_prefill: OptionalApiTable::absent(BatchedPrefillApi::empty()),
            speech_window: OptionalApiTable::absent(SpeechWindowApi::empty()),
            greedy_rows: OptionalApiTable::absent(GreedyRowsApi::empty()),
            speech_synthesis: OptionalApiTable::absent(SpeechSynthesisApi::empty()),
            async_step: OptionalApiTable::absent(AsyncStepApi::empty()),
            tower_attachment: OptionalApiTable::absent(TowerAttachmentApi::empty()),
            shared_graph_weights: OptionalApiTable::absent(SharedGraphWeightsApi::empty()),
            seat_lifecycle: OptionalApiTable::absent(SeatLifecycleApi::empty()),
            refusal_reason: OptionalApiTable::absent(RefusalReasonApi::empty()),
            speech_batch: OptionalApiTable::absent(SpeechBatchApi::empty()),
            chained_greedy: OptionalApiTable::absent(ChainedGreedyApi::empty()),
            sampled_rows: OptionalApiTable::absent(SampledRowsApi::empty()),
            seat_image: OptionalApiTable::absent(SeatImageApi::empty()),
            prefix_transfer_async: OptionalApiTable::absent(PrefixTransferAsyncApi::empty()),
            disk_directory: OptionalApiTable::absent(DiskDirectoryApi::empty()),
            tensor_graph_async: OptionalApiTable::absent(TensorGraphAsyncApi::empty()),
            prompt_chunk_run: OptionalApiTable::absent(PromptChunkRunApi::empty()),
            region_lending: OptionalApiTable::absent(RegionLendingApi::empty()),
            step_side_rows: OptionalApiTable::absent(StepSideRowsApi::empty()),
            speech_patches: OptionalApiTable::absent(SpeechPatchesApi::empty()),
        }
    }

    /// Whether a group is offered at all.
    pub fn offers(&self, group: FunctionGroup) -> PluginResult<bool> {
        self.admit()?;
        Ok(match group {
            FunctionGroup::Core | FunctionGroup::TelemetryHealth => true,
            FunctionGroup::Memory => self.memory.is_some()?,
            FunctionGroup::QueuesEvents => self.queues_events.is_some()?,
            FunctionGroup::AttemptRecovery => self.attempt_recovery.is_some()?,
            FunctionGroup::Executable => self.executable.is_some()?,
            FunctionGroup::State => self.state.is_some()?,
            FunctionGroup::StateEncoding => self.state_encoding.is_some()?,
            FunctionGroup::StateTiering => self.state_tiering.is_some()?,
            FunctionGroup::PersistentState => self.persistent_state.is_some()?,
            FunctionGroup::BatchMutation => self.batch_mutation.is_some()?,
            FunctionGroup::ManagedGraph => self.managed_graph.is_some()?,
            FunctionGroup::DistributedInterop => self.distributed_interop.is_some()?,
            FunctionGroup::ModelArtifactLoad => self.model_artifact_load.is_some()?,
            FunctionGroup::OpenedDeviceIdentity => self.opened_device_identity.is_some()?,
            FunctionGroup::ModelExecutionState => self.model_execution_state.is_some()?,
            FunctionGroup::ServingSupport => self.serving_support.is_some()?,
            FunctionGroup::ModelStepRows => self.model_step_rows.is_some()?,
            FunctionGroup::PlacementCapabilities => self.placement_capabilities.is_some()?,
            FunctionGroup::WeightStreaming => self.weight_streaming.is_some()?,
            FunctionGroup::ModelEncode => self.model_encode.is_some()?,
            FunctionGroup::TensorGraph => self.tensor_graph.is_some()?,
            FunctionGroup::SpeculativeVerify => self.speculative_verify.is_some()?,
            FunctionGroup::DeviceSpan => self.device_span.is_some()?,
            FunctionGroup::ComputePrecision => self.compute_precision.is_some()?,
            FunctionGroup::TensorSpan => self.tensor_span.is_some()?,
            FunctionGroup::TensorComposition => self.tensor_composition.is_some()?,
            FunctionGroup::TensorExchange => self.tensor_exchange.is_some()?,
            FunctionGroup::CacheSharing => self.cache_sharing.is_some()?,
            FunctionGroup::RecurrentSnapshots => self.recurrent_snapshots.is_some()?,
            FunctionGroup::PrefixTransfer => self.prefix_transfer.is_some()?,
            FunctionGroup::BatchedPrefill => self.batched_prefill.is_some()?,
            FunctionGroup::SpeechWindow => self.speech_window.is_some()?,
            FunctionGroup::GreedyRows => self.greedy_rows.is_some()?,
            FunctionGroup::SpeechSynthesis => self.speech_synthesis.is_some()?,
            FunctionGroup::AsyncStep => self.async_step.is_some()?,
            FunctionGroup::TowerAttachment => self.tower_attachment.is_some()?,
            FunctionGroup::SharedGraphWeights => self.shared_graph_weights.is_some()?,
            FunctionGroup::SeatLifecycle => self.seat_lifecycle.is_some()?,
            FunctionGroup::RefusalReason => self.refusal_reason.is_some()?,
            FunctionGroup::SpeechBatch => self.speech_batch.is_some()?,
            FunctionGroup::ChainedGreedy => self.chained_greedy.is_some()?,
            FunctionGroup::SampledRows => self.sampled_rows.is_some()?,
            FunctionGroup::SeatImage => self.seat_image.is_some()?,
            FunctionGroup::PrefixTransferAsync => self.prefix_transfer_async.is_some()?,
            FunctionGroup::DiskDirectory => self.disk_directory.is_some()?,
            FunctionGroup::TensorGraphAsync => self.tensor_graph_async.is_some()?,
            FunctionGroup::PromptChunkRun => self.prompt_chunk_run.is_some()?,
            FunctionGroup::RegionLending => self.region_lending.is_some()?,
            FunctionGroup::StepSideRows => self.step_side_rows.is_some()?,
            FunctionGroup::SpeechPatches => self.speech_patches.is_some()?,
        })
    }

    /// Whether a function is present: `None` when its group is not offered.
    pub fn present(&self, function: GroupFunction) -> PluginResult<Option<bool>> {
        self.admit()?;
        Ok(self.present_admitted(function))
    }

    /// [`Self::present`] for a caller that already holds this table's admission.
    ///
    /// The lookup and the admission are separate because they answer different questions and are
    /// not asked at the same rate. Admission reads the version, the top-level size and every one of
    /// the seventeen wrappers' tags and sizes; the lookup reads one wrapper. A `PluginTables` is
    /// `Copy` and a hosted adapter owns its own copy behind a private field, so once
    /// [`AdmittedTables::admit`] has answered for that copy nothing can change it and re-asking can
    /// only ever give the same answer. A caller that does not hold an admission calls
    /// [`Self::present`], which still admits first.
    #[must_use]
    pub fn present_admitted(&self, function: GroupFunction) -> Option<bool> {
        match function.group() {
            FunctionGroup::Core => self.core.present(function),
            FunctionGroup::TelemetryHealth => self.telemetry_health.present(function),
            FunctionGroup::Memory => {
                if self.memory.present != 0 {
                    self.memory.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::QueuesEvents => {
                if self.queues_events.present != 0 {
                    self.queues_events.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::AttemptRecovery => {
                if self.attempt_recovery.present != 0 {
                    self.attempt_recovery.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::Executable => {
                if self.executable.present != 0 {
                    self.executable.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::State => {
                if self.state.present != 0 {
                    self.state.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::StateEncoding => {
                if self.state_encoding.present != 0 {
                    self.state_encoding.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::StateTiering => {
                if self.state_tiering.present != 0 {
                    self.state_tiering.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::PersistentState => {
                if self.persistent_state.present != 0 {
                    self.persistent_state.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::BatchMutation => {
                if self.batch_mutation.present != 0 {
                    self.batch_mutation.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::ManagedGraph => {
                if self.managed_graph.present != 0 {
                    self.managed_graph.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::DistributedInterop => {
                if self.distributed_interop.present != 0 {
                    self.distributed_interop.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::ModelArtifactLoad => {
                if self.model_artifact_load.present != 0 {
                    self.model_artifact_load.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::OpenedDeviceIdentity => {
                if self.opened_device_identity.present != 0 {
                    self.opened_device_identity.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::ModelExecutionState => {
                if self.model_execution_state.present != 0 {
                    self.model_execution_state.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::ServingSupport => {
                if self.serving_support.present != 0 {
                    self.serving_support.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::ModelStepRows => {
                if self.model_step_rows.present != 0 {
                    self.model_step_rows.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::PlacementCapabilities => {
                if self.placement_capabilities.present != 0 {
                    self.placement_capabilities.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::WeightStreaming => {
                if self.weight_streaming.present != 0 {
                    self.weight_streaming.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::ModelEncode => {
                if self.model_encode.present != 0 {
                    self.model_encode.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::TensorGraph => {
                if self.tensor_graph.present != 0 {
                    self.tensor_graph.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::SpeculativeVerify => {
                if self.speculative_verify.present != 0 {
                    self.speculative_verify.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::DeviceSpan => {
                if self.device_span.present != 0 {
                    self.device_span.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::ComputePrecision => {
                if self.compute_precision.present != 0 {
                    self.compute_precision.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::TensorSpan => {
                if self.tensor_span.present != 0 {
                    self.tensor_span.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::TensorComposition => {
                if self.tensor_composition.present != 0 {
                    self.tensor_composition.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::TensorExchange => {
                if self.tensor_exchange.present != 0 {
                    self.tensor_exchange.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::CacheSharing => {
                if self.cache_sharing.present != 0 {
                    self.cache_sharing.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::RecurrentSnapshots => {
                if self.recurrent_snapshots.present != 0 {
                    self.recurrent_snapshots.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::PrefixTransfer => {
                if self.prefix_transfer.present != 0 {
                    self.prefix_transfer.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::BatchedPrefill => {
                if self.batched_prefill.present != 0 {
                    self.batched_prefill.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::SpeechWindow => {
                if self.speech_window.present != 0 {
                    self.speech_window.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::GreedyRows => {
                if self.greedy_rows.present != 0 {
                    self.greedy_rows.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::SpeechSynthesis => {
                if self.speech_synthesis.present != 0 {
                    self.speech_synthesis.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::AsyncStep => {
                if self.async_step.present != 0 {
                    self.async_step.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::TowerAttachment => {
                if self.tower_attachment.present != 0 {
                    self.tower_attachment.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::SharedGraphWeights => {
                if self.shared_graph_weights.present != 0 {
                    self.shared_graph_weights.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::SeatLifecycle => {
                if self.seat_lifecycle.present != 0 {
                    self.seat_lifecycle.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::RefusalReason => {
                if self.refusal_reason.present != 0 {
                    self.refusal_reason.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::SpeechBatch => {
                if self.speech_batch.present != 0 {
                    self.speech_batch.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::ChainedGreedy => {
                if self.chained_greedy.present != 0 {
                    self.chained_greedy.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::SampledRows => {
                if self.sampled_rows.present != 0 {
                    self.sampled_rows.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::SeatImage => {
                if self.seat_image.present != 0 {
                    self.seat_image.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::PrefixTransferAsync => {
                if self.prefix_transfer_async.present != 0 {
                    self.prefix_transfer_async.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::DiskDirectory => {
                if self.disk_directory.present != 0 {
                    self.disk_directory.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::TensorGraphAsync => {
                if self.tensor_graph_async.present != 0 {
                    self.tensor_graph_async.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::PromptChunkRun => {
                if self.prompt_chunk_run.present != 0 {
                    self.prompt_chunk_run.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::RegionLending => {
                if self.region_lending.present != 0 {
                    self.region_lending.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::StepSideRows => {
                if self.step_side_rows.present != 0 {
                    self.step_side_rows.table.present(function)
                } else {
                    None
                }
            }
            FunctionGroup::SpeechPatches => {
                if self.speech_patches.present != 0 {
                    self.speech_patches.table.present(function)
                } else {
                    None
                }
            }
        }
    }

    /// Checks the version and every offered table's declared size, before anything is called.
    pub fn admit(&self) -> PluginResult<()> {
        AbiVersion::SUPPORTED.admit(self.abi_version)?;
        crate::plugin::version::admit_struct_size(
            Self::LABEL,
            std::mem::size_of::<Self>(),
            self.struct_size,
        )?;
        self.core.admit_size()?;
        self.telemetry_health.admit_size()?;
        self.memory.admit()?;
        self.queues_events.admit()?;
        self.attempt_recovery.admit()?;
        self.executable.admit()?;
        self.state.admit()?;
        self.state_encoding.admit()?;
        self.state_tiering.admit()?;
        self.persistent_state.admit()?;
        self.batch_mutation.admit()?;
        self.managed_graph.admit()?;
        self.distributed_interop.admit()?;
        self.model_artifact_load.admit()?;
        self.opened_device_identity.admit()?;
        self.model_execution_state.admit()?;
        self.serving_support.admit()?;
        self.model_step_rows.admit()?;
        self.placement_capabilities.admit()?;
        self.weight_streaming.admit()?;
        self.model_encode.admit()?;
        self.tensor_graph.admit()?;
        self.speculative_verify.admit()?;
        self.device_span.admit()?;
        self.compute_precision.admit()?;
        self.tensor_span.admit()?;
        self.tensor_composition.admit()?;
        self.tensor_exchange.admit()?;
        self.cache_sharing.admit()?;
        self.recurrent_snapshots.admit()?;
        self.prefix_transfer.admit()?;
        self.batched_prefill.admit()?;
        self.speech_window.admit()?;
        self.greedy_rows.admit()?;
        self.speech_synthesis.admit()?;
        self.async_step.admit()?;
        self.tower_attachment.admit()?;
        self.shared_graph_weights.admit()?;
        self.seat_lifecycle.admit()?;
        self.refusal_reason.admit()?;
        self.speech_batch.admit()?;
        self.chained_greedy.admit()?;
        self.sampled_rows.admit()?;
        self.seat_image.admit()?;
        self.prefix_transfer_async.admit()?;
        self.disk_directory.admit()?;
        self.tensor_graph_async.admit()?;
        self.prompt_chunk_run.admit()?;
        self.region_lending.admit()?;
        self.step_side_rows.admit()?;
        self.speech_patches.admit()?;
        Ok(())
    }

    /// The function pointer for a call, or the refusal that says why there is not one.
    pub fn require(&self, function: GroupFunction) -> PluginResult<()> {
        self.admit()?;
        self.require_admitted(function)
    }

    /// [`Self::require`] for a caller that already holds this table's admission, with the same
    /// refusal for the same table. See [`Self::present_admitted`] for why the two are separable.
    pub fn require_admitted(&self, function: GroupFunction) -> PluginResult<()> {
        match self.present_admitted(function) {
            Some(true) => Ok(()),
            Some(false) | None => Err(PluginRefusal::CapabilityWithoutFunction {
                group: function.group(),
                function,
                capability: "required by the declared capability",
            }),
        }
    }
}

/// **A [`PluginTables`] that has been through [`PluginTables::admit`], and cannot have changed
/// since.**
///
/// ADR-0025 binds a registration to the exact tables it admitted, and ADR-0012/0013 require that a
/// plugin's tables be admitted — the version, the top-level size, every wrapper's tag, reserved
/// word and nested size — before any function pointer is exposed. That admission used to be
/// re-asked on every hosted call, three times over, of a value that cannot change: `PluginTables`
/// is `Copy`, so the host's copy is the host's own, and this wrapper keeps it behind a private
/// field with no mutable accessor and no `DerefMut`.
///
/// The type is the proof. There is no way to build one but to admit a table, and no way to reach
/// the table afterwards but by shared reference — so "admitted exactly once, and still the same
/// bytes" is a property a reader can check by reading this file, not a promise spread over every
/// call site. A malformed table is refused where it enters, which is where ADR-0025 says the
/// registration's decision is made.
#[derive(Clone, Copy, Debug)]
pub struct AdmittedTables(PluginTables);

impl AdmittedTables {
    /// Admits `tables` once, and keeps the copy that was admitted.
    pub fn admit(tables: PluginTables) -> PluginResult<Self> {
        tables.admit()?;
        Ok(Self(tables))
    }

    /// The admitted tables.
    #[must_use]
    pub const fn get(&self) -> &PluginTables {
        &self.0
    }

    /// The refusal [`PluginTables::require`] gives, without re-admitting what this type admitted.
    pub fn require(&self, function: GroupFunction) -> PluginResult<()> {
        self.0.require_admitted(function)
    }
}

impl std::ops::Deref for AdmittedTables {
    type Target = PluginTables;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
