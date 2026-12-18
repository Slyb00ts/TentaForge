// =============================================================================
// File: error.rs
// Description: Every refusal of the plugin boundary. Nothing here is a panic and nothing here is a
//              default: a value that came through C or through a socket is input.
// Example: registry.register(&declaration)? // Err(PluginRefusal::CapabilityWithoutGroup { .. })
// =============================================================================

use crate::error::DeviceError;
use crate::plugin::groups::{FunctionGroup, GroupFunction};
use crate::plugin::repr::ExecutionBufferRepr;
use crate::plugin::status::Status;
use crate::plugin::version::{AbiVersion, ExtensionId};
use std::error::Error;
use std::fmt;
use tenta_core_types::{CoreError, SecurityContextId, TenantId};

/// Every refusal this boundary can produce.
///
/// `#[non_exhaustive]`, no `Other`, no `Unknown`, no `Default`. A plugin is the least trusted thing
/// in the process; a refusal type with a catch-all is how the least trusted thing stops being
/// branched on.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PluginRefusal {
    Device(Box<DeviceError>),
    Core(CoreError),

    /// The plugin was built against another version of this ABI.
    AbiVersionMismatch {
        supported: AbiVersion,
        declared: AbiVersion,
    },
    /// A function table whose `struct_size` is not the size this version defines. Either side may
    /// be the newer one; neither may guess, because a wrong size is read off the end of a struct.
    StructSizeMismatch {
        table: &'static str,
        expected: usize,
        declared: usize,
    },
    /// An extension whose version this build does not implement. The rest of the ABI stays usable.
    ExtensionVersionMismatch {
        extension: ExtensionId,
        supported: u32,
        declared: u32,
    },
    /// An extension nobody registered.
    UnknownExtension {
        extension: ExtensionId,
    },

    /// A capability was declared and the group that serves it is absent.
    CapabilityWithoutGroup {
        group: FunctionGroup,
        capability: &'static str,
    },
    /// The group is present and a function the declared capability requires is a null pointer.
    /// Refused at registration, which is the whole point: the alternative is a null dereference or
    /// a late `Unsupported` on a path a planner already committed to.
    CapabilityWithoutFunction {
        group: FunctionGroup,
        function: GroupFunction,
        capability: &'static str,
    },
    /// A group was offered that the declared capabilities do not admit. Extra surface is not free:
    /// a group present without its capability is a path nothing gates.
    GroupWithoutCapability {
        group: FunctionGroup,
    },
    /// A required operation answered `Unsupported` after the path was activated. The capability
    /// said it was there; a refusal at this point is a lie discovered too late to plan around.
    LateUnsupported {
        group: FunctionGroup,
        function: GroupFunction,
    },

    /// The plugin panicked. It reached this side as a status, not as an unwind.
    PluginPanicked {
        function: GroupFunction,
    },
    /// The plugin refused, and the status it refused with is carried as it came. The refusals
    /// below that carry numbers — which lease, which generation — are raised by the core, which
    /// knows them; a status does not carry them and this side does not invent them.
    PluginRefused {
        function: GroupFunction,
        status: Status,
    },
    /// The plugin answered with a status this build does not define.
    UnknownStatus {
        raw: u32,
    },
    /// The plugin answered `Ok` and wrote nothing into the out-parameter.
    MissingOutput {
        function: GroupFunction,
    },
    /// A pointer that must not be null was null, or a length was past what the buffer holds.
    /// A schema domain name too long for the wire form of a content hash. Refused with its
    /// length, rather than reported as a malformed buffer: the buffer is fine, the name does not
    /// fit, and the two need different fixes.
    SchemaNameTooLong {
        length: usize,
    },
    MalformedBuffer {
        function: GroupFunction,
    },
    /// **A speech prompt whose latents hold a number that is not finite** (`prefill_speech`, ABI 88; the review of the
    /// GB10's VoxCPM2 prompt series, its High 3): refused on both sides before any effect, since a NaN at one position
    /// would reach an earlier one's keys and values where a pass's masked product meets it, and a seat's state would
    /// then depend on where its pass was cut.
    NonFiniteSpeechLatents,

    /// Negotiation was handed a dynamic instance identity. Instances are request data validated
    /// against a pattern; a plugin that negotiates one is negotiating with itself.
    DynamicInstanceIdInNegotiation,
    /// A profile that matched by name and differed somewhere that is part of its identity.
    ProfileIdentityMismatch {
        field: ProfileIdentityField,
    },
    /// A profile pattern the host never allowlisted.
    ProfileNotAllowlisted,

    /// A bind carrying an exact requirement. Bind carries the stable constraint; the exact
    /// requirement belongs to one execute and to one `SubmissionIntentId`.
    BindCarriesExactRequirement,
    /// An execute without the exact preconditions or the expected publication contracts.
    ExecuteWithoutPreconditions {
        missing: PreconditionField,
    },
    /// The plugin answered an execute echoing another submission's `SubmissionIntentId`.
    PreconditionsCached {
        expected: u64,
        observed: u64,
    },
    /// The plugin echoed the right submission intent and another submission's precondition digest.
    ///
    /// Its own variant, and its own code, because the two halves of the "does not cache" rule fail
    /// on different values. Until 2026-08-22 both halves raised `PreconditionsCached` with the
    /// *intent* on both sides, so a digest mismatch was recorded as `expected: 900, observed: 900`
    /// — a mismatch reported as a match, and the value that actually differed never crossed. That
    /// is the same defect class as the one fixed at
    /// [`crate::plugin::repr::SecurityEnvelope::unchanged`], found a second time by
    /// `PANEL-device-executor.md` P-S2.
    ///
    /// Boxed: two `ContentHashRepr` are 144 bytes, and every refusal in this enum would otherwise
    /// be that wide.
    PreconditionDigestCached(Box<PreconditionDigestMismatch>),
    /// A maintenance commit sent down the execute path of a workload graph.
    MaintenanceCommitOnExecutePath,
    /// A relocation that changed the executable handle. Exact relocation is invisible to the
    /// executable by construction; a new handle means the plugin rebuilt something.
    RelocationChangedExecutable,

    /// Work offered to a backend that is no longer accepting it.
    NotAcceptingWork {
        phase: crate::plugin::lifecycle::LifecyclePhase,
    },
    /// A lifecycle transition that is not the next one.
    LifecycleOutOfOrder {
        from: crate::plugin::lifecycle::LifecyclePhase,
        to: crate::plugin::lifecycle::LifecyclePhase,
    },
    /// An unload with something still live. Which kind of something is named, because the three
    /// are three different bugs on the caller's side.
    UnloadWithActiveResources {
        held: ActiveResource,
        count: usize,
    },

    /// A callback from an incarnation that is gone. Fencing, not an error to report upward.
    StaleGeneration {
        expected: u64,
        observed: u64,
    },
    /// The worker died. The core treats this as the loss of a `Device`-class device.
    WorkerLost {
        incarnation: u64,
    },
    /// A lifecycle whose lock a panic left poisoned. Fail-closed: a backend whose phase cannot be
    /// read is a backend nothing may be admitted to.
    StatePoisoned,
    /// **One device of the session is lost and fenced; the session is not** (TF-P02-121).
    ///
    /// Minted only by the in-process adapter of a registered plugin, never read off a wire: a step
    /// word (`step_rows`, `verify_rows`, `prefill_rows`, `draft`) naming a seat of a model that runs
    /// whole on one device answered `DEVICE_LOST` while another device of the session still
    /// served, so that device alone was fenced. That word, and every later word naming the device,
    /// a model or workspace on it, or a handle it owns, is answered this before any backend is
    /// reached. It is not an uncertain outcome: the uncertain state is the lost device's, and
    /// nothing reaches that device again. Its status is `DEVICE_LOST`.
    DeviceFenced {
        function: GroupFunction,
    },
    /// A message the bridge could not read as a message.
    BridgeProtocol {
        defect: BridgeDefect,
    },

    /// A security context changed between one side of the boundary and the other.
    ///
    /// `observed` is the raw number as it came back, not a `SecurityContextId`. It has to be: the
    /// interesting case is a plugin that answers with *zero*, which is not a legal
    /// `SecurityContextId` at all, and the version of this refusal that carried a typed id had to
    /// substitute something for it. What it substituted was `expected` — so the refusal that exists
    /// to record an alteration reported `expected: 7, observed: 7` for exactly the corrupt answer
    /// it was written to catch.
    SecurityContextAltered {
        expected: SecurityContextId,
        observed: u64,
    },
    /// A tenant changed between one side of the boundary and the other. `observed` is raw, for the
    /// reason given on [`Self::SecurityContextAltered`].
    TenantAltered {
        expected: TenantId,
        observed: u64,
    },

    /// A deduplicated dispatch for an operation kind that is not declared query+dedupe.
    DedupeForNonDedupeKind {
        kind: &'static str,
    },
    /// A durability answer that is a successful write and nothing else.
    DurabilityProofMissing,
    /// A durability proof for another manifest.
    DurabilityProofForAnotherManifest,
    /// An asynchronous state operation that answered without an event or without the leases that
    /// hold the object set together until it completes.
    AsyncStateWithoutProtection {
        missing: AsyncProtection,
    },
    /// A time value that a process clock could have produced. It is refused rather than trusted:
    /// across the bridge there is no way to tell a monotonic reading from an attestation, so the
    /// attestation is the only shape allowed to arrive.
    ProcessClockAcrossBoundary,
    /// A list of recoverable incarnations that came from the host's configuration.
    IncarnationsNotFromStore,

    /// Text or a discriminant naming a variant this build does not know.
    UnknownVariant {
        subject: VariantSubject,
    },

    /// A buffer the ABI carries names a range or an access mode an execution cannot honour.
    ///
    /// The whole descriptor is carried, not a field of it: "the length was wrong" is not
    /// actionable, and the allocation, the offset and the access mode are what a backend author
    /// needs in order to see which of their bindings is malformed.
    ExecutionBufferMalformed {
        buffer: ExecutionBufferRepr,
    },

    /// A host-side copy named a range the allocation does not contain, or a host buffer whose
    /// length does not match the device range it is being copied to or from.
    ExecutionCopyOutOfRange {
        allocation: u64,
        offset: u64,
        length: u64,
        allocation_length: u64,
    },

    /// An execute declared output buffers and the plugin answered with a byte count that is not a
    /// count of what it was given room for.
    ExecutionOutputUnaccounted {
        offered: u64,
        reported: u64,
    },

    /// A backend's wrong-answer declaration needs more name bytes than this ABI version carries.
    ///
    /// Refused rather than truncated. A truncated list of admitted probes is a list that says a
    /// backend admitted fewer answer-changing probes than it did, which is worse than no list.
    WrongAnswerNamesTooLong {
        required: usize,
        limit: usize,
    },

    /// A backend's wrong-answer declaration does not agree with itself.
    ///
    /// The count it stated and the names it wrote are two independent fields of one answer, and a
    /// plugin that reports three probes and names two has lost one somewhere. Refused with both, so
    /// a backend author sees which half is wrong. A backend that names probes while declaring
    /// nothing is the same defect from the other side: the guard only records what it admitted, so
    /// that answer cannot come from a backend whose guard wrote its own record.
    WrongAnswerDeclarationIncoherent {
        declared: bool,
        probe_count: u32,
        named: usize,
    },

    /// A refusal that was raised on the far side of the bridge and carried here as its code.
    ///
    /// The payloads of the variants above are values of *this* process — a boxed `DeviceError`, a
    /// `SecurityContextId`. They do not cross a socket, and inventing them on this side would put
    /// fabricated detail into an audit trail. What crosses is the code, which is exactly what the
    /// conformance suite compares, so a refusal means the same thing in both hosting modes.
    Bridged {
        code: RefusalCode,
        /// The `Status` the far side's refusal crosses back as.
        ///
        /// Carried beside the code because the code alone erased it: every refusal a *plugin*
        /// raises is `PluginRefused`, which is the single code `PLUGIN_REFUSED` whatever status it
        /// held, so through a worker process a core could not tell `DENIED` from `INVALID` from
        /// `BUSY` from `DRAINING` (`evidence/TF-P02-028/abi-gaps.md`, G6). The code is what the
        /// conformance suite compares, and it stays that; the status is what a caller acts on.
        status: Status,
    },
}

/// The stable identity of a refusal, as one number.
///
/// It exists because the conformance suite runs in two hosting modes and has to compare their
/// results: in-process it holds a `PluginRefusal` with its payload, through the bridge it holds a
/// code. Comparing codes is comparing the same thing in both, and the numbers are part of the ABI
/// contract artifact so a backend author can read what a refusal meant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct RefusalCode(pub u32);

impl RefusalCode {
    pub const DEVICE: Self = Self(1);
    pub const CORE: Self = Self(2);
    pub const ABI_VERSION_MISMATCH: Self = Self(3);
    pub const STRUCT_SIZE_MISMATCH: Self = Self(4);
    pub const EXTENSION_VERSION_MISMATCH: Self = Self(5);
    pub const UNKNOWN_EXTENSION: Self = Self(6);
    pub const CAPABILITY_WITHOUT_GROUP: Self = Self(7);
    pub const CAPABILITY_WITHOUT_FUNCTION: Self = Self(8);
    pub const GROUP_WITHOUT_CAPABILITY: Self = Self(9);
    pub const LATE_UNSUPPORTED: Self = Self(10);
    pub const PLUGIN_PANICKED: Self = Self(11);
    pub const PLUGIN_REFUSED: Self = Self(12);
    pub const UNKNOWN_STATUS: Self = Self(13);
    pub const MISSING_OUTPUT: Self = Self(14);
    pub const MALFORMED_BUFFER: Self = Self(15);
    pub const DYNAMIC_INSTANCE_ID: Self = Self(16);
    pub const PROFILE_IDENTITY_MISMATCH: Self = Self(17);
    pub const PROFILE_NOT_ALLOWLISTED: Self = Self(18);
    pub const BIND_CARRIES_EXACT_REQUIREMENT: Self = Self(19);
    pub const EXECUTE_WITHOUT_PRECONDITIONS: Self = Self(20);
    pub const PRECONDITIONS_CACHED: Self = Self(21);
    pub const MAINTENANCE_ON_EXECUTE_PATH: Self = Self(22);
    pub const RELOCATION_CHANGED_EXECUTABLE: Self = Self(23);
    pub const NOT_ACCEPTING_WORK: Self = Self(24);
    pub const LIFECYCLE_OUT_OF_ORDER: Self = Self(25);
    pub const UNLOAD_WITH_ACTIVE_RESOURCES: Self = Self(26);
    pub const STALE_GENERATION: Self = Self(27);
    pub const WORKER_LOST: Self = Self(28);
    pub const BRIDGE_PROTOCOL: Self = Self(29);
    pub const SECURITY_CONTEXT_ALTERED: Self = Self(30);
    pub const TENANT_ALTERED: Self = Self(31);
    pub const DEDUPE_FOR_NON_DEDUPE_KIND: Self = Self(32);
    pub const DURABILITY_PROOF_MISSING: Self = Self(33);
    pub const DURABILITY_PROOF_FOR_ANOTHER_MANIFEST: Self = Self(34);
    pub const ASYNC_STATE_WITHOUT_PROTECTION: Self = Self(35);
    pub const PROCESS_CLOCK_ACROSS_BOUNDARY: Self = Self(36);
    pub const INCARNATIONS_NOT_FROM_STORE: Self = Self(37);
    pub const UNKNOWN_VARIANT: Self = Self(38);
    /// A lock this side holds was poisoned by a panic. Its own code, because
    /// `LIFECYCLE_OUT_OF_ORDER` is a plugin that called out of order and this is a defect on the
    /// core side: two different failures reported as one number is exactly what
    /// [`PluginRefusal::code`] exists to prevent.
    pub const STATE_POISONED: Self = Self(39);
    /// A buffer the ABI carries was declared with a length, an offset or an access mode the
    /// allocation cannot satisfy.
    pub const EXECUTION_IO_MALFORMED: Self = Self(40);
    /// The submission intent was right and the precondition digest was another submission's. Its
    /// own number, because a conformance report that showed `PRECONDITIONS_CACHED` for both halves
    /// could not say which half failed, and the two need different fixes on the plugin side.
    pub const PRECONDITION_DIGEST_CACHED: Self = Self(41);
    /// A wrong-answer declaration whose names do not fit the buffer this ABI version lends.
    pub const WRONG_ANSWER_NAMES_TOO_LONG: Self = Self(42);
    /// A wrong-answer declaration whose stated count and written names disagree. Its own number
    /// rather than sharing 42: one is a backend with too much to say and the other is a backend
    /// saying two different things, and they need different fixes.
    pub const WRONG_ANSWER_DECLARATION_INCOHERENT: Self = Self(43);

    /// **Every refusal code this build defines, in code order.** One list: the contract
    /// generator, [`RefusalCode::name`] and the structural sweep below all read it.
    ///
    /// Written 2026-09-05 because the contract generator held a **hand-written** copy of this
    /// table and it had drifted: thirty-one of forty-three, missing `DEVICE`, `CORE`,
    /// `UNKNOWN_EXTENSION`, `PLUGIN_REFUSED`, `UNKNOWN_STATUS`, `PROFILE_NOT_ALLOWLISTED`,
    /// `LIFECYCLE_OUT_OF_ORDER`, `BRIDGE_PROTOCOL`, `DURABILITY_PROOF_FOR_ANOTHER_MANIFEST`,
    /// `INCARNATIONS_NOT_FROM_STORE`, `STATE_POISONED` and `EXECUTION_IO_MALFORMED`. The test
    /// that guarded the generator compared the **artifact** with the generator, so by
    /// construction it could not see a gap on the generator's **input** — the same class of
    /// defect `TF-P02-011` had already closed for the artifact itself.
    pub const ALL: [(Self, &'static str); 43] = [
        (Self::DEVICE, "device"),
        (Self::CORE, "core"),
        (Self::ABI_VERSION_MISMATCH, "abi-version-mismatch"),
        (Self::STRUCT_SIZE_MISMATCH, "struct-size-mismatch"),
        (
            Self::EXTENSION_VERSION_MISMATCH,
            "extension-version-mismatch",
        ),
        (Self::UNKNOWN_EXTENSION, "unknown-extension"),
        (Self::CAPABILITY_WITHOUT_GROUP, "capability-without-group"),
        (
            Self::CAPABILITY_WITHOUT_FUNCTION,
            "capability-without-function",
        ),
        (Self::GROUP_WITHOUT_CAPABILITY, "group-without-capability"),
        (Self::LATE_UNSUPPORTED, "late-unsupported"),
        (Self::PLUGIN_PANICKED, "plugin-panicked"),
        (Self::PLUGIN_REFUSED, "plugin-refused"),
        (Self::UNKNOWN_STATUS, "unknown-status"),
        (Self::MISSING_OUTPUT, "missing-output"),
        (Self::MALFORMED_BUFFER, "malformed-buffer"),
        (Self::DYNAMIC_INSTANCE_ID, "dynamic-instance-id"),
        (Self::PROFILE_IDENTITY_MISMATCH, "profile-identity-mismatch"),
        (Self::PROFILE_NOT_ALLOWLISTED, "profile-not-allowlisted"),
        (
            Self::BIND_CARRIES_EXACT_REQUIREMENT,
            "bind-carries-exact-requirement",
        ),
        (
            Self::EXECUTE_WITHOUT_PRECONDITIONS,
            "execute-without-preconditions",
        ),
        (Self::PRECONDITIONS_CACHED, "preconditions-cached"),
        (
            Self::MAINTENANCE_ON_EXECUTE_PATH,
            "maintenance-on-execute-path",
        ),
        (
            Self::RELOCATION_CHANGED_EXECUTABLE,
            "relocation-changed-executable",
        ),
        (Self::NOT_ACCEPTING_WORK, "not-accepting-work"),
        (Self::LIFECYCLE_OUT_OF_ORDER, "lifecycle-out-of-order"),
        (
            Self::UNLOAD_WITH_ACTIVE_RESOURCES,
            "unload-with-active-resources",
        ),
        (Self::STALE_GENERATION, "stale-generation"),
        (Self::WORKER_LOST, "worker-lost"),
        (Self::BRIDGE_PROTOCOL, "bridge-protocol"),
        (Self::SECURITY_CONTEXT_ALTERED, "security-context-altered"),
        (Self::TENANT_ALTERED, "tenant-altered"),
        (
            Self::DEDUPE_FOR_NON_DEDUPE_KIND,
            "dedupe-for-non-dedupe-kind",
        ),
        (Self::DURABILITY_PROOF_MISSING, "durability-proof-missing"),
        (
            Self::DURABILITY_PROOF_FOR_ANOTHER_MANIFEST,
            "durability-proof-for-another-manifest",
        ),
        (
            Self::ASYNC_STATE_WITHOUT_PROTECTION,
            "async-state-without-protection",
        ),
        (
            Self::PROCESS_CLOCK_ACROSS_BOUNDARY,
            "process-clock-across-boundary",
        ),
        (
            Self::INCARNATIONS_NOT_FROM_STORE,
            "incarnations-not-from-store",
        ),
        (Self::UNKNOWN_VARIANT, "unknown-variant"),
        (Self::STATE_POISONED, "state-poisoned"),
        (Self::EXECUTION_IO_MALFORMED, "execution-io-malformed"),
        (
            Self::PRECONDITION_DIGEST_CACHED,
            "precondition-digest-cached",
        ),
        (
            Self::WRONG_ANSWER_NAMES_TOO_LONG,
            "wrong-answer-names-too-long",
        ),
        (
            Self::WRONG_ANSWER_DECLARATION_INCOHERENT,
            "wrong-answer-declaration-incoherent",
        ),
    ];

    /// The name of a refusal code, or a refusal for a code this build does not define.
    ///
    /// Mirrors [`Status::name`](super::status::Status::name): a code outside the table is a
    /// refusal and never a default, because a contract artifact that printed a made-up name for
    /// an unknown number would be worse than one that refused to print it.
    pub fn name(self) -> PluginResult<&'static str> {
        for (code, name) in Self::ALL {
            if code == self {
                return Ok(name);
            }
        }
        Err(PluginRefusal::UnknownVariant {
            subject: VariantSubject::RefusalCode,
        })
    }
}

impl fmt::Display for RefusalCode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "refusal({})", self.0)
    }
}

/// The two precondition digests that differed, and the submission both of them were echoed for.
///
/// Carried whole rather than as "they differ": a digest is content-addressed, so the pair is what
/// lets an operator find which precondition set the plugin actually applied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreconditionDigestMismatch {
    /// The submission intent both sides agreed on. Recorded because a digest with no submission
    /// beside it cannot be attributed to a dispatch.
    pub submission_intent: u64,
    /// The digest the core computed from the preconditions it sent.
    pub expected: crate::plugin::repr::ContentHashRepr,
    /// The digest the plugin echoed.
    pub observed: crate::plugin::repr::ContentHashRepr,
}

/// A digest as hex, for the one message that has to print two of them side by side.
struct HexDigest<'bytes>(&'bytes [u8]);

impl fmt::Display for HexDigest<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(formatter, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// Which part of a profile's identity differed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProfileIdentityField {
    Version,
    BodyHash,
    SchemaRef,
    Body,
}

/// Which half of an execute's per-submission data was missing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PreconditionField {
    ExactPreconditions,
    PublicationContracts,
}

/// What was still live when an unload was asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ActiveResource {
    Request,
    Lease,
    Callback,
}

/// What an asynchronous state operation failed to return.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AsyncProtection {
    Event,
    BlockReplicaLease,
    RepresentationGenerationLease,
}

/// What the bridge could not read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BridgeDefect {
    ShortFrame,
    LengthPastFrame,
    /// The host could not reserve a staged request's bytes; the client keeps the allocator's raw
    /// cause (S4d E2 review).
    RequestReservation,
    UnknownOpcode,
    UnknownReplyShape,
    Closed,
    TrailingBytes,
}

/// Which closed variant set was asked to read something it does not know.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VariantSubject {
    Status,
    FunctionGroup,
    GroupFunction,
    BackendOperationKind,
    HostingMode,
    LifecyclePhase,
    AttemptStatus,
    TakeoverSemantics,
    CapabilityPredicate,
    BufferAccess,
    /// A refusal code number this build does not define. Added 2026-09-05 with
    /// [`RefusalCode::ALL`], so that naming an unknown code is a refusal through the mechanism
    /// this boundary already has rather than a forty-fourth code invented to describe the other
    /// forty-three.
    RefusalCode,
}

/// The result every fallible entry point of this boundary returns.
pub type PluginResult<T> = Result<T, PluginRefusal>;

impl From<DeviceError> for PluginRefusal {
    fn from(error: DeviceError) -> Self {
        Self::Device(Box::new(error))
    }
}

impl From<CoreError> for PluginRefusal {
    fn from(error: CoreError) -> Self {
        Self::Core(error)
    }
}

impl PluginRefusal {
    /// The stable code of this refusal.
    ///
    /// One arm per variant and no wildcard: a refusal added without a code would otherwise take
    /// another refusal's number, and the conformance suite would report two different failures as
    /// one result.
    #[must_use]
    pub const fn code(&self) -> RefusalCode {
        match self {
            Self::Device(_) => RefusalCode::DEVICE,
            Self::Core(_) => RefusalCode::CORE,
            Self::AbiVersionMismatch { .. } => RefusalCode::ABI_VERSION_MISMATCH,
            Self::StructSizeMismatch { .. } => RefusalCode::STRUCT_SIZE_MISMATCH,
            Self::ExtensionVersionMismatch { .. } => RefusalCode::EXTENSION_VERSION_MISMATCH,
            Self::UnknownExtension { .. } => RefusalCode::UNKNOWN_EXTENSION,
            Self::CapabilityWithoutGroup { .. } => RefusalCode::CAPABILITY_WITHOUT_GROUP,
            Self::CapabilityWithoutFunction { .. } => RefusalCode::CAPABILITY_WITHOUT_FUNCTION,
            Self::GroupWithoutCapability { .. } => RefusalCode::GROUP_WITHOUT_CAPABILITY,
            Self::LateUnsupported { .. } => RefusalCode::LATE_UNSUPPORTED,
            Self::PluginPanicked { .. } => RefusalCode::PLUGIN_PANICKED,
            // The plugin did answer `DEVICE_LOST`; the code says so, the variant says the
            // adapter fenced only that device (TF-P02-121).
            Self::PluginRefused { .. } | Self::DeviceFenced { .. } => RefusalCode::PLUGIN_REFUSED,
            Self::UnknownStatus { .. } => RefusalCode::UNKNOWN_STATUS,
            Self::MissingOutput { .. } => RefusalCode::MISSING_OUTPUT,
            Self::SchemaNameTooLong { .. }
            | Self::MalformedBuffer { .. }
            | Self::NonFiniteSpeechLatents => RefusalCode::MALFORMED_BUFFER,
            Self::DynamicInstanceIdInNegotiation => RefusalCode::DYNAMIC_INSTANCE_ID,
            Self::ProfileIdentityMismatch { .. } => RefusalCode::PROFILE_IDENTITY_MISMATCH,
            Self::ProfileNotAllowlisted => RefusalCode::PROFILE_NOT_ALLOWLISTED,
            Self::BindCarriesExactRequirement => RefusalCode::BIND_CARRIES_EXACT_REQUIREMENT,
            Self::ExecuteWithoutPreconditions { .. } => RefusalCode::EXECUTE_WITHOUT_PRECONDITIONS,
            Self::PreconditionsCached { .. } => RefusalCode::PRECONDITIONS_CACHED,
            Self::PreconditionDigestCached(_) => RefusalCode::PRECONDITION_DIGEST_CACHED,
            Self::MaintenanceCommitOnExecutePath => RefusalCode::MAINTENANCE_ON_EXECUTE_PATH,
            Self::RelocationChangedExecutable => RefusalCode::RELOCATION_CHANGED_EXECUTABLE,
            Self::NotAcceptingWork { .. } => RefusalCode::NOT_ACCEPTING_WORK,
            Self::LifecycleOutOfOrder { .. } => RefusalCode::LIFECYCLE_OUT_OF_ORDER,
            Self::UnloadWithActiveResources { .. } => RefusalCode::UNLOAD_WITH_ACTIVE_RESOURCES,
            Self::StaleGeneration { .. } => RefusalCode::STALE_GENERATION,
            Self::WorkerLost { .. } => RefusalCode::WORKER_LOST,
            Self::StatePoisoned => RefusalCode::STATE_POISONED,
            Self::BridgeProtocol { .. } => RefusalCode::BRIDGE_PROTOCOL,
            Self::SecurityContextAltered { .. } => RefusalCode::SECURITY_CONTEXT_ALTERED,
            Self::TenantAltered { .. } => RefusalCode::TENANT_ALTERED,
            Self::DedupeForNonDedupeKind { .. } => RefusalCode::DEDUPE_FOR_NON_DEDUPE_KIND,
            Self::DurabilityProofMissing => RefusalCode::DURABILITY_PROOF_MISSING,
            Self::DurabilityProofForAnotherManifest => {
                RefusalCode::DURABILITY_PROOF_FOR_ANOTHER_MANIFEST
            }
            Self::AsyncStateWithoutProtection { .. } => RefusalCode::ASYNC_STATE_WITHOUT_PROTECTION,
            Self::ProcessClockAcrossBoundary => RefusalCode::PROCESS_CLOCK_ACROSS_BOUNDARY,
            Self::IncarnationsNotFromStore => RefusalCode::INCARNATIONS_NOT_FROM_STORE,
            Self::UnknownVariant { .. } => RefusalCode::UNKNOWN_VARIANT,
            Self::WrongAnswerNamesTooLong { .. } => RefusalCode::WRONG_ANSWER_NAMES_TOO_LONG,
            Self::WrongAnswerDeclarationIncoherent { .. } => {
                RefusalCode::WRONG_ANSWER_DECLARATION_INCOHERENT
            }
            Self::ExecutionBufferMalformed { .. }
            | Self::ExecutionCopyOutOfRange { .. }
            | Self::ExecutionOutputUnaccounted { .. } => RefusalCode::EXECUTION_IO_MALFORMED,
            Self::Bridged { code, .. } => *code,
        }
    }

    /// The status a refusal crosses back as. There is no arm producing `Status::OK`.
    ///
    /// One arm per variant and no wildcard, for the same reason [`Self::code`] has none — and this
    /// one is the sharper of the two. `#[non_exhaustive]` is inert inside the crate that defines
    /// the enum, so a `_ => Status::INVALID` here would give every refusal added afterwards the
    /// most retryable-looking answer the ABI has, silently: a new security-class refusal would
    /// cross as `INVALID` rather than `DENIED`, and nothing would say so.
    #[must_use]
    pub const fn status(&self) -> Status {
        match self {
            Self::PluginPanicked { .. } => Status::PANIC,
            Self::PluginRefused { status, .. } => *status,
            Self::NotAcceptingWork { .. } | Self::LifecycleOutOfOrder { .. } => Status::DRAINING,
            Self::UnloadWithActiveResources { .. } => Status::BUSY,
            Self::StaleGeneration { .. } => Status::STALE_GENERATION,
            Self::WorkerLost { .. } | Self::DeviceFenced { .. } => Status::DEVICE_LOST,
            Self::SecurityContextAltered { .. } | Self::TenantAltered { .. } => Status::DENIED,
            Self::AbiVersionMismatch { .. }
            | Self::StructSizeMismatch { .. }
            | Self::ExtensionVersionMismatch { .. }
            | Self::UnknownExtension { .. } => Status::VERSION_MISMATCH,
            Self::CapabilityWithoutGroup { .. }
            | Self::CapabilityWithoutFunction { .. }
            | Self::GroupWithoutCapability { .. }
            | Self::LateUnsupported { .. }
            | Self::DedupeForNonDedupeKind { .. } => Status::UNSUPPORTED,
            // Everything below is a malformed or dishonest answer from the far side, which is what
            // `INVALID` means. Written out rather than wildcarded.
            Self::Device(_)
            | Self::Core(_)
            | Self::StatePoisoned
            | Self::UnknownStatus { .. }
            | Self::MissingOutput { .. }
            | Self::SchemaNameTooLong { .. }
            | Self::MalformedBuffer { .. }
            | Self::NonFiniteSpeechLatents
            | Self::DynamicInstanceIdInNegotiation
            | Self::ProfileIdentityMismatch { .. }
            | Self::ProfileNotAllowlisted
            | Self::BindCarriesExactRequirement
            | Self::ExecuteWithoutPreconditions { .. }
            | Self::PreconditionsCached { .. }
            | Self::PreconditionDigestCached(_)
            | Self::MaintenanceCommitOnExecutePath
            | Self::RelocationChangedExecutable
            | Self::BridgeProtocol { .. }
            | Self::DurabilityProofMissing
            | Self::DurabilityProofForAnotherManifest
            | Self::AsyncStateWithoutProtection { .. }
            | Self::ProcessClockAcrossBoundary
            | Self::IncarnationsNotFromStore
            | Self::UnknownVariant { .. }
            | Self::ExecutionBufferMalformed { .. }
            | Self::ExecutionCopyOutOfRange { .. }
            | Self::ExecutionOutputUnaccounted { .. }
            | Self::WrongAnswerNamesTooLong { .. }
            | Self::WrongAnswerDeclarationIncoherent { .. } => Status::INVALID,
            // The far side's own status, carried rather than flattened.
            Self::Bridged { status, .. } => *status,
        }
    }
}

impl fmt::Display for PluginRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Device(error) => write!(formatter, "{error}"),
            Self::Core(error) => write!(formatter, "{error}"),
            Self::StatePoisoned => {
                formatter.write_str("the backend lifecycle is poisoned and admits nothing")
            }
            Self::DeviceFenced { function } => write!(
                formatter,
                "{function} names a lost device: that device is fenced, and the session's other \
                 devices keep serving"
            ),
            Self::AbiVersionMismatch {
                supported,
                declared,
            } => write!(
                formatter,
                "the plugin declares ABI {declared} and this build implements {supported}"
            ),
            Self::StructSizeMismatch {
                table,
                expected,
                declared,
            } => write!(
                formatter,
                "{table} declares {declared} bytes and this version defines {expected}"
            ),
            Self::ExtensionVersionMismatch {
                extension,
                supported,
                declared,
            } => write!(
                formatter,
                "extension {extension} is version {declared} and this build implements {supported}"
            ),
            Self::UnknownExtension { extension } => {
                write!(formatter, "extension {extension} is not registered")
            }
            Self::CapabilityWithoutGroup { group, capability } => write!(
                formatter,
                "{capability} is declared and the {group} group is absent"
            ),
            Self::CapabilityWithoutFunction {
                group,
                function,
                capability,
            } => write!(
                formatter,
                "{capability} is declared and {group}.{function} is a null pointer"
            ),
            Self::GroupWithoutCapability { group } => write!(
                formatter,
                "the {group} group is present and no declared capability admits it"
            ),
            Self::LateUnsupported { group, function } => write!(
                formatter,
                "{group}.{function} answered unsupported after the path was activated"
            ),
            Self::PluginPanicked { function } => {
                write!(formatter, "the plugin panicked inside {function}")
            }
            Self::PluginRefused { function, status } => {
                write!(formatter, "{function} answered {status}")
            }
            Self::UnknownStatus { raw } => write!(formatter, "status {raw} is not defined"),
            Self::MissingOutput { function } => {
                write!(formatter, "{function} answered ok and wrote no output")
            }
            Self::SchemaNameTooLong { length } => {
                write!(
                    formatter,
                    "a schema name of {length} bytes does not fit the wire form of a content hash"
                )
            }
            Self::MalformedBuffer { function } => {
                write!(formatter, "{function} was handed a buffer it cannot read")
            }
            Self::NonFiniteSpeechLatents => formatter.write_str(
                "prefill_speech was handed a prompt whose latents hold a number that is not finite (NaN or infinity)",
            ),
            Self::WrongAnswerNamesTooLong { required, limit } => write!(
                formatter,
                "the wrong-answer declaration needs {required} bytes of probe names and this ABI \
                 version lends {limit}"
            ),
            Self::WrongAnswerDeclarationIncoherent {
                declared,
                probe_count,
                named,
            } => write!(
                formatter,
                "a wrong-answer declaration of declared={declared} states {probe_count} admitted \
                 probes and names {named}"
            ),
            Self::DynamicInstanceIdInNegotiation => {
                formatter.write_str("negotiation was handed a dynamic instance identity")
            }
            Self::ProfileIdentityMismatch { field } => {
                write!(formatter, "the profile differs in its {field:?}")
            }
            Self::ProfileNotAllowlisted => formatter.write_str("the profile is not allowlisted"),
            Self::BindCarriesExactRequirement => {
                formatter.write_str("bind carried an exact requirement")
            }
            Self::ExecuteWithoutPreconditions { missing } => {
                write!(formatter, "execute carried no {missing:?}")
            }
            Self::PreconditionsCached { expected, observed } => write!(
                formatter,
                "the plugin answered submission {expected} with the preconditions of {observed}"
            ),
            Self::PreconditionDigestCached(mismatch) => write!(
                formatter,
                "the plugin answered submission {} with precondition digest {} instead of {}",
                mismatch.submission_intent,
                HexDigest(&mismatch.observed.digest),
                HexDigest(&mismatch.expected.digest)
            ),
            Self::MaintenanceCommitOnExecutePath => {
                formatter.write_str("a maintenance commit was sent down the execute path")
            }
            Self::RelocationChangedExecutable => {
                formatter.write_str("an exact relocation changed the executable handle")
            }
            Self::NotAcceptingWork { phase } => {
                write!(formatter, "the backend is {phase} and takes no work")
            }
            Self::LifecycleOutOfOrder { from, to } => {
                write!(formatter, "{from} does not transition to {to}")
            }
            Self::UnloadWithActiveResources { held, count } => {
                write!(formatter, "unload with {count} active {held:?}")
            }
            Self::StaleGeneration { expected, observed } => write!(
                formatter,
                "generation {observed} is fenced; the live generation is {expected}"
            ),
            Self::WorkerLost { incarnation } => {
                write!(formatter, "worker incarnation {incarnation} is gone")
            }
            Self::BridgeProtocol { defect } => write!(formatter, "the bridge read {defect:?}"),
            Self::SecurityContextAltered { expected, observed } => write!(
                formatter,
                "the security context changed from {expected} to {observed} in transit"
            ),
            Self::TenantAltered { expected, observed } => write!(
                formatter,
                "the tenant changed from {expected} to {observed} in transit"
            ),
            Self::DedupeForNonDedupeKind { kind } => write!(
                formatter,
                "{kind} is not declared query+dedupe and cannot be dispatched deduplicated"
            ),
            Self::DurabilityProofMissing => {
                formatter.write_str("the write succeeded and proved no durability")
            }
            Self::DurabilityProofForAnotherManifest => {
                formatter.write_str("the durability proof names another manifest")
            }
            Self::AsyncStateWithoutProtection { missing } => {
                write!(
                    formatter,
                    "the asynchronous state operation returned no {missing:?}"
                )
            }
            Self::ProcessClockAcrossBoundary => {
                formatter.write_str("a process clock reading crossed the boundary as a time")
            }
            Self::IncarnationsNotFromStore => {
                formatter.write_str("the recoverable incarnations came from host configuration")
            }
            Self::UnknownVariant { subject } => {
                write!(
                    formatter,
                    "{subject:?} does not name a variant of this build"
                )
            }
            Self::ExecutionBufferMalformed { buffer } => write!(
                formatter,
                "execution buffer for allocation {} at {}+{} slot {} access {} is not usable",
                buffer.allocation, buffer.offset, buffer.length, buffer.slot, buffer.access
            ),
            Self::ExecutionCopyOutOfRange {
                allocation,
                offset,
                length,
                allocation_length,
            } => write!(
                formatter,
                "a copy of {length} bytes at {offset} does not fit allocation {allocation} of {allocation_length} bytes"
            ),
            Self::ExecutionOutputUnaccounted { offered, reported } => write!(
                formatter,
                "the plugin reported {reported} output bytes for {offered} bytes of declared output"
            ),
            Self::Bridged { code, status } => {
                write!(formatter, "the worker refused with {code} ({status})")
            }
        }
    }
}

impl Error for PluginRefusal {}
