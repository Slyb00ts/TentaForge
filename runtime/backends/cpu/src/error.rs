// =============================================================================
// File: error.rs
// Description: Every way this backend refuses, the class (and so the status) each one crosses C as and
//              how its group 39 code is found (ADR-0069 step 1). Nothing here maps to `Unsupported`: a
//              capability this backend declared is a path it has.
// Example: CpuRefusal::UnknownHandle(HandleKind::Device).status()
// =============================================================================

use std::fmt;
use tenta_device::plugin::error::ActiveResource;
use tenta_device::plugin::lifecycle::LifecyclePhase;
use tenta_device::plugin::refusal::{BackendRefusal, ReasonRule, RefusalClass};
use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
use tenta_device::plugin::status::Status;

/// Which kind of opaque handle was not this backend's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandleKind {
    Backend,
    Device,
    Queue,
    Event,
    Executable,
    State,
    Allocation,
}

impl HandleKind {
    /// Every kind, so the status table below can be checked over all of them rather than over the
    /// ones somebody remembered.
    pub const ALL: [Self; 7] = [
        Self::Backend,
        Self::Device,
        Self::Queue,
        Self::Event,
        Self::Executable,
        Self::State,
        Self::Allocation,
    ];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Backend => "backend",
            Self::Device => "device",
            Self::Queue => "queue",
            Self::Event => "event",
            Self::Executable => "executable",
            Self::State => "state",
            Self::Allocation => "allocation",
        }
    }
}

impl fmt::Display for HandleKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// What was wrong with a `BackendSubmitIdentity`.
///
/// Named one by one rather than collapsed into "bad identity", because the three are three
/// different bugs on the caller's side and a log that says "denied" for all of them is a log
/// nobody can act on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdentityDefect {
    /// The declared `struct_size` is not the size this build defines.
    StructSize,
    /// A submission with no intent. Zero is the absence of an intent, not an intent.
    MissingIntent,
    /// The security envelope is not the one the device was opened under.
    SecurityContext,
    /// The tenant is not the one the device was opened under.
    Tenant,
}

impl IdentityDefect {
    pub const ALL: [Self; 4] = [
        Self::StructSize,
        Self::MissingIntent,
        Self::SecurityContext,
        Self::Tenant,
    ];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::StructSize => "struct-size",
            Self::MissingIntent => "missing-intent",
            Self::SecurityContext => "security-context",
            Self::Tenant => "tenant",
        }
    }
}

/// Why a region could not be admitted or executed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapeDefect {
    /// Zero rows, or zero elements in a row.
    Empty,
    /// More elements than this backend will accept in one row.
    TooLarge,
    /// A stride of zero, which would read one element as many.
    ZeroStride,
    /// An odd rotary dimension: the operator is defined on adjacent complex pairs.
    OddRotaryDimension,
    /// A quantized row whose element count is not a whole number of blocks.
    PartialQuantBlock,
    /// A ragged step that would erase a row completely.
    RaggedStepPastRow,
}

impl ShapeDefect {
    pub const ALL: [Self; 6] = [
        Self::Empty,
        Self::TooLarge,
        Self::ZeroStride,
        Self::OddRotaryDimension,
        Self::PartialQuantBlock,
        Self::RaggedStepPastRow,
    ];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::TooLarge => "too-large",
            Self::ZeroStride => "zero-stride",
            Self::OddRotaryDimension => "odd-rotary-dimension",
            Self::PartialQuantBlock => "partial-quant-block",
            Self::RaggedStepPastRow => "ragged-step-past-row",
        }
    }
}

/// Every refusal this backend raises.
///
/// `#[non_exhaustive]` is deliberately absent: the set is closed inside this crate and
/// [`CpuRefusal::ALL_SHAPES`] enumerates it so the status mapping can be checked over all of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CpuRefusal {
    /// A handle this backend never issued, or one it has already released.
    UnknownHandle(HandleKind),
    /// A handle from an incarnation that is gone.
    StaleGeneration { expected: u64, observed: u64 },
    /// The submission identity did not belong to this device's context.
    Identity(IdentityDefect),
    /// The backend is draining or further along, and takes no new work.
    NotAcceptingWork(LifecyclePhase),
    /// A lifecycle transition that is not the next one.
    LifecycleOutOfOrder,
    /// Something is still outstanding, so this cannot go away yet.
    StillHeld(HandleKind),
    /// A lifecycle step asked for while a request, a lease or a callback is still outstanding.
    ///
    /// A separate variant from [`CpuRefusal::StillHeld`] rather than a mapping onto one, because
    /// `ActiveResource` and `HandleKind` are two vocabularies and translating between them would be
    /// a table kept in agreement by hand.
    StillHeldResource(ActiveResource),
    /// A pointer that must not be null was null, or a struct declared the wrong size.
    MalformedStruct(&'static str),
    /// A content address that names no region in this backend's catalogue.
    UnknownRegion,
    /// An artifact whose hash does not match the content address declared with it.
    ArtifactHashMismatch,
    /// A shape this backend does not accept.
    Shape(ShapeDefect),
    /// The allocation would take this backend past the total memory it declares.
    ///
    /// A distinct variant from [`CpuRefusal::Shape`]: `ShapeDefect::TooLarge` says the request is
    /// bigger than one allocation may ever be, and this says the request is fine and the device is
    /// full. Answering the same refusal for both would tell a caller to shrink a request that was
    /// never the problem.
    OutOfDeviceMemory,
    /// An input that is not a number. The operators are defined on numbers.
    NonFiniteInput,
    /// An output that stopped being a number. The operand scale was past what `f32` holds.
    NonFiniteOutput,
    /// A bind carrying an exact requirement, which belongs to one execute.
    BindCarriesExactRequirement,
    /// An execute without this submission's exact preconditions or publication contracts.
    ExecuteWithoutPreconditions,
    /// An executable that has never been bound, asked to execute.
    ExecutableNotBound,
    /// A block decoder refused the bytes.
    Numeric(tenta_quant::NumericError),
    /// An answer this ABI's out-parameter has no field for.
    ///
    /// Not "the operation is unsupported" and not "the argument is wrong": the operation is one
    /// this backend could perform and the argument is fine, and the result would be unreachable to
    /// the caller once it was produced. Performing it anyway would create a resource nobody can
    /// name and nothing can retire, which is what `import_state` used to do. The payload names the
    /// function and the field that is missing, so the refusal reads as the gap report it is.
    UnaddressableAnswer(&'static str),
    /// A placement figure this backend does not have (ADR-0039, ABI 14 group 18).
    ///
    /// Either one the operating system did not give — a device whose page nobody measured is not
    /// reported as some other page — or one only a model engine could give: this backend runs no
    /// model, so no pool block of it has a cost and no working set of it a size. `INVALID`, the
    /// answer ADR-0039 gives a shape a backend does not run. The payload says which.
    PlacementUnanswered(&'static str),
}

impl CpuRefusal {
    /// Every refusal shape, one representative of each variant.
    ///
    /// The payloads are enumerated too, because the mapping to a status is a mapping of the whole
    /// value and a test over one representative per variant would not see a payload arm.
    #[must_use]
    pub fn all_shapes() -> Vec<Self> {
        let mut shapes = Vec::new();
        for kind in HandleKind::ALL {
            shapes.push(Self::UnknownHandle(kind));
            shapes.push(Self::StillHeld(kind));
        }
        shapes.push(Self::StaleGeneration {
            expected: 2,
            observed: 1,
        });
        for defect in IdentityDefect::ALL {
            shapes.push(Self::Identity(defect));
        }
        for phase in [
            LifecyclePhase::Active,
            LifecyclePhase::Draining,
            LifecyclePhase::Quiesced,
            LifecyclePhase::Released,
            LifecyclePhase::Detached,
        ] {
            shapes.push(Self::NotAcceptingWork(phase));
        }
        for resource in [
            ActiveResource::Request,
            ActiveResource::Lease,
            ActiveResource::Callback,
        ] {
            shapes.push(Self::StillHeldResource(resource));
        }
        shapes.push(Self::LifecycleOutOfOrder);
        shapes.push(Self::MalformedStruct("probe"));
        shapes.push(Self::UnknownRegion);
        shapes.push(Self::ArtifactHashMismatch);
        for defect in ShapeDefect::ALL {
            shapes.push(Self::Shape(defect));
        }
        shapes.push(Self::OutOfDeviceMemory);
        shapes.push(Self::NonFiniteInput);
        shapes.push(Self::NonFiniteOutput);
        shapes.push(Self::BindCarriesExactRequirement);
        shapes.push(Self::ExecuteWithoutPreconditions);
        shapes.push(Self::ExecutableNotBound);
        shapes.push(Self::Numeric(tenta_quant::NumericError::BlockDecode(
            tenta_quant::BlockDecodeDefect::InvalidReferenceAssociation,
        )));
        shapes.push(Self::UnaddressableAnswer("probe"));
        shapes.push(Self::PlacementUnanswered("probe"));
        shapes
    }

    /// **The class this refusal crosses C as** (ADR-0069 step 1, `tenta_device::plugin::refusal`);
    /// [`Self::status`] is its status.
    ///
    /// [`RefusalClass::Unsupported`] is not reachable from here and that is the point: chapter 34
    /// forbids a required operation answering `Unsupported` after the path has been activated, and
    /// the way to keep that promise is to have no arm that can produce it.
    /// `unsupported_is_unreachable` is the test that says so over every variant.
    #[must_use]
    pub const fn refusal_class(&self) -> RefusalClass {
        match self {
            Self::StaleGeneration { .. } => RefusalClass::StaleGeneration,
            Self::Identity(IdentityDefect::SecurityContext | IdentityDefect::Tenant) => {
                RefusalClass::Denied
            }
            Self::NotAcceptingWork(_) => RefusalClass::Draining,
            // A full device is a retryable condition, not a malformed request: the bytes another
            // allocation is holding are what stands in the way. The ABI has no out-of-memory
            // status, so `BUSY` is the closest true answer — recorded as a gap in
            // `evidence/TF-P02-028/abi-gaps.md` rather than rounded to `INVALID`, which would tell
            // the caller to change a request that was never wrong.
            Self::StillHeld(_) | Self::StillHeldResource(_) | Self::OutOfDeviceMemory => {
                RefusalClass::Busy
            }
            Self::UnknownHandle(_)
            | Self::Identity(IdentityDefect::StructSize | IdentityDefect::MissingIntent)
            | Self::LifecycleOutOfOrder
            | Self::MalformedStruct(_)
            | Self::UnknownRegion
            | Self::ArtifactHashMismatch
            | Self::Shape(_)
            | Self::NonFiniteInput
            | Self::NonFiniteOutput
            | Self::BindCarriesExactRequirement
            | Self::ExecuteWithoutPreconditions
            | Self::ExecutableNotBound
            | Self::Numeric(_)
            // No status in this ABI says "the boundary cannot carry the answer". `INVALID` is the
            // closest true one — the call as made cannot be completed — and the distance between
            // that and what happened is recorded as a gap rather than papered over.
            | Self::UnaddressableAnswer(_)
            // A figure this backend does not have: the call as made cannot be answered here, and
            // ADR-0039 names `INVALID` as the refusal of a shape a backend does not run.
            | Self::PlacementUnanswered(_) => RefusalClass::Invalid,
        }
    }

    /// The status this refusal crosses C as: its class's ([`Self::refusal_class`]).
    #[must_use]
    pub const fn status(&self) -> Status {
        self.refusal_class().status()
    }

    /// **How this refusal's group 39 code is found** (ABI 42): the caller's handle, order, phase,
    /// identity, struct or call leaves the device's record as it was; a full device is memory; every
    /// other refusal is read off its own sentence.
    #[must_use]
    pub const fn reason_rule(&self) -> ReasonRule {
        match self {
            // The caller's: a handle, a generation, an identity, a phase, an order, a struct, a
            // resource it still holds, a call without its preconditions.
            Self::UnknownHandle(_)
            | Self::StaleGeneration { .. }
            | Self::Identity(_)
            | Self::NotAcceptingWork(_)
            | Self::LifecycleOutOfOrder
            | Self::StillHeld(_)
            | Self::StillHeldResource(_)
            | Self::MalformedStruct(_)
            | Self::BindCarriesExactRequirement
            | Self::ExecuteWithoutPreconditions
            | Self::ExecutableNotBound => ReasonRule::NoRecord,
            // The machine does not have the memory: its sentence names `MemAvailable`, not a word.
            Self::OutOfDeviceMemory => ReasonRule::Fixed(Reason::MEMORY),
            Self::UnknownRegion
            | Self::ArtifactHashMismatch
            | Self::Shape(_)
            | Self::NonFiniteInput
            | Self::NonFiniteOutput
            | Self::Numeric(_)
            | Self::UnaddressableAnswer(_)
            | Self::PlacementUnanswered(_) => ReasonRule::Worded(Reason::OTHER),
        }
    }
}

impl BackendRefusal for CpuRefusal {
    fn class(&self) -> RefusalClass {
        self.refusal_class()
    }

    fn reason_rule(&self) -> ReasonRule {
        Self::reason_rule(self)
    }

    fn write_detail(&self, out: &mut dyn fmt::Write) -> fmt::Result {
        write!(out, "{self}")
    }
}

impl fmt::Display for CpuRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownHandle(kind) => write!(formatter, "unknown {kind} handle"),
            Self::StaleGeneration { expected, observed } => write!(
                formatter,
                "handle of generation {observed}, live generation is {expected}"
            ),
            Self::Identity(defect) => write!(formatter, "submit identity: {}", defect.name()),
            Self::NotAcceptingWork(phase) => write!(formatter, "not accepting work in {phase}"),
            Self::LifecycleOutOfOrder => formatter.write_str("lifecycle transition out of order"),
            Self::StillHeld(kind) => write!(formatter, "{kind} is still held"),
            Self::StillHeldResource(resource) => {
                write!(formatter, "a {resource:?} is still outstanding")
            }
            Self::MalformedStruct(name) => write!(formatter, "malformed struct: {name}"),
            Self::UnknownRegion => formatter.write_str("no region has that content address"),
            Self::ArtifactHashMismatch => {
                formatter.write_str("artifact hash does not match the content address")
            }
            Self::Shape(defect) => write!(formatter, "shape: {}", defect.name()),
            Self::OutOfDeviceMemory => {
                formatter.write_str(
                    "the allocation would leave the machine less than the CPU's resident reserve \
                     (MemAvailable less max(vm.min_free_kbytes, MemTotal / 16, 2 GiB) and every unbacked promise)",
                )
            }
            Self::NonFiniteInput => formatter.write_str("an input is not a number"),
            Self::NonFiniteOutput => formatter.write_str("an output is not a number"),
            Self::BindCarriesExactRequirement => {
                formatter.write_str("bind carries an exact requirement")
            }
            Self::ExecuteWithoutPreconditions => {
                formatter.write_str("execute without preconditions or publication contracts")
            }
            Self::ExecutableNotBound => formatter.write_str("the executable was never bound"),
            Self::Numeric(cause) => write!(formatter, "numeric: {cause}"),
            Self::UnaddressableAnswer(what) => {
                write!(formatter, "the ABI has no field for this answer: {what}")
            }
            Self::PlacementUnanswered(why) => write!(formatter, "placement unanswered: {why}"),
        }
    }
}

impl std::error::Error for CpuRefusal {}

impl From<tenta_quant::NumericError> for CpuRefusal {
    fn from(cause: tenta_quant::NumericError) -> Self {
        Self::Numeric(cause)
    }
}

/// The result every fallible operation of this backend returns.
pub type CpuResult<T> = Result<T, CpuRefusal>;
