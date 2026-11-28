// =============================================================================
// File: error.rs
// Description: Every refusal this crate can produce, each carrying its reason as data.
// Example: KernelRefusal::UnsupportedKernel { key, reason: UnsupportedKernelReason::NoRegisteredVariant }
// =============================================================================

//! There is no `Other`, no `Unknown`, no `Default` and no catch-all variant. A refusal nobody has
//! named yet must not decode as one somebody already handles — and in this crate, where the
//! refusals are the product, a catch-all would let a kernel selection that failed for an
//! unanticipated reason be handled as one that failed for an anticipated one.

use crate::abi::AbiKind;
use crate::cost::CostComponent;
use crate::key::KernelKey;
use crate::trust::TrustClause;
use std::error::Error;
use std::fmt;
use tenta_core_types::{ContentHash, CoreError, Unsupported};
use tenta_device::error::DeviceError;
use tenta_quant::NumericError;

/// The result every fallible entry point of this crate returns.
pub type KernelResult<T> = Result<T, KernelRefusal>;

/// Why an exactly-keyed request has no kernel.
///
/// Every variant is a *reason*, never a bare "no". Invariant 9 requires lack of support to be
/// handleable by a planner, and a planner cannot handle a boolean.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum UnsupportedKernelReason {
    /// Nothing is registered under this exact key. There is no nearest shape class, no compatible
    /// dtype, no similar layout and no kernel with another capability mask.
    NoRegisteredVariant,
    /// A kernel is registered under this key and the live device did not declare a capability the
    /// kernel requires. A declared capability is not an execution path, and an undeclared one is
    /// certainly not.
    CapabilityNotDeclared(Unsupported),
    /// The kernel itself answered that it cannot run in this context.
    KernelDeclined(Box<crate::support::UnsupportedContext>),
    // There is deliberately no `ArtifactRefused` here. Selection and artifact admission are two
    // paths in this crate and nothing joins them yet: a `KernelDescriptor` carries a
    // `CodegenArtifactDescriptor`, not an `NpuArtifactManifest`, and `TrustStore::admit` needs a
    // manifest. A variant no code can construct is a promise, so the promise was removed and the
    // gap written down instead — see `## Out of scope` of `TF-P02-010`, which names the card that
    // loads artifacts on the execution path.
}

/// Why an artifact is not loadable. Every one of these is a fail-closed path with a test.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ArtifactRefusal {
    /// The payload does not hash to what the manifest says it does.
    PayloadChecksumMismatch,
    /// The payload is shorter than the manifest declares.
    PayloadTruncated { declared: u64, found: u64 },
    /// The manifest does not hash to the canonical hash it carries.
    ManifestHashMismatch,
    /// The signature does not verify over the declared scope.
    SignatureInvalid,
    /// `ExternalBinaryPackage` with no producer on the allowlist, or no distribution policy.
    ExternalPackageNotAllowed,
    /// The shape class asked for is not one the artifact declares it covers.
    ShapeClassOutsideArtifact,
    /// The artifact declares no adapter path kind matching the live path.
    AdapterPathKindMismatch,
    /// One of the four ABIs does not match.
    AbiMismatch {
        kind: AbiKind,
        required: u32,
        offered: u32,
    },
    /// The firmware on this machine is outside the range the artifact declares.
    FirmwareOutOfRange { found: u32 },
    /// The driver on this machine is outside the range the artifact declares.
    DriverOutOfRange { found: u32 },
    /// The architecture the artifact was built for is not this one.
    ArchitectureMismatch,
    /// The binding schema hash the artifact declares is not the one in use.
    BindingSchemaMismatch,
    /// A clause of the trust policy refused, with an audit record written.
    Trust(TrustClause),
    /// The relocation table is not internally consistent: an offset, a length or a target that
    /// does not lie inside the payload.
    RelocationOutOfBounds { at: usize },
    /// An intermediate module format declared relocations.
    ///
    /// Its own refusal rather than a borrowed one: the driver has not linked the module yet, so a
    /// table of patch sites describes something that does not exist. That is a different defect
    /// from a patch site running past the payload, and an operator counting refusals by clause has
    /// to be able to tell the two apart.
    IntermediateModuleDeclaresRelocations { declared: usize },
}

/// What a spelling that this build does not know was a spelling *of*.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum VariantSubject {
    Target,
    ModuleFormat,
    ShapeClass,
    ExecutionMode,
    ArtifactSource,
    SignatureAlgorithm,
    AdapterPathKind,
    StateAccessOperation,
    StateEncodingPhase,
    StateLayoutClass,
    HardwareIdentity,
}

impl VariantSubject {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Target => "target",
            Self::ModuleFormat => "module-format",
            Self::ShapeClass => "shape-class",
            Self::ExecutionMode => "execution-mode",
            Self::ArtifactSource => "artifact-source",
            Self::SignatureAlgorithm => "signature-algorithm",
            Self::AdapterPathKind => "adapter-path-kind",
            Self::StateAccessOperation => "state-access-operation",
            Self::StateEncodingPhase => "state-encoding-phase",
            Self::StateLayoutClass => "state-layout-class",
            Self::HardwareIdentity => "hardware-identity",
        }
    }
}

impl fmt::Display for VariantSubject {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What is wrong with a key draft.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum KeyDefect {
    /// A region with no operation has no semantics to key on.
    EmptyOperation,
    /// A kernel that reads nothing and writes nothing is not a kernel.
    ///
    /// One side alone may legitimately be empty: a source operation — a token input, an embedding
    /// gather, `fill_u32` — has no tensor operand, and a pure state append has no SSA result. Both
    /// empty is a region that does nothing.
    NoTypesAtAll,
    /// A kernel over no physical layout has nothing to read.
    EmptyLayouts,
    /// The same state access profile twice.
    DuplicateStateAccess,
}

/// Every refusal of this crate.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum KernelRefusal {
    Core(CoreError),
    Numeric(Box<NumericError>),
    Device(Box<DeviceError>),
    Plan(Box<tenta_plan::PlanRefusal>),
    Ir(Box<tenta_ir::Refusal>),

    /// No kernel for this exact key, with the reason.
    UnsupportedKernel {
        key: Box<KernelKey>,
        reason: UnsupportedKernelReason,
    },
    /// A kernel is already registered under this exact key. The registry is not updated in place.
    DuplicateKernel {
        key: Box<KernelKey>,
    },
    /// Two different keys produced the same digest. The registry compares fields after the lookup,
    /// so this is a finding rather than a silent substitution.
    KeyDigestCollision {
        digest: ContentHash,
    },
    /// A key draft that is not a key.
    MalformedKey {
        defect: KeyDefect,
    },
    /// A version range whose end is below its start. It would admit nothing and read as a range.
    MalformedVersionRange {
        lowest: u32,
        highest: u32,
    },
    /// A spelling this build does not know. Never a default: the spelling is not echoed back.
    UnknownVariant {
        subject: VariantSubject,
    },

    /// A cost sum that does not fit, naming the component it overflowed at.
    CostOverflow {
        component: CostComponent,
    },

    /// The region names an operation the module does not contain.
    OperationNotInModule {
        op: u32,
    },
    /// The selector was handed a region whose operations it could not read.
    RegionNotInModule {
        region: u32,
    },

    /// The artifact is not loadable.
    UnsupportedArtifact(Box<ArtifactRefusal>),
    /// A publication was asked for an artifact whose staging was never sealed.
    ArtifactNotSealed,
    /// Something is already published under this identity. A publication never overwrites.
    ArtifactAlreadyPublished,
    /// A read of an artifact that is not published — including one whose write was interrupted.
    ArtifactNotPublished,

    /// A cluster peer offered an artifact under a descriptor that is not identical.
    ClusterDescriptorMismatch,

    /// The JIT path is disabled on this platform and a JIT kernel was asked for.
    JitDisabled,
    /// Executable memory was asked to be written, or writable memory asked to be entered.
    CodePermissionViolation {
        required: crate::cpu::CodePermissions,
        held: crate::cpu::CodePermissions,
    },

    /// An autotuning answer was offered for a configuration it was not measured on. The variant is
    /// here rather than in `tenta-autotune` because the selector is the consumer that refuses.
    AutotuneAnswerDoesNotDescribeRequest,
    /// A variant was chosen that the registry never produced as a legal candidate.
    CandidateOutsideLegalSet,
}

impl From<CoreError> for KernelRefusal {
    fn from(error: CoreError) -> Self {
        Self::Core(error)
    }
}

impl From<NumericError> for KernelRefusal {
    fn from(error: NumericError) -> Self {
        Self::Numeric(Box::new(error))
    }
}

impl From<DeviceError> for KernelRefusal {
    fn from(error: DeviceError) -> Self {
        Self::Device(Box::new(error))
    }
}

impl From<tenta_ir::Refusal> for KernelRefusal {
    fn from(refusal: tenta_ir::Refusal) -> Self {
        Self::Ir(Box::new(refusal))
    }
}

impl From<tenta_plan::PlanRefusal> for KernelRefusal {
    fn from(refusal: tenta_plan::PlanRefusal) -> Self {
        Self::Plan(Box::new(refusal))
    }
}

impl fmt::Display for KernelRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(error) => write!(formatter, "{error}"),
            Self::Numeric(error) => write!(formatter, "{error}"),
            Self::Device(error) => write!(formatter, "{error}"),
            Self::Plan(refusal) => write!(formatter, "{refusal}"),
            Self::Ir(refusal) => write!(formatter, "{refusal:?}"),
            Self::UnsupportedKernel { reason, .. } => {
                write!(formatter, "no kernel for this exact key: {reason:?}")
            }
            Self::DuplicateKernel { .. } => {
                formatter.write_str("a kernel is already registered under this exact key")
            }
            Self::KeyDigestCollision { digest } => {
                write!(formatter, "two keys share the digest {digest}")
            }
            Self::MalformedKey { defect } => write!(formatter, "malformed kernel key: {defect:?}"),
            Self::MalformedVersionRange { lowest, highest } => {
                write!(
                    formatter,
                    "version range {lowest}..={highest} admits nothing"
                )
            }
            Self::UnknownVariant { subject } => write!(formatter, "unknown {subject}"),
            Self::CostOverflow { component } => {
                write!(formatter, "cost overflow at {component}")
            }
            Self::OperationNotInModule { op } => {
                write!(
                    formatter,
                    "the region names operation {op}, absent from the module"
                )
            }
            Self::RegionNotInModule { region } => {
                write!(formatter, "region {region} is not in the module")
            }
            Self::UnsupportedArtifact(refusal) => {
                write!(formatter, "artifact refused: {refusal:?}")
            }
            Self::ArtifactNotSealed => formatter.write_str("the artifact staging was never sealed"),
            Self::ArtifactAlreadyPublished => {
                formatter.write_str("an artifact is already published under this identity")
            }
            Self::ArtifactNotPublished => {
                formatter.write_str("no artifact is published under this identity")
            }
            Self::ClusterDescriptorMismatch => {
                formatter.write_str("the peer's codegen descriptor is not identical")
            }
            Self::JitDisabled => formatter.write_str("the JIT path is disabled on this platform"),
            Self::CodePermissionViolation { required, held } => {
                write!(
                    formatter,
                    "code is {held} and the operation requires {required}"
                )
            }
            Self::AutotuneAnswerDoesNotDescribeRequest => {
                formatter.write_str("the autotuning answer was measured on another configuration")
            }
            Self::CandidateOutsideLegalSet => {
                formatter.write_str("the chosen candidate is outside the legal set")
            }
        }
    }
}

impl Error for KernelRefusal {}
