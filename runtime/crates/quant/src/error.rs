// =============================================================================
// File: error.rs
// Description: Every refusal the numeric contract layer can produce, with the defect carried as
//              data rather than as a sentence.
// Example: NumericStorageDescriptor::validate(draft)?
// =============================================================================

use crate::descriptor::NumericRole;
use crate::quant_spec::QuantSpecId;
use crate::registry::{
    RegisteredSemanticId, SemanticKind, SemanticName, SemanticNamespace, SemanticVersion,
};
use std::error::Error;
use std::fmt;
use tenta_core_types::{ContentHash, CoreError};

/// The result every fallible entry point of the numeric layer returns.
pub type NumericResult<T> = Result<T, NumericError>;

/// Why a storage descriptor's fields do not describe one format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DescriptorDefect {
    ZeroStorageBits,
    StorageWidthOutOfRange,
    /// The sign, exponent and mantissa do not add up to the declared width. A float that does not
    /// fit its own width is not a float anybody can decode.
    FloatWidthMismatch,
    UnsignedFloat,
    ZeroWidthExponent,
    ZeroWidthScale,
    /// The stored code of a lookup format is an index, and an index has no sign.
    SignedLookupIndex,
    /// A microscaled format without the block its scale is shared over is not microscaled.
    MicroscaledWithoutBlock,
    MicroscaledWithoutScale,
    ExponentOnNonFloatCode,
    EmptyBlockShape,
}

/// Why a storage, compute and accumulator combination cannot be used together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TripleDefect {
    /// An accumulator narrower than the compute type cannot hold what it accumulates.
    AccumulatorNarrowerThanCompute,
    /// An integer accumulator cannot accumulate floating products.
    FloatComputeIntegerAccumulator,
    GroupSizeLayoutMismatch,
    /// The format fixes its block and the spec asked for another one.
    BlockShapeMismatch,
    ScaleLayoutMismatch,
    ZeroPointMismatch,
    /// A floating format has no zero point to offset.
    ZeroPointOnFloatStorage,
}

/// Why the clauses of a numeric contract contradict each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ContractDefect {
    StochasticRoundingWithoutRng,
    FastMathContradictsNanBehaviour,
    FastMathContradictsSubnormalBehaviour,
    FastMathContradictsReductionOrder,
    /// A bounded tolerance with no bound bounds nothing.
    EmptyTolerance,
    /// A threshold that is not a finite non-negative number lets every comparison pass.
    NonNumericTolerance,
    /// `Deterministic` without a batch-invariant kernel and without a strategy that removes the
    /// dependence on batch composition.
    DeterministicWithoutBatchInvariance,
    DeterministicWithUnconstrainedReduction,
    /// A step that resamples on replay cannot promise the same answer twice.
    DeterministicWithFreshRngDraw,
    /// Reference semantics with a degree of freedom in them are not a reference.
    ReferenceModeIsAmbiguous,
}

/// Which element of a registered `Custom` semantics was missing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MissingSemanticElement {
    SchemaHash,
    Verifier,
    ReferenceImplementation,
    Effects,
    Serialization,
    LoweringRule,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarDecodeDefect {
    UnsupportedRepresentation,
    InvalidReferenceAssociation,
    RangeOverflow,
    RangeOutOfBounds,
    CounterOverflow,
    ElementLimit,
    InputByteLimit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiteralCodebookDefect {
    EntryLimit,
    LaneLimit,
    ValueLimit,
    ByteLimit,
    ArithmeticOverflow,
    RawLengthMismatch,
    RoleMismatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockProfileDefect {
    GridIndexFieldLimit,
    GridIndexBitLimit,
    GridOutputLaneLimit,
    GridScaleBitLimit,
    GridAuxiliaryFieldLimit,
    GridAuxiliaryBitLimit,
    GridAuxiliaryAssignmentLimit,
    GridLookupLimit,
    GridDescriptorLimit,
    ScaleLookupFieldLimit,
    ScaleLookupBitLimit,
    ScaleLookupAssignmentLimit,
    ScaleLookupLimit,
    ScaleLookupBitmapLength,
    ScaleLookupBitmapUnusedBits,
    ScaleLookupNoAdmittedIndex,
    ZeroElements,
    ElementLimit,
    InvalidCodeWidth,
    BlockByteRange,
    BlockByteLimit,
    CodeBitPositionLimit,
    MapPositionCountOverflow,
    ScaleRangeOverflow,
    ScaleRangeOutOfBounds,
    AddendRangeOverflow,
    AddendRangeOutOfBounds,
    ScaleAddendOverlap,
    AddendCodeOverlap,
    MapShapeMismatch,
    BitPositionOutOfBounds,
    DuplicateBitPosition,
    ScaleCodeOverlap,
    InvalidIntegerBias,
    ReferenceAssociation,
    RoleMismatch,
    InvalidParameterWidth,
    InvalidGridMultiplier,
    EmptyParameters,
    ParameterCountOverflow,
    ParameterEntryLimit,
    ParameterBitLimit,
    ParameterAssignmentLimit,
    ParameterMapShape,
    ParameterIndexOutOfBounds,
    ExactMultiplierLimit,
    ParameterFieldOverlap,
    ParameterBitOverlap,
}
/// Why an affine family body or an instance of one was refused (ADR-0012 amendment of
/// 2026-10-07).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AffineFamilyDefect {
    /// No code width, more than eight, out of order, repeated, or outside 1 to 8 bits.
    CodeWidths,
    /// No group, more than sixteen, out of order, repeated, zero or past 4096.
    Groups,
    /// A width and a group whose codes do not fill whole words.
    WordAlignment,
    /// No parameter scalar, more than three, or not in the standard order without repeats.
    Parameters,
    /// A parameter that is not the standard `fp32`, `fp16` or `bf16` body.
    ParameterReference,
    /// An output that is not the standard `fp32` body.
    OutputReference,
    /// Code words that are not 32 bits.
    WordWidth,
    /// Words or parameters that are not little-endian.
    WireOrder,
    RoleMismatch,
    /// A width, group or parameter scalar the family does not admit.
    InstanceOutsideFamily,
    /// Codes, scales or biases that are not the bytes of the output's whole groups.
    InputLength,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockDecodeDefect {
    UnsupportedReconstruction,
    InvalidReferenceAssociation,
    OrderMismatch,
    RangeOverflow,
    RangeOutOfBounds,
    OutputLengthMismatch,
    CounterOverflow,
    BlockLimit,
    InputByteLimit,
    OutputElementLimit,
    ForbiddenScaleIndex { field: u16, index: u8 },
}

/// Every refusal of the numeric contract layer.
///
/// `#[non_exhaustive]`, without a `Default` and without a catch-all: a refusal nobody has named
/// must not decode as one somebody already handles.
///
/// The registry payloads are boxed. A full semantic identity is a hundred and twenty bytes, and an
/// error type that large is paid for on every `Ok` of every function that can return it; the
/// refusal is the cold path and is the one that should carry the cost.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NumericError {
    ScalarDecode(ScalarDecodeDefect),
    LiteralCodebook(LiteralCodebookDefect),
    BlockProfile(BlockProfileDefect),
    BlockDecode(BlockDecodeDefect),
    AffineFamily(AffineFamilyDefect),
    /// A refusal from the crate underneath, carried rather than flattened.
    Core(CoreError),
    MalformedSemanticSegment,
    UnknownSemantic {
        id: Box<RegisteredSemanticId>,
    },
    UnknownAlias {
        namespace: SemanticNamespace,
        name: SemanticName,
        version: SemanticVersion,
    },
    /// The same namespace, name and version, registered under another schema hash. A conflict, not
    /// an update: there is no in-place replacement of a body.
    SemanticHashConflict {
        id: Box<RegisteredSemanticId>,
        registered: Box<ContentHash>,
    },
    SemanticBodyConflict {
        id: Box<RegisteredSemanticId>,
    },
    /// The name is registered, at another version. Versions do not substitute for each other.
    SemanticVersionConflict {
        id: Box<RegisteredSemanticId>,
        registered: SemanticVersion,
    },
    SemanticKindMismatch {
        id: Box<RegisteredSemanticId>,
        expected: SemanticKind,
        found: SemanticKind,
    },
    /// The index pointed at an entry that is not there. Only reachable through a defect in this
    /// crate, and reported rather than indexed into.
    CorruptRegistryIndex,
    IncompleteCustomSemantics {
        missing: MissingSemanticElement,
    },
    /// Two lowering rules for one dialect. Which one applies would be decided by whoever read the
    /// list first, so the pair is refused instead of ordered.
    DuplicateLoweringRule {
        dialect: SemanticName,
    },
    /// A format naming a nested entry — a microscaled element code, or a registered code — that the
    /// registry does not hold. Composition is checked when the entry is registered, not when a
    /// kernel finally tries to decode with it.
    UnresolvedNestedSemantic {
        id: Box<RegisteredSemanticId>,
    },
    UnknownQuantSpec {
        id: Box<QuantSpecId>,
    },
    QuantSpecDigestCollision {
        id: Box<QuantSpecId>,
    },
    /// The entry exists and did not declare this role. This is how TF32 stays out of storage.
    RoleNotDeclared {
        id: Box<RegisteredSemanticId>,
        role: NumericRole,
    },
    EmptyRoleSet,
    /// A `Float` element naming an integer entry, or the other way round.
    ElementKindMismatch {
        id: Box<RegisteredSemanticId>,
    },
    InconsistentStorageDescriptor {
        defect: DescriptorDefect,
    },
    InconsistentNumericTriple {
        defect: TripleDefect,
    },
    InconsistentNumericContract {
        defect: ContractDefect,
    },
    MalformedBackendId,
    MalformedParallelTopology,
    /// The standard format entries and the published list of standard aliases disagree.
    StandardFormatListDivergence,
    /// An execution fingerprint built over no operand types at all. The architecture puts the types
    /// in the fingerprint; a caller that declares none has not scoped its determinism claim.
    OperandTypesNotDeclared,
}

impl fmt::Display for NumericError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LiteralCodebook(defect) => {
                write!(formatter, "literal codebook refused: {defect:?}")
            }
            Self::ScalarDecode(defect) => write!(formatter, "scalar decode refused: {defect:?}"),
            Self::BlockProfile(defect) => write!(formatter, "block profile refused: {defect:?}"),
            Self::BlockDecode(defect) => write!(formatter, "block decode refused: {defect:?}"),
            Self::AffineFamily(defect) => write!(formatter, "affine family refused: {defect:?}"),
            Self::Core(error) => write!(formatter, "{error}"),
            Self::MalformedSemanticSegment => {
                formatter.write_str("semantic name segment is not canonical")
            }
            Self::UnknownSemantic { id } => write!(formatter, "{id} is not registered"),
            Self::UnknownAlias {
                namespace,
                name,
                version,
            } => write!(formatter, "no alias {namespace}/{name}/{version}"),
            Self::SemanticHashConflict { id, registered } => write!(
                formatter,
                "{id} conflicts with the registered schema hash {registered}"
            ),
            Self::SemanticBodyConflict { id } => {
                write!(formatter, "{id} is registered with another body")
            }
            Self::SemanticVersionConflict { id, registered } => {
                write!(formatter, "{id} is registered at {registered}")
            }
            Self::SemanticKindMismatch {
                id,
                expected,
                found,
            } => write!(
                formatter,
                "{id} is a {found:?} entry where a {expected:?} was required"
            ),
            Self::CorruptRegistryIndex => formatter.write_str("registry index is inconsistent"),
            Self::IncompleteCustomSemantics { missing } => {
                write!(formatter, "custom semantics without {missing:?}")
            }
            Self::DuplicateLoweringRule { dialect } => {
                write!(formatter, "two lowering rules for {dialect}")
            }
            Self::UnresolvedNestedSemantic { id } => {
                write!(formatter, "nested entry {id} is not registered")
            }
            Self::UnknownQuantSpec { id } => write!(formatter, "{id} is not registered"),
            Self::QuantSpecDigestCollision { id } => {
                write!(formatter, "{id} is registered with another body")
            }
            Self::RoleNotDeclared { id, role } => {
                write!(formatter, "{id} did not declare the {} role", role.as_str())
            }
            Self::EmptyRoleSet => formatter.write_str("a format usable in no role"),
            Self::ElementKindMismatch { id } => {
                write!(formatter, "{id} is not the kind of element it was used as")
            }
            Self::InconsistentStorageDescriptor { defect } => {
                write!(formatter, "storage descriptor: {defect:?}")
            }
            Self::InconsistentNumericTriple { defect } => {
                write!(formatter, "storage/compute/accumulator: {defect:?}")
            }
            Self::InconsistentNumericContract { defect } => {
                write!(formatter, "numeric contract: {defect:?}")
            }
            Self::MalformedBackendId => formatter.write_str("backend identifier is not canonical"),
            Self::StandardFormatListDivergence => formatter
                .write_str("the standard format entries and STANDARD_FORMAT_ALIASES disagree"),
            Self::OperandTypesNotDeclared => {
                formatter.write_str("the execution fingerprint declares no operand types")
            }
            Self::MalformedParallelTopology => {
                formatter.write_str("a parallel topology with a zero in it")
            }
        }
    }
}

impl Error for NumericError {}

impl From<CoreError> for NumericError {
    fn from(error: CoreError) -> Self {
        Self::Core(error)
    }
}
