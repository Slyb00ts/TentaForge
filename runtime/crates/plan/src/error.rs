// =============================================================================
// File: error.rs
// Description: Every refusal this crate can produce, each carrying its reason as data.
// Example: PlanRefusal::UnknownVariant { subject: VariantSubject::ShapeClass }
// =============================================================================

use crate::change::PlanChangeKind;
use crate::stage::PipelineStage;
use std::error::Error;
use std::fmt;
use tenta_core_types::{ContentHash, CoreError};
use tenta_ir::StateSlot;

/// The result every fallible entry point of this crate returns.
pub type PlanResult<T> = Result<T, PlanRefusal>;

/// Which closed vocabulary a caller named a member of that this build does not know.
///
/// The four subjects are exactly the four the card names: a shape class, a target, a layout and an
/// execution mode. Each of them is a value some configuration file can spell, and each of them has
/// a default that would be *plausible* — which is why none of them has one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VariantSubject {
    ShapeClass,
    Target,
    Layout,
    ExecutionMode,
    BindingSchema,
    BindingField,
}

impl VariantSubject {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ShapeClass => "shape class",
            Self::Target => "target",
            Self::Layout => "layout",
            Self::ExecutionMode => "execution mode",
            Self::BindingSchema => "binding schema",
            Self::BindingField => "binding field",
        }
    }
}

impl fmt::Display for VariantSubject {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Why a snapshot is outside the constraint the plan carries, or why a relocation is not exact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ConstraintDefect {
    /// The encoding profile is not one the constraint admits.
    ProfileNotAdmitted,
    /// The layout class is not one the constraint admits.
    LayoutNotAdmitted,
    /// The encoding phase is not one the constraint admits.
    PhaseNotAdmitted,
    /// The two snapshots of a relocation name different state slots, so nothing was relocated.
    SlotMismatch,
    /// The relocation changed the encoding profile. That is a transcode, not a relocation: it
    /// changes what the bytes mean, and invariant 69 says it becomes visible only through a
    /// transition-only maintenance commit.
    EncodingProfileChanged,
    /// The relocation changed the encoding phase. Invariant 57: a phase change is an explicit
    /// transcode edge, never a side effect of moving bytes.
    PhaseChanged,
    /// The relocation changed the layout class. A different arrangement is a different
    /// representation, not the same one somewhere else.
    LayoutClassChanged,
}

/// Which value a canonical encoder met that this build cannot encode.
///
/// Every one of these is a variant of an upstream `#[non_exhaustive]` enum. A wildcard arm writing
/// one shared tag would give two semantically different models one fingerprint and one cache entry
/// the day a variant is added, with no compilation error and no failing test — which is the exact
/// opposite of this crate's rule that an unknown value is a refusal and never a default.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EncodableSubject {
    PositionScaling,
    RotaryInterleave,
    PositionEncodingSpec,
    LayerAssignment,
    AttentionWindow,
    AttentionMemorySpec,
    DeterministicTieBreak,
    ExpertCapacityPolicy,
    ExpertOverflowPolicy,
    StateAccessOperation,
    StateEncodingPhase,
    StateLayoutClass,
    StateTierKind,
    ErrorTolerance,
}

/// Why a plan variant does not describe a runnable plan.
///
/// One variant per way, because "malformed" with no reason is the shape of a refusal nobody can
/// act on — and because a reviewer reading a single `MalformedVariant` cannot tell which check
/// fired.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VariantDefect {
    NoRegion,
    EmptyRegion,
    DuplicateRegionId,
    RegionCostCountMismatch,
    PlacementIsEmpty,
    PlacementNamesUnknownRegion,
    PartitioningNamesUnknownRegion,
    TransferNamesUnknownRegion,
    TransferFromDeviceToItself,
    ZeroBatchCardinality,
    OccupiedSlotOutsideBatch,
    ConstraintSlotMismatch,
}

/// Which cost component overflowed. Cost is `u64` units and a sum that wraps would order two plans
/// by an answer neither of them has.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CostSite {
    Compute,
    MemoryMovement,
    LayoutTransform,
    DeviceTransfer,
    Synchronization,
    RegionTotal,
}

/// Which counter a stale observation was about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CounterSubject {
    PlanEpoch,
    BindingGeneration,
}

/// Every refusal this crate can produce.
///
/// `#[non_exhaustive]` so a consumer outside the workspace still writes a wildcard arm, and
/// deliberately without an `Other`, an `Unknown` or a `Default`: a refusal nobody has named must
/// not decode as one somebody already handles.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum PlanRefusal {
    /// A refusal from the layer underneath, carried rather than flattened.
    Core(CoreError),
    Numeric(Box<tenta_quant::NumericError>),
    Tensor(tenta_tensor::TensorError),
    Ir(Box<tenta_ir::RefusalSet>),
    Device(Box<tenta_device::DeviceError>),

    /// A member of a closed vocabulary this build does not know. The spelling is not echoed: an
    /// error that repeats untrusted bytes into a log moves them somewhere they are trusted.
    UnknownVariant {
        subject: VariantSubject,
    },

    /// A member of a closed vocabulary this build knows and nobody declared. Distinct from
    /// `UnknownVariant`: a typo and an unconfigured planner need different fixes.
    VariantNotDeclared {
        subject: VariantSubject,
    },

    /// Two declarations under one identity. Distinct again: a duplicate is not an unknown, and
    /// answering with the wrong reason is how a caller retries the wrong fix.
    DuplicateDeclaration {
        subject: VariantSubject,
    },

    /// A canonical encoder met a variant this build does not know. The fingerprint is refused
    /// rather than taken over bytes that do not distinguish it.
    UnencodableVariant {
        subject: EncodableSubject,
    },

    /// A set of bindings whose schema is not the one the executable and artifact were built
    /// against. Raised before any field is looked at.
    BindingSchemaMismatch,

    /// A set of bindings does not carry a field the schema declares.
    BindingFieldMissing {
        field: String,
    },

    /// A set of bindings carries a field the schema does not declare.
    ///
    /// Separate from the one above: a caller that forgot a field and a caller that invented one
    /// need different fixes, and one answer to both is how one of them retries the wrong thing.
    BindingFieldNotInSchema {
        field: String,
    },

    /// An executor was handed a plan whose epoch is not the published one.
    PlanEpochNotPublished {
        published: u64,
        plan: u64,
    },

    /// A counter was advanced from an observation that is no longer current. Without this a writer
    /// holding a stale epoch would publish behind the one that replaced it.
    StaleObservation {
        subject: CounterSubject,
        observed: u64,
        current: u64,
    },

    /// A request-scoped plan was offered to a cache that outlives the request.
    RequestScopeNotPersistable {
        destination: PersistentScope,
    },

    /// A cache key was offered together with a plan it does not describe.
    CacheKeyDoesNotDescribePlan,

    /// The plan was asked to carry an exact state requirement. Invariant 77: the plan holds a
    /// stable constraint, and the exact requirement is made per submit.
    ExactRequirementInPlan {
        slot: StateSlot,
    },

    /// A lossy transform declared no error contract, or no lineage to continue. Invariants 6 and
    /// 58: a lossy edge without either cannot propagate an error budget.
    LossyTransformWithoutErrorContract,
    LossyTransformWithoutLineage,

    /// A pipeline stage ran out of the order chapter 10 fixes.
    StageOutOfOrder {
        expected: PipelineStage,
        found: PipelineStage,
    },

    /// A stage produced no legal candidate. Zero candidates is a refusal, never an empty selection
    /// that a later stage reads as "anything goes".
    NoLegalCandidate {
        stage: PipelineStage,
    },

    /// A selection named a candidate the generator did not produce.
    CandidateOutOfRange {
        stage: PipelineStage,
        index: usize,
        available: usize,
    },

    /// The residency a submit was prepared against is not the residency it was admitted against.
    ///
    /// Chapter 10 keeps the placement details out of the semantic fingerprint and in the request
    /// snapshot *and an atomic precondition*. This is what the precondition answers when it loses:
    /// the two whole-snapshot identities, so the caller can see that the comparison was over the
    /// whole snapshot rather than over the fields somebody remembered to list.
    SnapshotPreconditionFailed {
        expected: Box<ContentHash>,
        observed: Box<ContentHash>,
    },

    /// A snapshot is outside the constraint it was checked against.
    ConstraintViolated {
        slot: StateSlot,
        defect: ConstraintDefect,
    },

    /// A change that changes nothing was offered for classification. Classifying it would advance
    /// a counter for no reason, and every advance is a rebind somebody pays for.
    ChangeIsNotAChange {
        kind: PlanChangeKind,
    },

    /// A cost sum did not fit.
    CostOverflow {
        site: CostSite,
    },

    /// Two constraints, two regions or two candidates claimed one identity.
    DuplicateStateSlot {
        slot: StateSlot,
    },

    /// A plan referred to a state slot it declares no constraint for.
    UndeclaredStateSlot {
        slot: StateSlot,
    },

    /// The fingerprint's numerical lineage does not match the lineage the variant was built from.
    /// The two are set from one value, so a mismatch means somebody assembled them separately —
    /// which is how a plan comes to carry a root from before a lossy transform and a fingerprint
    /// from after it.
    NumericalLineageMismatch,

    /// The selected kernels and the regions of a variant are not the same set. A kernel attached to
    /// a region the plan does not have, or a region with no kernel, is a plan that cannot run.
    SelectedKernelsDoNotCoverRegions,

    /// A variant that does not describe a runnable plan. The defect says which of the ways.
    MalformedVariant {
        defect: VariantDefect,
    },

    /// A name outside the canonical charset, where the charset is what keeps two spellings of one
    /// identity from being two identities.
    MalformedName,
}

impl From<CoreError> for PlanRefusal {
    fn from(error: CoreError) -> Self {
        Self::Core(error)
    }
}

impl From<tenta_quant::NumericError> for PlanRefusal {
    fn from(error: tenta_quant::NumericError) -> Self {
        Self::Numeric(Box::new(error))
    }
}

impl From<tenta_tensor::TensorError> for PlanRefusal {
    fn from(error: tenta_tensor::TensorError) -> Self {
        Self::Tensor(error)
    }
}

impl From<tenta_ir::RefusalSet> for PlanRefusal {
    fn from(refusals: tenta_ir::RefusalSet) -> Self {
        Self::Ir(Box::new(refusals))
    }
}

impl From<tenta_ir::Refusal> for PlanRefusal {
    fn from(refusal: tenta_ir::Refusal) -> Self {
        Self::Ir(Box::new(tenta_ir::RefusalSet::one(refusal)))
    }
}

impl From<tenta_device::DeviceError> for PlanRefusal {
    fn from(error: tenta_device::DeviceError) -> Self {
        Self::Device(Box::new(error))
    }
}

/// Which of the two persistent caches a request-scoped plan was offered to.
///
/// Both are named because the refusal has to say which rule was broken, and "the model cache" and
/// "the shape-class cache" are two different rules that happen to share an answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PersistentScope {
    Model,
    ShapeClass,
}

impl PersistentScope {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Model => "model scope",
            Self::ShapeClass => "shape class scope",
        }
    }
}

impl fmt::Display for PlanRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(error) => write!(formatter, "{error}"),
            Self::Numeric(error) => write!(formatter, "{error}"),
            Self::Tensor(error) => write!(formatter, "{error}"),
            Self::Ir(refusals) => write!(formatter, "{} ir refusal(s)", refusals.iter().count()),
            Self::Device(error) => write!(formatter, "{error}"),
            Self::UnknownVariant { subject } => write!(formatter, "unknown {subject}"),
            Self::VariantNotDeclared { subject } => {
                write!(formatter, "no {subject} of that name is declared")
            }
            Self::DuplicateDeclaration { subject } => {
                write!(formatter, "a {subject} of that name is already declared")
            }
            Self::UnencodableVariant { subject } => {
                write!(
                    formatter,
                    "this build cannot canonically encode a {subject:?}"
                )
            }
            Self::BindingSchemaMismatch => formatter
                .write_str("the bindings schema is not the one this executable was built against"),
            Self::BindingFieldMissing { field } => {
                write!(formatter, "the bindings do not carry the field {field}")
            }
            Self::BindingFieldNotInSchema { field } => {
                write!(formatter, "the schema does not declare the field {field}")
            }
            Self::PlanEpochNotPublished { published, plan } => write!(
                formatter,
                "plan epoch {plan} is not the published epoch {published}"
            ),
            Self::StaleObservation {
                subject,
                observed,
                current,
            } => write!(
                formatter,
                "{subject:?} was observed at {observed} and is now {current}"
            ),
            Self::RequestScopeNotPersistable { destination } => write!(
                formatter,
                "a request-scoped plan cannot be written to the {}",
                destination.as_str()
            ),
            Self::CacheKeyDoesNotDescribePlan => {
                formatter.write_str("the cache key does not describe the plan offered with it")
            }
            Self::ExactRequirementInPlan { slot } => write!(
                formatter,
                "an exact state requirement for {slot} does not belong in a plan"
            ),
            Self::LossyTransformWithoutErrorContract => {
                formatter.write_str("a lossy transform declared no error contract")
            }
            Self::LossyTransformWithoutLineage => {
                formatter.write_str("a lossy transform declared no numerical lineage")
            }
            Self::StageOutOfOrder { expected, found } => {
                write!(formatter, "stage {found} ran where {expected} was expected")
            }
            Self::NoLegalCandidate { stage } => {
                write!(formatter, "stage {stage} produced no legal candidate")
            }
            Self::CandidateOutOfRange {
                stage,
                index,
                available,
            } => write!(
                formatter,
                "stage {stage} has {available} candidate(s); {index} is not one of them"
            ),
            Self::SnapshotPreconditionFailed { expected, observed } => write!(
                formatter,
                "the execution snapshot changed: the precondition expected {expected} and found {observed}"
            ),
            Self::ConstraintViolated { slot, defect } => {
                write!(formatter, "{slot} is outside its constraint: {defect:?}")
            }
            Self::ChangeIsNotAChange { kind } => {
                write!(formatter, "a {kind} change that changes nothing")
            }
            Self::CostOverflow { site } => write!(formatter, "the {site:?} cost did not fit"),
            Self::DuplicateStateSlot { slot } => write!(formatter, "{slot} is declared twice"),
            Self::UndeclaredStateSlot { slot } => {
                write!(formatter, "{slot} has no declared constraint")
            }
            Self::NumericalLineageMismatch => formatter.write_str(
                "the fingerprint's lineage is not the lineage the variant was built from",
            ),
            Self::SelectedKernelsDoNotCoverRegions => {
                formatter.write_str("the selected kernels and the plan's regions differ")
            }
            Self::MalformedVariant { defect } => {
                write!(formatter, "the plan variant is malformed: {defect:?}")
            }
            Self::MalformedName => formatter.write_str("a name outside the canonical charset"),
        }
    }
}

impl Error for PlanRefusal {}
