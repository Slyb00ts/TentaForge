// =============================================================================
// File: error.rs
// Description: Every refusal the pipeline can produce, each carrying its reason as data.
// Example: CompilerRefusal::StageOutOfOrder { expected, found }
// =============================================================================

use std::error::Error;
use std::fmt;
use tenta_ir::{OpId, RefusalSet, RegionId};
use tenta_plan::{PipelineStage, PlanRefusal};

/// The result every fallible entry point of the pipeline returns.
pub type CompilerResult<T> = Result<T, CompilerRefusal>;

/// Where a lowering pass fell short of what it claimed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LoweringDefect {
    /// The pass has no rule for an operation's semantics. Not an operation left alone: an
    /// operation nobody can lower is a plan that cannot execute, and it is refused here rather than
    /// at a backend that would have no idea what to do with it.
    NoRuleForSemantics,
    /// The pass produced a module in a dialect other than the one it declared.
    ResultDialectMismatch,
    /// The operation carries nested regions, and no pass in this crate lowers one.
    ///
    /// Chapter 9.1 says a High operation may represent an operator **or a region of the graph**,
    /// and that a region-valued operation needs either a decomposition rule or a backend that
    /// claims it as `RealizationTarget::NativeRegion`. This crate implements neither: every pass
    /// rewrites a flat body, so a verified graph containing a region-valued operation is refused
    /// here, by name, rather than being mislabelled as an operation nobody wrote a rule for. The
    /// two are different problems with different fixes, and the boundary is declared in
    /// `evidence/TF-P02-008/summary.md`.
    RegionValuedOperationNotLowered,
}

/// Every refusal the pipeline can produce.
///
/// `#[non_exhaustive]`, with no `Other`, no `Unknown` and no `Default`.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum CompilerRefusal {
    /// A refusal from the plan layer, carried rather than flattened.
    Plan(Box<PlanRefusal>),
    /// The verifier refused. This is the only way a graph leaves the pipeline downwards, and it
    /// carries the whole refusal set rather than the first defect.
    Verification(Box<RefusalSet>),
    /// A stage ran out of the order chapter 10 fixes. The pipeline runs every stage, in order, and
    /// a skipped one is a refusal rather than a gap nobody notices.
    StageOutOfOrder {
        expected: PipelineStage,
        found: PipelineStage,
    },
    /// A lowering pass did not do what it said.
    Lowering {
        stage: PipelineStage,
        op: OpId,
        defect: LoweringDefect,
    },
    /// A stage produced no legal candidate at all.
    NoLegalCandidate { stage: PipelineStage },
    /// A selection named a candidate the generator did not produce.
    CandidateOutOfRange {
        stage: PipelineStage,
        index: usize,
        available: usize,
    },
    /// A selection answered about a region it was not asked about.
    SelectionNamesAnotherRegion { asked: RegionId, answered: RegionId },
    /// A request-scoped plan was offered to the pipeline as its product.
    ///
    /// Not a cache refusal: `finish` writes to no cache, so answering with a cache destination
    /// would name an attempt nobody made. A request-scoped plan is made per submit from a variant
    /// and a snapshot, and the last box of chapter 10 produces reusable variants only.
    RequestScopeIsNotAPipelineProduct,
    /// A choice was recorded for a stage that has not run.
    ChoiceWithoutStage { stage: PipelineStage },
    /// A second choice was recorded for a stage that had already chosen. One stage chooses once;
    /// overwriting would make the trace report the last selector rather than the one that ran.
    ChoiceAlreadyRecorded { stage: PipelineStage },
}

impl From<PlanRefusal> for CompilerRefusal {
    fn from(refusal: PlanRefusal) -> Self {
        Self::Plan(Box::new(refusal))
    }
}

impl From<RefusalSet> for CompilerRefusal {
    fn from(refusals: RefusalSet) -> Self {
        Self::Verification(Box::new(refusals))
    }
}

impl From<tenta_ir::Refusal> for CompilerRefusal {
    fn from(refusal: tenta_ir::Refusal) -> Self {
        Self::Verification(Box::new(RefusalSet::one(refusal)))
    }
}

impl fmt::Display for CompilerRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Plan(refusal) => write!(formatter, "{refusal}"),
            Self::Verification(refusals) => {
                write!(
                    formatter,
                    "{} verification refusal(s)",
                    refusals.iter().count()
                )
            }
            Self::StageOutOfOrder { expected, found } => {
                write!(formatter, "stage {found} ran where {expected} was expected")
            }
            Self::Lowering { stage, op, defect } => {
                write!(formatter, "lowering {op} at stage {stage}: {defect:?}")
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
            Self::SelectionNamesAnotherRegion { asked, answered } => write!(
                formatter,
                "the selection for region {asked} answered about region {answered}"
            ),
            Self::RequestScopeIsNotAPipelineProduct => formatter
                .write_str("a request-scoped plan is not a product of the compilation pipeline"),
            Self::ChoiceWithoutStage { stage } => {
                write!(formatter, "stage {stage} has not run, so it has not chosen")
            }
            Self::ChoiceAlreadyRecorded { stage } => {
                write!(formatter, "stage {stage} has already recorded its choice")
            }
        }
    }
}

impl Error for CompilerRefusal {}
