// =============================================================================
// File: error.rs
// Description: Every refusal the output-transform, sampling, RNG, termination and branching path
//              can produce.
// Example: ProcessorRefusal::SamplingStageOutOfOrder { stage, after }
// =============================================================================

//! Two shapes recur here and both are the card's contract rather than taste.
//!
//! **Order is data, and a wrong order is a refusal.** The output transform pipeline and the
//! sampling pipeline are ordered lists, and a list whose order the declared version does not permit
//! is [`ProcessorRefusal::OutputStageOutOfOrder`] or [`ProcessorRefusal::SamplingStageOutOfOrder`].
//! Neither is repaired by sorting: a caller who wrote the stages in the wrong order asked for
//! something else, and answering the question they did not ask is how two models with different
//! pipelines end up computing the same thing.
//!
//! **A version this build does not know is a refusal.** There is no "newest known ordering" and no
//! "nearest processor version".

use std::fmt;
use tenta_core_types::CoreError;
use tenta_ir::{OutputTransformOrderingVersion, OutputTransformStageKind};
use tenta_request_runtime::StepCommitRefusal;
use tenta_structured_output::ConstraintRefusal;

/// Every refusal this crate can produce.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProcessorRefusal {
    Core(CoreError),
    StepCommit(Box<StepCommitRefusal>),
    Constraint(Box<ConstraintRefusal>),
    Cache(Box<tenta_cache::CacheRefusal>),

    // ---- output transform pipeline ------------------------------------------------------------
    /// A pipeline that does not say which order it follows. Chapter 9.1 makes the order part of the
    /// model fingerprint, and a pipeline without a version cannot be part of one.
    OutputPipelineWithoutOrderingVersion,
    /// An ordering version this build does not have. Never the newest known one.
    UnknownOutputOrderingVersion {
        version: OutputTransformOrderingVersion,
    },
    /// Stages in an order the declared version does not permit.
    OutputStageOutOfOrder {
        expected: Vec<OutputTransformStageKind>,
        found: Vec<OutputTransformStageKind>,
    },
    /// A stage naming semantics no registry entry defines. Not a skipped stage: a refusal.
    UnknownOutputTransform {
        stage: OutputTransformStageKind,
        transform: String,
    },
    /// A stage declared twice in one pipeline.
    DuplicateOutputStage {
        stage: OutputTransformStageKind,
        transform: String,
    },
    /// A pipeline with no stages at all. It would transform nothing while claiming an order.
    EmptyOutputPipeline,

    // ---- sampling pipeline --------------------------------------------------------------------
    /// A sampling pipeline order version this build does not have.
    UnknownSamplingOrderVersion {
        version: u32,
    },
    /// A processor placed before one the declared order puts ahead of it.
    SamplingStageOutOfOrder {
        stage: &'static str,
        after: &'static str,
    },
    /// Two processors of a kind that may appear only once.
    DuplicateSamplingStage {
        stage: &'static str,
    },
    /// A pipeline that never selects a token, or selects more than once.
    SelectionStageMiscount {
        found: usize,
    },
    /// A pipeline whose last processor is not the selection.
    SelectionNotLast {
        last: &'static str,
    },
    /// A selection method this build declares but does not implement.
    ///
    /// A variant that quietly behaves as another variant is worse than one that is absent: the
    /// request runs, the answer looks ordinary, and nobody finds out the method they asked for was
    /// not the method they got. So the variant stays in the closed set — a recorded pipeline naming
    /// it must still read back as itself — and asking for it is a refusal.
    SelectionMethodUnimplemented {
        method: &'static str,
        missing: &'static str,
    },
    /// A sampling parameter outside the range its contract allows. Never clamped.
    SamplingParameterRefused {
        parameter: &'static str,
        reason: &'static str,
    },
    /// A recorded sampling pipeline that this build cannot read back.
    MalformedSamplerCheckpoint {
        at: usize,
        reason: &'static str,
    },
    /// A request carrying a constraint through a pipeline that has no stage applying it.
    ///
    /// The constraint would have been silently dropped, which is the one thing structured output
    /// must never do.
    ConstraintWithoutStage,
    /// A pipeline with a constraint stage, run without a constraint to apply.
    ConstraintStageWithoutConstraint,

    // ---- logits -------------------------------------------------------------------------------
    /// A logit vector whose length is not the vocabulary size.
    LogitCountMismatch {
        expected: u32,
        found: u32,
    },
    /// A logit that is not a number. A NaN silently wins or silently loses every comparison.
    NonFiniteLogit {
        token: u32,
    },
    /// Every candidate was removed before selection.
    NoCandidateRemains {
        stage: &'static str,
    },
    /// A vocabulary of zero tokens.
    EmptyVocabulary,

    // ---- rng ----------------------------------------------------------------------------------
    /// A generator asked for more draws than its counter can express.
    RngCounterExhausted {
        stream: u64,
        at: u64,
    },
    /// A recorded generator state this build cannot read back.
    MalformedRngCheckpoint {
        at: usize,
        reason: &'static str,
    },
    /// A branch index past the declared branch count.
    BranchOutOfRange {
        branch: u32,
        branches: u32,
    },
    /// A branch count of zero, or past what one request may hold.
    BranchCountRefused {
        requested: u32,
        allowed: u32,
    },
    /// A branch writing to a prefix another branch can see.
    BranchPrefixAliased {
        branch: u32,
    },

    // ---- termination --------------------------------------------------------------------------
    /// A termination policy that can never fire, so the request would run for ever.
    UnboundedTermination,
    /// A budget expressed in a unit that overflowed.
    BudgetOverflow {
        subject: &'static str,
    },

    // ---- processors, templates and the bundle signature ---------------------------------------
    /// A component that the verified bundle signature does not cover.
    ///
    /// The card's rule: a template or processor outside the signature is *rejected*, not applied
    /// with a warning.
    ComponentNotCoveredBySignature {
        role: &'static str,
        name: String,
    },
    /// A coverage set built from a bundle whose body hash does not match what it claims.
    CoverageBodyMismatch,
    /// A processor version pair that cannot be compared because the processors are different.
    ProcessorIdentityMismatch {
        expected: String,
        found: String,
    },
    /// A processor kind spelled in a way this build does not know.
    UnknownProcessorKind {
        spelling: String,
    },
    /// A processor declared twice for one modality position.
    DuplicateProcessor {
        name: String,
    },

    // ---- the sandbox --------------------------------------------------------------------------
    /// A sandboxed evaluation that ran past its step budget.
    SandboxStepsExhausted {
        spent: u64,
        budget: u64,
    },
    /// A sandboxed evaluation that produced more output than its budget allows.
    SandboxOutputExhausted {
        produced: u64,
        budget: u64,
    },
    /// A sandboxed evaluation that held more memory than its budget allows.
    SandboxMemoryExhausted {
        held: u64,
        budget: u64,
    },
    /// A sandboxed evaluation that ran past its wall-clock deadline.
    SandboxDeadlineExceeded {
        elapsed_micros: u64,
        budget_micros: u64,
    },
    /// A budget of zero. An evaluation that may take no steps can only fail.
    SandboxBudgetRefused {
        subject: &'static str,
    },
}

/// The result every fallible entry point of this crate returns.
pub type ProcessorResult<T> = Result<T, ProcessorRefusal>;

impl From<CoreError> for ProcessorRefusal {
    fn from(error: CoreError) -> Self {
        Self::Core(error)
    }
}

impl From<StepCommitRefusal> for ProcessorRefusal {
    fn from(error: StepCommitRefusal) -> Self {
        Self::StepCommit(Box::new(error))
    }
}

impl From<ConstraintRefusal> for ProcessorRefusal {
    fn from(error: ConstraintRefusal) -> Self {
        Self::Constraint(Box::new(error))
    }
}

impl From<tenta_cache::CacheRefusal> for ProcessorRefusal {
    fn from(error: tenta_cache::CacheRefusal) -> Self {
        Self::Cache(Box::new(error))
    }
}

impl fmt::Display for ProcessorRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(error) => write!(formatter, "{error}"),
            Self::StepCommit(error) => write!(formatter, "{error}"),
            Self::Constraint(error) => write!(formatter, "{error}"),
            Self::Cache(error) => write!(formatter, "{error}"),
            Self::OutputPipelineWithoutOrderingVersion => formatter.write_str(
                "the output transform pipeline does not declare an ordering version, so it cannot \
                 be part of a model fingerprint",
            ),
            Self::UnknownOutputOrderingVersion { version } => write!(
                formatter,
                "output transform {version} is not an ordering this build knows, and there is no \
                 newest-known order to fall back to"
            ),
            Self::OutputStageOutOfOrder { expected, found } => write!(
                formatter,
                "the output transform stages run {} where the declared order is {}",
                join(found),
                join(expected)
            ),
            Self::UnknownOutputTransform { stage, transform } => write!(
                formatter,
                "the {stage} stage names `{transform}`, which no registered transform defines; the \
                 stage is refused rather than skipped"
            ),
            Self::DuplicateOutputStage { stage, transform } => write!(
                formatter,
                "the {stage} stage names `{transform}` twice in one pipeline"
            ),
            Self::EmptyOutputPipeline => formatter.write_str(
                "the output transform pipeline holds no stages while declaring an order",
            ),
            Self::UnknownSamplingOrderVersion { version } => write!(
                formatter,
                "sampling order version {version} is not one this build knows"
            ),
            Self::SamplingStageOutOfOrder { stage, after } => write!(
                formatter,
                "the sampling pipeline runs {stage} after {after}, which the declared order puts \
                 later; the pipeline is refused rather than sorted"
            ),
            Self::DuplicateSamplingStage { stage } => {
                write!(formatter, "the sampling pipeline holds {stage} twice")
            }
            Self::SelectionStageMiscount { found } => write!(
                formatter,
                "the sampling pipeline holds {found} selection stages and exactly one is required"
            ),
            Self::SelectionNotLast { last } => write!(
                formatter,
                "the sampling pipeline ends with {last} rather than with its selection"
            ),
            Self::SelectionMethodUnimplemented { method, missing } => write!(
                formatter,
                "{method} needs {missing}; it is not implemented in this build and is refused \
                 rather than answered by a different method"
            ),
            Self::SamplingParameterRefused { parameter, reason } => write!(
                formatter,
                "the sampling parameter {parameter} {reason}, and it is refused rather than clamped"
            ),
            Self::MalformedSamplerCheckpoint { at, reason } => write!(
                formatter,
                "the recorded sampling pipeline is not readable at byte {at}: it {reason}"
            ),
            Self::ConstraintWithoutStage => formatter.write_str(
                "the request carries a constraint and the sampling pipeline has no stage that \
                 applies it, so the constraint would have been dropped in silence",
            ),
            Self::ConstraintStageWithoutConstraint => formatter.write_str(
                "the sampling pipeline has a constraint stage and the request carries no \
                 constraint for it to apply",
            ),
            Self::LogitCountMismatch { expected, found } => write!(
                formatter,
                "the logits hold {found} values and the vocabulary has {expected} tokens"
            ),
            Self::NonFiniteLogit { token } => write!(
                formatter,
                "the logit of token {token} is not a number, and a comparison against it would be \
                 neither true nor false"
            ),
            Self::NoCandidateRemains { stage } => write!(
                formatter,
                "{stage} removed every candidate, and no token can be selected"
            ),
            Self::EmptyVocabulary => {
                formatter.write_str("the vocabulary holds no tokens, so nothing can be selected")
            }
            Self::RngCounterExhausted { stream, at } => write!(
                formatter,
                "generator stream {stream} has drawn {at} times and its counter has no successor"
            ),
            Self::MalformedRngCheckpoint { at, reason } => write!(
                formatter,
                "the recorded generator state is not readable at byte {at}: it {reason}"
            ),
            Self::BranchOutOfRange { branch, branches } => write!(
                formatter,
                "branch {branch} is outside the {branches} branches this request forked"
            ),
            Self::BranchCountRefused { requested, allowed } => write!(
                formatter,
                "a request asked for {requested} branches and at most {allowed} are allowed"
            ),
            Self::BranchPrefixAliased { branch } => write!(
                formatter,
                "branch {branch} wrote into a prefix another branch can read"
            ),
            Self::UnboundedTermination => formatter.write_str(
                "the termination policy names no condition that can fire, so the request would \
                 generate for ever",
            ),
            Self::BudgetOverflow { subject } => {
                write!(formatter, "{subject} would have overflowed and was refused")
            }
            Self::ComponentNotCoveredBySignature { role, name } => write!(
                formatter,
                "the {role} `{name}` is outside the bundle signature and is rejected, not applied \
                 with a warning"
            ),
            Self::CoverageBodyMismatch => formatter.write_str(
                "the signature coverage names a body hash that is not the body it covers",
            ),
            Self::ProcessorIdentityMismatch { expected, found } => write!(
                formatter,
                "processor `{found}` was compared against `{expected}`, which is a different \
                 processor and not an older version of this one"
            ),
            Self::UnknownProcessorKind { spelling } => write!(
                formatter,
                "`{spelling}` is not a processor modality this build knows"
            ),
            Self::DuplicateProcessor { name } => {
                write!(formatter, "processor `{name}` is declared twice")
            }
            Self::SandboxStepsExhausted { spent, budget } => write!(
                formatter,
                "the sandboxed evaluation took {spent} steps of a budget of {budget} and stopped"
            ),
            Self::SandboxOutputExhausted { produced, budget } => write!(
                formatter,
                "the sandboxed evaluation produced {produced} bytes of a budget of {budget}"
            ),
            Self::SandboxMemoryExhausted { held, budget } => write!(
                formatter,
                "the sandboxed evaluation held {held} bytes of a budget of {budget}"
            ),
            Self::SandboxDeadlineExceeded {
                elapsed_micros,
                budget_micros,
            } => write!(
                formatter,
                "the sandboxed evaluation ran {elapsed_micros}us of a budget of {budget_micros}us"
            ),
            Self::SandboxBudgetRefused { subject } => write!(
                formatter,
                "a sandbox budget of zero was asked for {subject}, and an evaluation that may do \
                 nothing can only fail"
            ),
        }
    }
}

impl std::error::Error for ProcessorRefusal {}

fn join(stages: &[OutputTransformStageKind]) -> String {
    stages
        .iter()
        .map(|stage| stage.as_str())
        .collect::<Vec<_>>()
        .join(" -> ")
}
