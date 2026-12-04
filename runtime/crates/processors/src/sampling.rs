// =============================================================================
// File: sampling.rs
// Description: The chapter 21 sampling pipeline as an ordered list of logit processors whose order
//              is data, is validated by the type, is recorded in the request state, and is the
//              order the decode step runs.
// Example: let draw = pipeline.sample(&mut logits, &mut context)?;
// =============================================================================

//! Chapter 21 gives the order:
//!
//! ```text
//! logit bias -> penalties -> constraints -> temperature
//! -> top-k/top-p/min-p/typical -> selection
//! ```
//!
//! and says it is *"configurable and recorded in the request state"*. Both halves are load-bearing
//! and this module is shaped by them.
//!
//! ## The order is data, and the type enforces it
//!
//! A [`SamplingPipeline`] is a `Vec<SamplingStage>`. [`SamplingPipeline::sample`] walks it. There is
//! no function that runs a fixed sequence of steps, so two requests with different pipelines cannot
//! compute the same thing by accident.
//!
//! The order is *constrained* rather than free. Each stage belongs to a [`SamplingPhase`], the
//! phases have a canonical order, and [`SamplingPipelineBuilder::finish`] refuses a pipeline whose
//! phases are not non-decreasing. What is genuinely configurable is the order **within** a phase:
//! `top-k` then `top-p` and `top-p` then `top-k` are both legal and give different answers, which is
//! why the order has to be recorded rather than assumed. Putting temperature before the constraints
//! is not configuration, it is a different contract, and it is refused.
//!
//! `finish` is the only constructor. A `Vec<SamplingStage>` in the wrong order is a value you can
//! hold and not a pipeline you can run — the out-of-order composition is refused by the type, not
//! by a convention somebody remembers.
//!
//! ## The recorded order is the executed order
//!
//! [`SamplingPipeline::checkpoint_body`] encodes **the same `Vec`** the pipeline runs, and
//! [`SamplingPipeline::from_checkpoint_body`] reads it back through the same
//! [`SamplingPipelineBuilder`]. There is no second list to keep in agreement with the first,
//! because there is no second list.
//!
//! ## The mask is applied before the draw, structurally
//!
//! [`SamplingPhase::Constraints`] ranks before [`SamplingPhase::Selection`], the builder enforces
//! it, and the selection stages read only `candidates` — the narrowed [`TokenMask`]. A token the
//! constraint denied is not in `candidates`, so no selection method can return it. A pipeline that
//! carries a constraint and has no constraint stage is
//! [`ProcessorRefusal::ConstraintWithoutStage`]: a constraint that is not applied must not be a
//! constraint that is quietly dropped.

use crate::error::{ProcessorRefusal, ProcessorResult};
use crate::logits::{CandidateProbabilities, Logits};
use crate::rng::LogicalRng;
use std::collections::BTreeMap;
use std::fmt;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_request_runtime::canonical::CanonicalWriter;
use tenta_request_runtime::{Checkpoint, CheckpointKind, TokenId};
use tenta_structured_output::{GenerationState, TokenConstraint, TokenMask, VocabularySize};

/// The schema version of the sampling order encoding.
pub const SAMPLING_ORDER_SCHEMA_VERSION: u32 = 1;

// ---- phases -------------------------------------------------------------------------------------

/// The phases of chapter 21's pipeline, after the model's own soft-cap.
///
/// **The soft-cap is the model's, so it comes first** (ADR-0016 amendment of 2026-12-02, decision 8; ABI 71): it is
/// part of the row the model answers, `cap · tanh(x / cap)`, before any request's bias, penalty or temperature reads
/// it. A recorded body without the stage reads as it did, so the order's version is unchanged.
///
/// **Declaration order is the canonical order.** [`Self::ALL`] is that one table and
/// [`SamplingOrderVersion::canonical_order`] returns it; a second array spelling the same sequence
/// would be a second place to keep in agreement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum SamplingPhase {
    SoftCap,
    LogitBias,
    Penalties,
    Constraints,
    Temperature,
    Truncation,
    Selection,
}

impl SamplingPhase {
    /// Every phase, in the order chapter 21 puts them.
    pub const ALL: &'static [Self] = &[
        Self::SoftCap,
        Self::LogitBias,
        Self::Penalties,
        Self::Constraints,
        Self::Temperature,
        Self::Truncation,
        Self::Selection,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SoftCap => "soft-cap",
            Self::LogitBias => "logit bias",
            Self::Penalties => "penalties",
            Self::Constraints => "constraints",
            Self::Temperature => "temperature",
            Self::Truncation => "truncation",
            Self::Selection => "selection",
        }
    }

    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::LogitBias => 0,
            Self::Penalties => 1,
            Self::Constraints => 2,
            Self::Temperature => 3,
            Self::Truncation => 4,
            Self::Selection => 5,
            Self::SoftCap => 6,
        }
    }

    /// The phase a wire code names, or nothing. Never a default.
    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.iter().copied().find(|phase| phase.code() == code)
    }

    /// Where this phase sits in a version's order, or nothing if the version does not have it.
    #[must_use]
    pub fn rank_in(self, order: &[Self]) -> Option<usize> {
        order.iter().position(|phase| *phase == self)
    }
}

impl fmt::Display for SamplingPhase {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Which ordering of phases a pipeline claims to follow.
///
/// Modelled on [`tenta_ir::OutputTransformOrderingVersion`] on purpose: the two orderings this card
/// is about — the model's output transforms and the request's sampling pipeline — are versioned the
/// same way, and an unknown version is a refusal in both rather than a fallback to the newest known
/// order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SamplingOrderVersion(u32);

impl SamplingOrderVersion {
    #[must_use]
    pub const fn new(version: u32) -> Self {
        Self(version)
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// The canonical phase order of this version, or `None` if this build does not know it.
    #[must_use]
    pub const fn canonical_order(self) -> Option<&'static [SamplingPhase]> {
        match self.0 {
            SAMPLING_ORDER_SCHEMA_VERSION => Some(SamplingPhase::ALL),
            _ => None,
        }
    }
}

impl fmt::Display for SamplingOrderVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "sampling-order-v{}", self.0)
    }
}

// ---- selection ----------------------------------------------------------------------------------

/// How the last stage picks a token from the surviving candidates.
///
/// Chapter 21 lists greedy, seeded, beam search and best-of among the sampling methods, and the
/// card requires them to be *entries of the ordered pipeline* rather than branches of one function.
/// Each is a variant here; each is the terminal stage of a pipeline; none of them can run before
/// the constraint stage, because the phase order forbids it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SelectionMethod {
    /// The highest logit among the candidates. Consumes no randomness.
    Greedy,
    /// A draw from the candidate distribution, from the request's generator.
    Seeded,
    /// The `beams` best continuations, ranked. Consumes no randomness: a beam that drew randomly
    /// would not be reproducible from its recorded state.
    ///
    /// **Declared, not implemented.** Beam search keeps `beams` whole hypotheses alive across
    /// decode steps and scores them by sequence log-probability; a single-step selection cannot
    /// express that, and the request state this build carries has no place for the multi-hypothesis
    /// fork it needs. So [`SamplingStage::selection`] refuses it — see
    /// [`ProcessorRefusal::SelectionMethodUnimplemented`] — rather than letting it share the argmax
    /// arm with [`Self::Greedy`] and read as a working method. The variant stays in the closed set
    /// so a recorded pipeline naming it reads back as itself. `TF-P02-022` records the deferral.
    BeamSearch { beams: u32 },
    /// A seeded draw, in a request that runs `candidates` branches and keeps the best.
    ///
    /// The count is here, in the pipeline, because it is part of what the request state records:
    /// a resumed request has to fork the same number of branches the original one did.
    BestOf { candidates: u32 },
}

impl SelectionMethod {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Greedy => "greedy selection",
            Self::Seeded => "seeded selection",
            Self::BeamSearch { .. } => "beam-search selection",
            Self::BestOf { .. } => "best-of selection",
        }
    }

    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Greedy => 0,
            Self::Seeded => 1,
            Self::BeamSearch { .. } => 2,
            Self::BestOf { .. } => 3,
        }
    }

    /// Whether this method draws from the request's generator.
    #[must_use]
    pub const fn consumes_randomness(self) -> bool {
        match self {
            Self::Greedy | Self::BeamSearch { .. } => false,
            Self::Seeded | Self::BestOf { .. } => true,
        }
    }

    /// How many parallel sequences the request runs under this method.
    #[must_use]
    pub const fn width(self) -> u32 {
        match self {
            Self::Greedy | Self::Seeded => 1,
            Self::BeamSearch { beams } => beams,
            Self::BestOf { candidates } => candidates,
        }
    }
}

impl fmt::Display for SelectionMethod {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BeamSearch { beams } => write!(formatter, "beam search over {beams} beams"),
            Self::BestOf { candidates } => write!(formatter, "best of {candidates}"),
            Self::Greedy | Self::Seeded => formatter.write_str(self.as_str()),
        }
    }
}

// ---- stages -------------------------------------------------------------------------------------

/// What beam search needs and this build does not have, named once so the constructor and the
/// selection arm cannot describe the same gap differently.
const MULTI_HYPOTHESIS_FORK: &str =
    "a multi-hypothesis sequence fork this build's request state has no place for";

/// One logit processor of the pipeline.
///
/// Every constructor validates and none clamps. A `top_p` of `1.7` is a request the caller did not
/// mean; answering it as though they had asked for `1.0` gives them a distribution they did not
/// choose and no way to find out.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum SamplingStage {
    /// The model's final logit soft-cap, `cap · tanh(x / cap)` over the whole row
    /// (`tenta_numerics::tenta_soft_cap`, ABI 71).
    SoftCap { cap: f32 },
    /// A per-token additive bias.
    LogitBias { entries: Vec<(TokenId, f32)> },
    /// Divides a positive logit and multiplies a negative one, for tokens already produced.
    RepetitionPenalty { penalty: f32 },
    /// Subtracts `penalty * count` for tokens already produced.
    FrequencyPenalty { penalty: f32 },
    /// Subtracts `penalty` once for any token already produced.
    PresencePenalty { penalty: f32 },
    /// Narrows the candidates to the tokens the request's constraint allows.
    Constraint,
    /// Divides every candidate logit. A temperature of zero narrows to the single best candidate,
    /// which is what "zero is greedy" has to mean when a division would be by zero.
    Temperature { temperature: f32 },
    /// Keeps the `k` highest-logit candidates.
    TopK { k: u32 },
    /// Keeps the smallest set of candidates whose probability reaches `mass`.
    TopP { mass: f32 },
    /// Keeps candidates whose probability is at least `fraction` of the best one's.
    MinP { fraction: f32 },
    /// Keeps the candidates closest to the distribution's entropy, up to `mass`.
    Typical { mass: f32 },
    /// Picks one token. Exactly one pipeline stage, and always the last.
    Selection { method: SelectionMethod },
}

impl SamplingStage {
    /// The phase this stage belongs to. The one place a stage is mapped to a phase.
    #[must_use]
    pub const fn phase(&self) -> SamplingPhase {
        match self {
            Self::SoftCap { .. } => SamplingPhase::SoftCap,
            Self::LogitBias { .. } => SamplingPhase::LogitBias,
            Self::RepetitionPenalty { .. }
            | Self::FrequencyPenalty { .. }
            | Self::PresencePenalty { .. } => SamplingPhase::Penalties,
            Self::Constraint => SamplingPhase::Constraints,
            Self::Temperature { .. } => SamplingPhase::Temperature,
            Self::TopK { .. } | Self::TopP { .. } | Self::MinP { .. } | Self::Typical { .. } => {
                SamplingPhase::Truncation
            }
            Self::Selection { .. } => SamplingPhase::Selection,
        }
    }

    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::SoftCap { .. } => "the soft-cap",
            Self::LogitBias { .. } => "logit bias",
            Self::RepetitionPenalty { .. } => "the repetition penalty",
            Self::FrequencyPenalty { .. } => "the frequency penalty",
            Self::PresencePenalty { .. } => "the presence penalty",
            Self::Constraint => "the constraint",
            Self::Temperature { .. } => "temperature",
            Self::TopK { .. } => "top-k",
            Self::TopP { .. } => "top-p",
            Self::MinP { .. } => "min-p",
            Self::Typical { .. } => "typical",
            Self::Selection { .. } => "selection",
        }
    }

    /// The wire code of the stage kind, without its parameters.
    #[must_use]
    pub const fn code(&self) -> u32 {
        match self {
            Self::LogitBias { .. } => 0,
            Self::RepetitionPenalty { .. } => 1,
            Self::FrequencyPenalty { .. } => 2,
            Self::PresencePenalty { .. } => 3,
            Self::Constraint => 4,
            Self::Temperature { .. } => 5,
            Self::TopK { .. } => 6,
            Self::TopP { .. } => 7,
            Self::MinP { .. } => 8,
            Self::Typical { .. } => 9,
            Self::Selection { .. } => 10,
            Self::SoftCap { .. } => 11,
        }
    }

    /// The model's final logit soft-cap, refusing a cap that is not a finite number above zero (a model with no cap
    /// installs no stage).
    pub fn soft_cap(cap: f32) -> ProcessorResult<Self> {
        if !cap.is_finite() || cap <= 0.0 {
            return Err(ProcessorRefusal::SamplingParameterRefused {
                parameter: "soft_cap",
                reason: "is not a finite number above zero",
            });
        }
        Ok(Self::SoftCap { cap })
    }

    /// A per-token bias, refusing a non-finite value and a token named twice.
    pub fn logit_bias(entries: Vec<(TokenId, f32)>) -> ProcessorResult<Self> {
        let mut seen: Vec<TokenId> = Vec::with_capacity(entries.len());
        for (token, bias) in &entries {
            if !bias.is_finite() {
                return Err(ProcessorRefusal::SamplingParameterRefused {
                    parameter: "logit_bias",
                    reason: "names a bias that is not a finite number",
                });
            }
            if seen.contains(token) {
                return Err(ProcessorRefusal::SamplingParameterRefused {
                    parameter: "logit_bias",
                    reason: "names one token twice, so its two biases contradict each other",
                });
            }
            seen.push(*token);
        }
        Ok(Self::LogitBias { entries })
    }

    /// The repetition penalty, refusing a non-positive or non-finite factor. `1.0` is the identity.
    pub fn repetition_penalty(penalty: f32) -> ProcessorResult<Self> {
        if !penalty.is_finite() || penalty <= 0.0 {
            return Err(ProcessorRefusal::SamplingParameterRefused {
                parameter: "repetition_penalty",
                reason: "is not a finite factor greater than zero",
            });
        }
        Ok(Self::RepetitionPenalty { penalty })
    }

    /// The frequency penalty, refusing a non-finite value. Negative is legal and rewards repetition.
    pub fn frequency_penalty(penalty: f32) -> ProcessorResult<Self> {
        if !penalty.is_finite() {
            return Err(ProcessorRefusal::SamplingParameterRefused {
                parameter: "frequency_penalty",
                reason: "is not a finite number",
            });
        }
        Ok(Self::FrequencyPenalty { penalty })
    }

    /// The presence penalty, refusing a non-finite value.
    pub fn presence_penalty(penalty: f32) -> ProcessorResult<Self> {
        if !penalty.is_finite() {
            return Err(ProcessorRefusal::SamplingParameterRefused {
                parameter: "presence_penalty",
                reason: "is not a finite number",
            });
        }
        Ok(Self::PresencePenalty { penalty })
    }

    /// The temperature, refusing a negative or non-finite value. Zero is legal and means greedy.
    pub fn temperature(temperature: f32) -> ProcessorResult<Self> {
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(ProcessorRefusal::SamplingParameterRefused {
                parameter: "temperature",
                reason: "is negative or not a finite number",
            });
        }
        Ok(Self::Temperature { temperature })
    }

    /// Top-k, refusing zero. A `k` of zero keeps nothing and there is no token to select.
    pub fn top_k(k: u32) -> ProcessorResult<Self> {
        if k == 0 {
            return Err(ProcessorRefusal::SamplingParameterRefused {
                parameter: "top_k",
                reason: "is zero, which keeps no candidate at all",
            });
        }
        Ok(Self::TopK { k })
    }

    /// Top-p, refusing a mass outside `(0, 1]`.
    pub fn top_p(mass: f32) -> ProcessorResult<Self> {
        Self::unit_mass("top_p", mass).map(|mass| Self::TopP { mass })
    }

    /// Min-p, refusing a fraction outside `(0, 1]`.
    pub fn min_p(fraction: f32) -> ProcessorResult<Self> {
        Self::unit_mass("min_p", fraction).map(|fraction| Self::MinP { fraction })
    }

    /// Typical sampling, refusing a mass outside `(0, 1]`.
    pub fn typical(mass: f32) -> ProcessorResult<Self> {
        Self::unit_mass("typical", mass).map(|mass| Self::Typical { mass })
    }

    /// The selection stage, refusing a beam or best-of width of zero and a method this build
    /// declares but does not implement.
    ///
    /// This is the one door: [`SamplingPipelineBuilder`] and
    /// [`SamplingPipeline::from_checkpoint_body`] both come through here, so a request naming an
    /// unimplemented method is refused before it generates anything and a resumed request cannot
    /// bring one back in through its checkpoint.
    pub fn selection(method: SelectionMethod) -> ProcessorResult<Self> {
        if method.width() == 0 {
            return Err(ProcessorRefusal::SamplingParameterRefused {
                parameter: "selection",
                reason: "declares a width of zero, and a request with no sequence has no answer",
            });
        }
        if let SelectionMethod::BeamSearch { .. } = method {
            return Err(ProcessorRefusal::SelectionMethodUnimplemented {
                method: method.as_str(),
                missing: MULTI_HYPOTHESIS_FORK,
            });
        }
        Ok(Self::Selection { method })
    }

    fn unit_mass(parameter: &'static str, value: f32) -> ProcessorResult<f32> {
        if !value.is_finite() || value <= 0.0 || value > 1.0 {
            return Err(ProcessorRefusal::SamplingParameterRefused {
                parameter,
                reason: "is outside (0, 1]",
            });
        }
        Ok(value)
    }
}

impl fmt::Display for SamplingStage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

// ---- the pipeline -------------------------------------------------------------------------------

/// The validated, ordered pipeline.
///
/// There is no public constructor and no public field. The only way to hold one is
/// [`SamplingPipelineBuilder::finish`], which checks the order — so a pipeline whose stages are out
/// of order is not a value this type can take.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplingPipeline {
    version: SamplingOrderVersion,
    stages: Vec<SamplingStage>,
}

/// Collects stages in the order the request asked for, and checks that order once.
#[derive(Clone, Debug)]
pub struct SamplingPipelineBuilder {
    version: SamplingOrderVersion,
    stages: Vec<SamplingStage>,
}

impl SamplingPipelineBuilder {
    /// A builder for one ordering version, refusing a version this build does not know.
    pub fn for_version(version: u32) -> ProcessorResult<Self> {
        let version = SamplingOrderVersion::new(version);
        if version.canonical_order().is_none() {
            return Err(ProcessorRefusal::UnknownSamplingOrderVersion {
                version: version.get(),
            });
        }
        Ok(Self {
            version,
            stages: Vec::new(),
        })
    }

    /// A builder for the ordering this build declares.
    pub fn current() -> ProcessorResult<Self> {
        Self::for_version(SAMPLING_ORDER_SCHEMA_VERSION)
    }

    /// Appends a stage. No checking here: the order is checked once, in [`Self::finish`], so there
    /// is one place a caller can be refused and one place a reader has to look.
    #[must_use]
    pub fn then(mut self, stage: SamplingStage) -> Self {
        self.stages.push(stage);
        self
    }

    /// Checks the order and produces the pipeline.
    ///
    /// Four refusals, and none of them repairs anything:
    ///
    /// - a stage whose phase ranks before the previous stage's phase — the pipeline is not sorted
    ///   into shape, because a caller who wrote temperature before the constraints asked for a
    ///   different contract;
    /// - a stage kind appearing twice — two top-k stages contradict each other;
    /// - a number of selection stages other than one;
    /// - a pipeline whose last stage is not the selection.
    pub fn finish(self) -> ProcessorResult<SamplingPipeline> {
        let order = self.version.canonical_order().ok_or(
            ProcessorRefusal::UnknownSamplingOrderVersion {
                version: self.version.get(),
            },
        )?;
        let mut previous: Option<(usize, &SamplingStage)> = None;
        let mut seen: Vec<u32> = Vec::with_capacity(self.stages.len());
        for stage in &self.stages {
            let rank = stage.phase().rank_in(order).ok_or(
                ProcessorRefusal::UnknownSamplingOrderVersion {
                    version: self.version.get(),
                },
            )?;
            if let Some((last_rank, last_stage)) = previous
                && rank < last_rank
            {
                return Err(ProcessorRefusal::SamplingStageOutOfOrder {
                    stage: stage.as_str(),
                    after: last_stage.as_str(),
                });
            }
            if seen.contains(&stage.code()) {
                return Err(ProcessorRefusal::DuplicateSamplingStage {
                    stage: stage.as_str(),
                });
            }
            seen.push(stage.code());
            previous = Some((rank, stage));
        }
        let selections = self
            .stages
            .iter()
            .filter(|stage| matches!(stage, SamplingStage::Selection { .. }))
            .count();
        if selections != 1 {
            return Err(ProcessorRefusal::SelectionStageMiscount { found: selections });
        }
        match self.stages.last() {
            Some(SamplingStage::Selection { .. }) => {}
            Some(last) => {
                return Err(ProcessorRefusal::SelectionNotLast {
                    last: last.as_str(),
                });
            }
            None => return Err(ProcessorRefusal::SelectionStageMiscount { found: 0 }),
        }
        Ok(SamplingPipeline {
            version: self.version,
            stages: self.stages,
        })
    }
}

/// What a pipeline needs beyond the logits.
pub struct SamplingContext<'ctx> {
    history: &'ctx [TokenId],
    rng: &'ctx mut LogicalRng,
    constraint: Option<&'ctx mut dyn TokenConstraint>,
    state: &'ctx GenerationState,
}

impl<'ctx> SamplingContext<'ctx> {
    /// Builds the context for one step.
    #[must_use]
    pub fn new(
        history: &'ctx [TokenId],
        rng: &'ctx mut LogicalRng,
        constraint: Option<&'ctx mut dyn TokenConstraint>,
        state: &'ctx GenerationState,
    ) -> Self {
        Self {
            history,
            rng,
            constraint,
            state,
        }
    }

    /// Whether this step carries a constraint that must be applied.
    #[must_use]
    pub const fn has_constraint(&self) -> bool {
        self.constraint.is_some()
    }
}

/// What one step of sampling produced.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplingDraw {
    token: TokenId,
    ranked: Vec<(TokenId, f64)>,
    candidates: u32,
    rng_before: u64,
    rng_after: u64,
    mask: ContentHash,
}

impl SamplingDraw {
    /// The token this step selected.
    #[must_use]
    pub const fn token(&self) -> TokenId {
        self.token
    }

    /// Every surviving candidate with its probability, best first, ties broken on the lower token.
    #[must_use]
    pub fn ranked(&self) -> &[(TokenId, f64)] {
        &self.ranked
    }

    /// How many candidates survived every stage.
    #[must_use]
    pub const fn candidate_count(&self) -> u32 {
        self.candidates
    }

    /// The generator's counter before and after this step.
    ///
    /// Recorded because chapter 21 makes the consumption counter part of what a preemption stores,
    /// and because a rejected speculative proposal is required to leave exactly the deterministic
    /// advance of the generator behind and nothing else.
    #[must_use]
    pub const fn rng_span(&self) -> (u64, u64) {
        (self.rng_before, self.rng_after)
    }

    /// The digest of the candidate set the token was drawn from.
    ///
    /// It is the proof the constraint was in force at the draw: the mask is hashed *after* every
    /// narrowing stage and *before* the selection, and the token is one of its members.
    #[must_use]
    pub const fn candidate_digest(&self) -> &ContentHash {
        &self.mask
    }
}

impl SamplingPipeline {
    /// The ordering version this pipeline was built under.
    #[must_use]
    pub const fn version(&self) -> SamplingOrderVersion {
        self.version
    }

    /// The stages, in the order they run and the order they were recorded in.
    #[must_use]
    pub fn stages(&self) -> &[SamplingStage] {
        &self.stages
    }

    /// Runs one step.
    ///
    /// The walk over `self.stages` is the whole implementation: there is no fixed sequence of calls
    /// anywhere in this function, so the pipeline's data decides what happens and in what order.
    pub fn sample(
        &self,
        logits: &mut Logits,
        context: &mut SamplingContext<'_>,
    ) -> ProcessorResult<SamplingDraw> {
        let has_constraint_stage = self
            .stages
            .iter()
            .any(|stage| matches!(stage, SamplingStage::Constraint));
        if context.has_constraint() && !has_constraint_stage {
            return Err(ProcessorRefusal::ConstraintWithoutStage);
        }
        if has_constraint_stage && !context.has_constraint() {
            return Err(ProcessorRefusal::ConstraintStageWithoutConstraint);
        }
        let mut candidates = logits.all_candidates()?;
        let rng_before = context.rng.counter();
        let mut selected: Option<(TokenId, Vec<(TokenId, f64)>)> = None;
        for stage in &self.stages {
            match stage {
                SamplingStage::SoftCap { cap } => logits.soft_cap(*cap),
                SamplingStage::LogitBias { entries } => {
                    for (token, bias) in entries {
                        logits.add(*token, *bias)?;
                    }
                }
                SamplingStage::RepetitionPenalty { penalty } => {
                    for token in distinct(context.history) {
                        let value = logits.get(token)?;
                        let next = if value > 0.0 {
                            value / penalty
                        } else {
                            value * penalty
                        };
                        logits.set(token, next)?;
                    }
                }
                SamplingStage::FrequencyPenalty { penalty } => {
                    for (token, count) in counted(context.history) {
                        let value = logits.get(token)?;
                        logits.set(token, value - penalty * count as f32)?;
                    }
                }
                SamplingStage::PresencePenalty { penalty } => {
                    for token in distinct(context.history) {
                        let value = logits.get(token)?;
                        logits.set(token, value - penalty)?;
                    }
                }
                SamplingStage::Constraint => {
                    let constraint = context
                        .constraint
                        .as_deref_mut()
                        .ok_or(ProcessorRefusal::ConstraintStageWithoutConstraint)?;
                    let mask = constraint.allowed_tokens(context.state)?;
                    candidates.intersect(&mask)?;
                    if candidates.is_empty() {
                        return Err(ProcessorRefusal::NoCandidateRemains {
                            stage: "the constraint",
                        });
                    }
                }
                SamplingStage::Temperature { temperature } => {
                    if *temperature == 0.0 {
                        let best = logits.argmax_in(&candidates)?;
                        candidates = only(best, &candidates)?;
                    } else {
                        logits.divide_in(&candidates, *temperature)?;
                    }
                }
                SamplingStage::TopK { k } => {
                    candidates = top_k(logits, &candidates, *k)?;
                }
                SamplingStage::TopP { mass } => {
                    candidates = top_p(logits, &candidates, f64::from(*mass))?;
                }
                SamplingStage::MinP { fraction } => {
                    candidates = min_p(logits, &candidates, f64::from(*fraction))?;
                }
                SamplingStage::Typical { mass } => {
                    candidates = typical(logits, &candidates, f64::from(*mass))?;
                }
                SamplingStage::Selection { method } => {
                    // Everything a selection reads is `candidates`, which every narrowing stage
                    // above has already been through. A token the constraint denied is not in it.
                    let ranked = ranked_candidates(logits, &candidates)?;
                    let token = match method {
                        SelectionMethod::Greedy => logits.argmax_in(&candidates)?,
                        SelectionMethod::Seeded | SelectionMethod::BestOf { .. } => {
                            draw(&ranked, context.rng)?
                        }
                        // Unreachable through `SamplingStage::selection`, which is the only way a
                        // selection stage is built. It is spelled out rather than folded into the
                        // greedy arm so that this file can never answer a beam-search request with
                        // an argmax, whatever a later change does to the constructor.
                        SelectionMethod::BeamSearch { .. } => {
                            return Err(ProcessorRefusal::SelectionMethodUnimplemented {
                                method: method.as_str(),
                                missing: MULTI_HYPOTHESIS_FORK,
                            });
                        }
                    };
                    selected = Some((token, ranked));
                }
            }
        }
        let (token, ranked) =
            selected.ok_or(ProcessorRefusal::SelectionStageMiscount { found: 0 })?;
        // Belt and braces, and cheap: the token the pipeline is about to return is a member of the
        // candidate set every stage narrowed. A selection that returned something else would be a
        // defect in this file rather than in the constraint engine, and it stops here either way.
        if !candidates.is_allowed(token)? {
            return Err(ProcessorRefusal::NoCandidateRemains {
                stage: "a selection that returned a token outside the candidate set",
            });
        }
        Ok(SamplingDraw {
            token,
            ranked,
            candidates: candidates.allowed_count(),
            rng_before,
            rng_after: context.rng.counter(),
            mask: candidates.digest()?,
        })
    }

    /// The pipeline as bytes, for the sampler checkpoint the decode commit carries.
    ///
    /// This encodes `self.stages` — the very list [`Self::sample`] walks. There is no second
    /// description of the order to keep in agreement with it.
    pub fn checkpoint_body(&self) -> ProcessorResult<Vec<u8>> {
        let mut writer = CanonicalWriter::new();
        writer.u32(SAMPLING_ORDER_SCHEMA_VERSION);
        writer.u32(self.version.get());
        writer.list(self.stages.len());
        for stage in &self.stages {
            writer.u32(stage.code());
            match stage {
                SamplingStage::SoftCap { cap } => writer.u32(cap.to_bits()),
                SamplingStage::LogitBias { entries } => {
                    writer.list(entries.len());
                    for (token, bias) in entries {
                        writer.u32(token.get());
                        writer.u32(bias.to_bits());
                    }
                }
                SamplingStage::RepetitionPenalty { penalty }
                | SamplingStage::FrequencyPenalty { penalty }
                | SamplingStage::PresencePenalty { penalty } => writer.u32(penalty.to_bits()),
                SamplingStage::Constraint => {}
                SamplingStage::Temperature { temperature } => writer.u32(temperature.to_bits()),
                SamplingStage::TopK { k } => writer.u32(*k),
                SamplingStage::TopP { mass } | SamplingStage::Typical { mass } => {
                    writer.u32(mass.to_bits());
                }
                SamplingStage::MinP { fraction } => writer.u32(fraction.to_bits()),
                SamplingStage::Selection { method } => {
                    writer.u32(method.code());
                    writer.u32(method.width());
                }
            }
        }
        Ok(writer.into_bytes())
    }

    /// Reads a pipeline back from a recorded body.
    ///
    /// The stages go through [`SamplingPipelineBuilder::finish`], so a recorded body whose order is
    /// illegal is refused on the way back in. A resumed request cannot run an order the original
    /// one could not have been built with.
    pub fn from_checkpoint_body(bytes: &[u8]) -> ProcessorResult<Self> {
        let mut reader = BodyReader::new(bytes);
        let schema = reader
            .u32()
            .map_err(|at| malformed(at, "does not begin with a schema version"))?;
        if schema != SAMPLING_ORDER_SCHEMA_VERSION {
            return Err(malformed(
                0,
                "was written under a sampler schema version this build does not have",
            ));
        }
        let version = reader
            .u32()
            .map_err(|at| malformed(at, "does not carry an ordering version"))?;
        let count = reader
            .list()
            .map_err(|at| malformed(at, "does not carry a stage list"))?;
        let mut builder = SamplingPipelineBuilder::for_version(version)?;
        for _ in 0..count {
            let code = reader
                .u32()
                .map_err(|at| malformed(at, "does not carry a stage code"))?;
            let stage = match code {
                0 => {
                    let entries = reader
                        .list()
                        .map_err(|at| malformed(at, "does not carry a bias list"))?;
                    let mut collected = Vec::new();
                    for _ in 0..entries {
                        let token = reader
                            .u32()
                            .map_err(|at| malformed(at, "does not carry a biased token"))?;
                        let bias = reader
                            .u32()
                            .map_err(|at| malformed(at, "does not carry a bias"))?;
                        collected.push((TokenId::new(token), f32::from_bits(bias)));
                    }
                    SamplingStage::logit_bias(collected)?
                }
                1 => SamplingStage::repetition_penalty(read_f32(&mut reader)?)?,
                2 => SamplingStage::frequency_penalty(read_f32(&mut reader)?)?,
                3 => SamplingStage::presence_penalty(read_f32(&mut reader)?)?,
                4 => SamplingStage::Constraint,
                5 => SamplingStage::temperature(read_f32(&mut reader)?)?,
                6 => SamplingStage::top_k(
                    reader
                        .u32()
                        .map_err(|at| malformed(at, "does not carry a top-k count"))?,
                )?,
                7 => SamplingStage::top_p(read_f32(&mut reader)?)?,
                8 => SamplingStage::min_p(read_f32(&mut reader)?)?,
                9 => SamplingStage::typical(read_f32(&mut reader)?)?,
                11 => SamplingStage::soft_cap(read_f32(&mut reader)?)?,
                10 => {
                    let method = reader
                        .u32()
                        .map_err(|at| malformed(at, "does not carry a selection method"))?;
                    let width = reader
                        .u32()
                        .map_err(|at| malformed(at, "does not carry a selection width"))?;
                    let method = match method {
                        0 => SelectionMethod::Greedy,
                        1 => SelectionMethod::Seeded,
                        2 => SelectionMethod::BeamSearch { beams: width },
                        3 => SelectionMethod::BestOf { candidates: width },
                        _ => {
                            return Err(malformed(
                                reader.at(),
                                "names a selection method this build does not have",
                            ));
                        }
                    };
                    SamplingStage::selection(method)?
                }
                _ => {
                    return Err(malformed(
                        reader.at(),
                        "names a sampling stage this build does not have",
                    ));
                }
            };
            builder = builder.then(stage);
        }
        reader
            .finish()
            .map_err(|at| malformed(at, "carries bytes past the end of the stage list"))?;
        builder.finish()
    }

    /// The digest of the recorded pipeline.
    pub fn digest(&self) -> ProcessorResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.bytes(&self.checkpoint_body()?);
        let domain = SchemaId::new("sampling-pipeline-order", SAMPLING_ORDER_SCHEMA_VERSION)?;
        Ok(writer.hash(domain)?)
    }

    /// The checkpoint the decode commit carries for the sampler.
    ///
    /// Always [`CheckpointKind::Sampler`]. The kind is not an argument, so a sampler checkpoint
    /// cannot be put in the constraint or generator slot.
    pub fn checkpoint(&self) -> ProcessorResult<Checkpoint> {
        Ok(Checkpoint::new(CheckpointKind::Sampler, self.digest()?))
    }
}

const fn malformed(at: usize, reason: &'static str) -> ProcessorRefusal {
    ProcessorRefusal::MalformedSamplerCheckpoint { at, reason }
}

fn read_f32(reader: &mut BodyReader<'_>) -> ProcessorResult<f32> {
    let bits = reader
        .u32()
        .map_err(|at| malformed(at, "does not carry a parameter"))?;
    Ok(f32::from_bits(bits))
}

// ---- narrowing ----------------------------------------------------------------------------------

/// A mask allowing exactly one token of an existing candidate set.
fn only(token: TokenId, candidates: &TokenMask) -> ProcessorResult<TokenMask> {
    let mut narrowed = TokenMask::deny_all(candidates.vocabulary());
    narrowed.allow(token)?;
    Ok(narrowed)
}

/// The candidates ranked by probability, best first, ties broken on the lower token id.
///
/// The whole ranking, for the two callers that genuinely need the whole ranking: the terminal
/// selection, whose draw walks the distribution in order, and `typical`, whose entropy is summed in
/// that order. The truncation stages ask [`ordered_head`] for a prefix instead.
fn ranked_candidates(
    logits: &Logits,
    candidates: &TokenMask,
) -> ProcessorResult<Vec<(TokenId, f64)>> {
    let mut ranked = logits.probabilities_in(candidates)?.into_pairs();
    rank_descending(&mut ranked);
    Ok(ranked)
}

fn top_k(logits: &Logits, candidates: &TokenMask, k: u32) -> ProcessorResult<TokenMask> {
    truncate(logits, candidates, Head::Count(k as usize), "top-k")
}

fn top_p(logits: &Logits, candidates: &TokenMask, mass: f64) -> ProcessorResult<TokenMask> {
    truncate(logits, candidates, Head::Mass(mass), "top-p")
}

/// The shortest prefix of the ranking that answers `want`, as a mask.
///
/// The ranking is not built. [`ordered_head`] estimates a prefix long enough to contain the answer,
/// [`prefix_answering`] walks it, and a prefix that turned out to be too short is replaced by the
/// whole ranking rather than kept. The estimate therefore decides how much work happens and nothing
/// about what comes out: `the_shortened_top_p_keeps_the_set_the_full_ranking_kept` compares the
/// answer against the full ranking on eight rows, and
/// `a_ranking_that_runs_out_before_the_answer_is_reported_rather_than_kept` is the test on the
/// second half of that sentence.
fn truncate(
    logits: &Logits,
    candidates: &TokenMask,
    want: Head,
    stage: &'static str,
) -> ProcessorResult<TokenMask> {
    let pool = logits.probabilities_in(candidates)?;
    let vocabulary = candidates.vocabulary();
    let head = ordered_head(&pool, want);
    let kept = match prefix_answering(&head, want, vocabulary)? {
        Some(kept) => kept,
        // The head *is* the whole ranking and it still does not answer: `top-k` was asked for more
        // candidates than exist, or a cumulative sum rounded a hair below its target. Both mean
        // every candidate is kept, which is what the full ranking did in the same position.
        None if head.len() == pool.len() => all_of(&head, vocabulary)?,
        None => {
            let ranking = ordered_head(&pool, Head::Everything);
            match prefix_answering(&ranking, want, vocabulary)? {
                Some(kept) => kept,
                None => all_of(&ranking, vocabulary)?,
            }
        }
    };
    if kept.is_empty() {
        return Err(ProcessorRefusal::NoCandidateRemains { stage });
    }
    Ok(kept)
}

/// The shortest prefix of `head` that answers `want`, or nothing when `head` runs out first.
///
/// `head` must be a prefix of the full descending ranking, which is what [`ordered_head`] returns.
/// Given that, the walk here is the full ranking's walk: the same entries in the same order, so the
/// running sum is the running sum the full ranking would have produced and the entry it stops on is
/// the entry the full ranking would have stopped on.
///
/// The `None` is the whole safety of the estimate. Answering `Some` with a prefix that never
/// reached the mass would keep a smaller nucleus than the ranking keeps, and it would do it
/// silently.
pub(crate) fn prefix_answering(
    head: &[(TokenId, f64)],
    want: Head,
    vocabulary: VocabularySize,
) -> ProcessorResult<Option<TokenMask>> {
    match want {
        Head::Everything => Ok(Some(all_of(head, vocabulary)?)),
        Head::Count(count) => {
            if head.len() < count {
                return Ok(None);
            }
            let mut kept = TokenMask::deny_all(vocabulary);
            for (token, _) in head.iter().take(count) {
                kept.allow(*token)?;
            }
            Ok(Some(kept))
        }
        Head::Mass(mass) => {
            let mut kept = TokenMask::deny_all(vocabulary);
            let mut cumulative = 0.0_f64;
            for (token, probability) in head {
                kept.allow(*token)?;
                cumulative += probability;
                if cumulative >= mass {
                    return Ok(Some(kept));
                }
            }
            Ok(None)
        }
    }
}

/// Every candidate of a ranking, as a mask.
fn all_of(ranking: &[(TokenId, f64)], vocabulary: VocabularySize) -> ProcessorResult<TokenMask> {
    let mut kept = TokenMask::deny_all(vocabulary);
    for (token, _) in ranking {
        kept.allow(*token)?;
    }
    Ok(kept)
}

fn min_p(logits: &Logits, candidates: &TokenMask, fraction: f64) -> ProcessorResult<TokenMask> {
    let pool = logits.probabilities_in(candidates)?;
    // The largest probability, which is what the first entry of the full ranking is. No order is
    // needed to find it and none is needed to apply it: the floor is a value, and which side of it
    // a candidate falls on does not depend on what its neighbours do. The names are not needed for
    // it either, which is why this reads the probabilities alone.
    let best = pool
        .probabilities()
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if pool.is_empty() || best == f64::NEG_INFINITY {
        return Err(ProcessorRefusal::NoCandidateRemains { stage: "min-p" });
    }
    let floor = best * fraction;
    let mut kept = TokenMask::deny_all(candidates.vocabulary());
    for (token, probability) in pool.iter() {
        if probability >= floor {
            kept.allow(token)?;
        }
    }
    if kept.is_empty() {
        return Err(ProcessorRefusal::NoCandidateRemains { stage: "min-p" });
    }
    Ok(kept)
}

// ---- the ranked head, without ranking everything ------------------------------------------------

/// How much of the ranking a truncation stage needs.
#[derive(Clone, Copy)]
pub(crate) enum Head {
    /// At least this many candidates.
    Count(usize),
    /// Enough candidates for their probabilities to sum to at least this much.
    Mass(f64),
    /// All of them. The fallback when an estimate came up short.
    Everything,
}

/// A pool below which estimating the head costs more than ranking the whole thing.
const SMALLEST_ESTIMATED_POOL: usize = 4_096;

/// How many of a probability's leading bits index a bucket: sign, exponent and four of the mantissa,
/// which is sixteen buckets per octave.
const BUCKET_SHIFT: u32 = 48;

/// One bucket per value of the leading [`BUCKET_SHIFT`] bits a probability in `[0, 1]` can carry.
/// `1.0` is `0x3FF0_0000_0000_0000`, so `0x3FF1` buckets is every value and one spare.
const BUCKETS: usize = 0x3FF1;

/// A **prefix of the full descending ranking**, long enough to answer `want`.
///
/// This is the whole of what `top-p` and `top-k` needed a sort for, and it is the whole reason they
/// no longer pay for one. Two properties make the short answer as good as the long one:
///
/// - **The head is a prefix of the full ranking.** It is `{candidate : probability >= threshold}`
///   for a threshold that is one of the bucket boundaries, so every candidate the full ranking would
///   have put ahead of a member is a member. Ties are not split: a threshold admits either all of an
///   equal-probability group or none of it.
/// - **Its cumulative sum is the full ranking's cumulative sum.** Same values, same descending
///   order, same additions, so `top-p`'s running total is bit for bit the one the full sort
///   produced. The estimate decides how much work is done, and nothing else.
///
/// The bucketing is a histogram over the leading bits of the probability, which for a non-negative
/// `f64` order the same way the value does. It is an estimate in one direction only: a head that is
/// bigger than it needed to be is slower and identical, and a head that is too small is caught by
/// the caller, which asks again for [`Head::Everything`].
fn ordered_head(pool: &CandidateProbabilities, want: Head) -> Vec<(TokenId, f64)> {
    let estimating = pool.len() >= SMALLEST_ESTIMATED_POOL;
    let threshold = match want {
        Head::Count(count) if estimating => {
            bucket_floor(pool.probabilities(), Weigh::One, count_as_mass(count))
        }
        Head::Mass(mass) if estimating => {
            bucket_floor(pool.probabilities(), Weigh::Probability, mass)
        }
        _ => 0.0,
    };
    let mut head: Vec<(TokenId, f64)> = pool.above(threshold);
    rank_descending(&mut head);
    head
}

/// What a bucket accumulates: one per candidate for `top-k`, the probability itself for `top-p`.
#[derive(Clone, Copy)]
enum Weigh {
    One,
    Probability,
}

/// The lowest probability of the highest buckets whose contents already answer `wanted`.
///
/// Returns `0.0` — keep everything — when the buckets never get there, which is what a cumulative
/// sum that rounds a hair below its target produces.
fn bucket_floor(probabilities: &[f64], weigh: Weigh, wanted: f64) -> f64 {
    let mut sums = vec![0.0_f64; BUCKETS];
    for probability in probabilities {
        // `bucket_of` clamps into range, so this is the arithmetic being carried rather than a
        // fallible lookup; the `if let` is how that is spelled without indexing.
        if let Some(slot) = sums.get_mut(bucket_of(*probability)) {
            *slot += match weigh {
                Weigh::One => 1.0,
                Weigh::Probability => *probability,
            };
        }
    }
    let mut running = 0.0_f64;
    for (bucket, sum) in sums.iter().enumerate().rev() {
        running += sum;
        if running >= wanted {
            return f64::from_bits((bucket as u64) << BUCKET_SHIFT);
        }
    }
    0.0
}

/// A candidate count as the bucket sums count it.
///
/// A vocabulary is a `u32` and every count here comes from one, so the value is exact; `top-k`'s `k`
/// is a `u32` for the same reason.
fn count_as_mass(count: usize) -> f64 {
    u32::try_from(count).map_or(f64::INFINITY, f64::from)
}

/// Sorts candidates by probability, best first, ties broken on the lower token id.
///
/// The comparison is a total order written out: `f64` has no `Ord`, and a comparator that answered
/// `Equal` for a `NaN` would make the order depend on the sort's implementation. The probabilities
/// cannot be `NaN` here — `Logits::new` refused one — and the tie-break is the token id, so the
/// order is total and reproducible. Written once, because two spellings of one order are two orders
/// waiting to disagree.
///
/// **`sort_unstable_by` and not `sort_by`, and the reason is the tie-break.** A candidate set holds
/// each token once, so two entries are never equal under this comparison, so there is no pair whose
/// relative order a stable sort would be preserving — the two sorts produce the same permutation,
/// and the unstable one does it without allocating a second copy of the ranking. On a row that does
/// not arrive sorted that is the difference between 18.4 ms and 4.3 ms at `qwen38-27b-Q4_K_M`'s
/// vocabulary; see `evidence/TF-P02-034/step19-sampling-cost.md`.
fn rank_descending(entries: &mut [(TokenId, f64)]) {
    entries.sort_unstable_by(|left, right| {
        right
            .1
            .partial_cmp(&left.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(left.0.cmp(&right.0))
    });
}

/// Which bucket a probability falls in. Monotone in the value, because a non-negative `f64` orders
/// the same way its bit pattern does.
fn bucket_of(probability: f64) -> usize {
    let bucket = (probability.to_bits() >> BUCKET_SHIFT) as usize;
    bucket.min(BUCKETS - 1)
}

/// Typical sampling: keep the candidates whose surprisal is closest to the distribution's entropy.
fn typical(logits: &Logits, candidates: &TokenMask, mass: f64) -> ProcessorResult<TokenMask> {
    let ranked = ranked_candidates(logits, candidates)?;
    let entropy: f64 = ranked
        .iter()
        .filter(|entry| entry.1 > 0.0)
        .map(|entry| -entry.1 * entry.1.ln())
        .sum();
    let mut scored: Vec<(TokenId, f64, f64)> = ranked
        .iter()
        .map(|(token, probability)| {
            let surprisal = if *probability > 0.0 {
                -probability.ln()
            } else {
                f64::INFINITY
            };
            (*token, *probability, (surprisal - entropy).abs())
        })
        .collect();
    scored.sort_by(|left, right| {
        left.2
            .partial_cmp(&right.2)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(left.0.cmp(&right.0))
    });
    let mut kept = TokenMask::deny_all(candidates.vocabulary());
    let mut cumulative = 0.0_f64;
    for (token, probability, _) in &scored {
        kept.allow(*token)?;
        cumulative += probability;
        if cumulative >= mass {
            break;
        }
    }
    if kept.is_empty() {
        return Err(ProcessorRefusal::NoCandidateRemains { stage: "typical" });
    }
    Ok(kept)
}

/// One draw from a ranked, normalized distribution.
///
/// The ranking is deterministic, so the same generator state over the same distribution selects the
/// same token — which is what makes a recorded seed reproduce a whole sequence and not just one
/// draw.
fn draw(ranked: &[(TokenId, f64)], rng: &mut LogicalRng) -> ProcessorResult<TokenId> {
    let point = rng.next_unit()?;
    let mut cumulative = 0.0_f64;
    for (token, probability) in ranked {
        cumulative += probability;
        if point < cumulative {
            return Ok(*token);
        }
    }
    // Floating-point rounding can leave the cumulative sum a fraction below one. The last candidate
    // is the answer then, and it is the last candidate rather than an error because the alternative
    // is a request that fails on a rounding difference.
    ranked
        .last()
        .map(|entry| entry.0)
        .ok_or(ProcessorRefusal::NoCandidateRemains {
            stage: "the distribution the draw ranged over",
        })
}

fn distinct(history: &[TokenId]) -> Vec<TokenId> {
    let mut seen: Vec<TokenId> = Vec::new();
    for token in history {
        if !seen.contains(token) {
            seen.push(*token);
        }
    }
    seen
}

fn counted(history: &[TokenId]) -> Vec<(TokenId, u32)> {
    let mut counts: BTreeMap<TokenId, u32> = BTreeMap::new();
    for token in history {
        let slot = counts.entry(*token).or_insert(0);
        *slot = slot.saturating_add(1);
    }
    counts.into_iter().collect()
}

// ---- reading a canonical body back --------------------------------------------------------------

/// Reads back the tagged byte string [`CanonicalWriter`] produces.
///
/// It is a *reader for an existing format*, not a second encoder: the tags, widths and byte order
/// are `tenta_request_runtime::canonical::CanonicalWriter`'s, and a mismatch between the two shows
/// up as a refusal from every round trip in this crate's tests rather than as a silent
/// reinterpretation.
pub(crate) struct BodyReader<'body> {
    bytes: &'body [u8],
    at: usize,
}

impl<'body> BodyReader<'body> {
    pub(crate) const fn new(bytes: &'body [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    pub(crate) const fn at(&self) -> usize {
        self.at
    }

    /// Reads one `u32`. `Err` carries the offset reading stopped at.
    pub(crate) fn u32(&mut self) -> Result<u32, usize> {
        self.tag(b'i')?;
        let start = self.at;
        let slice = self.bytes.get(start..start + 4).ok_or(start)?;
        let value = u32::from_be_bytes(slice.try_into().map_err(|_| start)?);
        self.at = start + 4;
        Ok(value)
    }

    /// Reads one `u64`.
    pub(crate) fn u64(&mut self) -> Result<u64, usize> {
        self.tag(b'l')?;
        let start = self.at;
        let slice = self.bytes.get(start..start + 8).ok_or(start)?;
        let value = u64::from_be_bytes(slice.try_into().map_err(|_| start)?);
        self.at = start + 8;
        Ok(value)
    }

    /// Reads a list header and answers its declared length.
    ///
    /// The length is checked against the bytes that remain, so a declared count of `u64::MAX`
    /// cannot make a caller loop over a body that is forty bytes long.
    pub(crate) fn list(&mut self) -> Result<u64, usize> {
        self.tag(b'n')?;
        let start = self.at;
        let slice = self.bytes.get(start..start + 8).ok_or(start)?;
        let count = u64::from_be_bytes(slice.try_into().map_err(|_| start)?);
        self.at = start + 8;
        // The shortest encoding of one element is a five-byte `u32`, so a body of `n` bytes cannot
        // hold more than `n / 5` elements. Refusing here means a malformed count is a refusal and
        // never an allocation or a loop the caller chose the length of.
        let remaining = (self.bytes.len() - self.at) as u64;
        if count > remaining / 5 + 1 {
            return Err(start);
        }
        Ok(count)
    }

    /// Refuses trailing bytes.
    pub(crate) fn finish(self) -> Result<(), usize> {
        if self.at == self.bytes.len() {
            Ok(())
        } else {
            Err(self.at)
        }
    }

    fn tag(&mut self, expected: u8) -> Result<(), usize> {
        let found = self.bytes.get(self.at).copied().ok_or(self.at)?;
        if found != expected {
            return Err(self.at);
        }
        self.at += 1;
        Ok(())
    }
}
