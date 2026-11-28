// =============================================================================
// File: transforms.rs
// Description: Executing the ordered output transform pipeline of chapter 9.1 — a list this
//              module walks, never a sequence of calls it hard-codes.
// Example: OutputTransformProgram::compile(&pipeline, &registry)?.apply(&mut logits)?
// =============================================================================

//! Chapter 9.1: *"`ModelOutputTransformPipeline` keeps the order of logit scale, softcap,
//! masking/suppression, processors and final transformations as part of the model fingerprint."*
//!
//! The sentence has two halves and both are load-bearing.
//!
//! **The order is part of the fingerprint.** That is `tenta-plan`'s job — the pipeline is a field
//! of `StatefulVariantFingerprint` and its canonical encoding writes every stage in order — and
//! nothing here recomputes it. Two pipelines that differ only by the position of two stages have
//! different fingerprints because the encoder saw a different list, not because this module said
//! so.
//!
//! **The order is therefore data.** [`OutputTransformProgram::apply`] iterates the stages the
//! pipeline declared. There is no function in this file that calls scale, then softcap, then
//! suppression: a model whose pipeline puts its per-token processors before its suppression gets
//! exactly that, and it computes something different from a model that does not.
//!
//! ## Where the canonical order lives
//!
//! In `tenta-ir`, as [`OutputTransformOrderingVersion::canonical_order`] — one table, and this file
//! reads it rather than restating it. The other reader is `tenta-ir-verifier`'s
//! `check_output_pipeline`, which applies the same rule to a module before it is compiled; this one
//! applies it to a pipeline before it is executed. Neither holds a copy.
//!
//! The one deliberate difference from the verifier: where it skips a stage kind that the declared
//! version's table does not mention, this refuses. A build that grew a stage kind without adding it
//! to an ordering version would otherwise execute it in whatever position it was written in, and an
//! unplaced stage is exactly the thing the ordering version exists to prevent.
//!
//! ## Suppression survives
//!
//! [`crate::logits`] spells a suppressed token `-inf` and says it survives every later stage. Only
//! one transform here could undo that — [`OutputTransformSemantics::Softcap`], whose
//! `cap * tanh(x / cap)` maps `-inf` to `-cap`, a perfectly selectable value. So softcap leaves
//! `-inf` alone, and scale and gain refuse a non-positive factor, which is the other way a
//! suppressed token could come back (as `+inf`, winning every draw).

use crate::error::{ProcessorRefusal, ProcessorResult};
use crate::logits::Logits;
use std::collections::{BTreeMap, BTreeSet};
use tenta_ir::{
    ModelOutputTransformPipeline, OutputTransformOrderingVersion, OutputTransformStage,
    OutputTransformStageKind,
};
use tenta_request_runtime::TokenId;

/// What one registered transform does to the logits.
///
/// Every variant is `#[non_exhaustive]`, so outside this crate the checked constructors are the
/// only way to build one. Inside it, [`Self::validate`] is called again at registration: a variant
/// assembled by hand still cannot reach [`OutputTransformProgram::apply`] without being checked.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum OutputTransformSemantics {
    /// Multiplies every logit by a factor. The `logit scale` stage.
    #[non_exhaustive]
    Scale { factor: f32 },
    /// `cap * tanh(x / cap)`, leaving a suppressed logit suppressed. The `softcap` stage.
    #[non_exhaustive]
    Softcap { cap: f32 },
    /// Sets the named tokens to negative infinity. The `masking and suppression` stage.
    #[non_exhaustive]
    Suppress { tokens: Vec<TokenId> },
    /// Adds a per-token bias. A `processor` stage.
    #[non_exhaustive]
    Bias { entries: Vec<(TokenId, f32)> },
    /// Multiplies the named tokens by a per-token factor. Also a `processor` stage.
    ///
    /// It exists because a stage order is only observable when two stages of *one* kind do not
    /// commute. Bias and gain are both processors, both legal in either order under any ordering
    /// version that admits two processor stages, and `bias then gain` is not `gain then bias`.
    /// Without it the pipeline order would be a claim with no experiment behind it.
    #[non_exhaustive]
    Gain { entries: Vec<(TokenId, f32)> },
    /// Subtracts the largest logit, so the vector is comparable across steps. The `final` stage.
    #[non_exhaustive]
    Renormalize,
}

impl OutputTransformSemantics {
    /// A logit scale, refusing a factor that is not finite and positive.
    ///
    /// Zero erases the model's answer and leaves every token tied; a negative factor inverts the
    /// ranking and turns a suppressed `-inf` into a `+inf` that wins every draw. Neither is
    /// something a caller asks for on purpose, and neither is clamped.
    pub fn scale(factor: f32) -> ProcessorResult<Self> {
        let semantics = Self::Scale { factor };
        semantics.validate()?;
        Ok(semantics)
    }

    /// A softcap, refusing a cap that is not finite and positive.
    pub fn softcap(cap: f32) -> ProcessorResult<Self> {
        let semantics = Self::Softcap { cap };
        semantics.validate()?;
        Ok(semantics)
    }

    /// A suppression list, refusing a token named twice.
    pub fn suppress(tokens: Vec<TokenId>) -> ProcessorResult<Self> {
        let semantics = Self::Suppress { tokens };
        semantics.validate()?;
        Ok(semantics)
    }

    /// A per-token bias, refusing a token named twice and a bias that is not finite.
    pub fn bias(entries: Vec<(TokenId, f32)>) -> ProcessorResult<Self> {
        let semantics = Self::Bias { entries };
        semantics.validate()?;
        Ok(semantics)
    }

    /// A per-token gain, refusing a token named twice and a factor that is not finite and positive.
    pub fn gain(entries: Vec<(TokenId, f32)>) -> ProcessorResult<Self> {
        let semantics = Self::Gain { entries };
        semantics.validate()?;
        Ok(semantics)
    }

    /// The final renormalization. It carries no parameter, so there is nothing to check.
    #[must_use]
    pub const fn renormalize() -> Self {
        Self::Renormalize
    }

    /// Which stage kind this semantics belongs to.
    ///
    /// A transform registered under any other kind is refused, so the stage kind a pipeline
    /// declares and the arithmetic that runs cannot come apart.
    #[must_use]
    pub const fn stage_kind(&self) -> OutputTransformStageKind {
        match self {
            Self::Scale { .. } => OutputTransformStageKind::LogitScale,
            Self::Softcap { .. } => OutputTransformStageKind::Softcap,
            Self::Suppress { .. } => OutputTransformStageKind::MaskingAndSuppression,
            Self::Bias { .. } | Self::Gain { .. } => OutputTransformStageKind::Processor,
            Self::Renormalize => OutputTransformStageKind::Final,
        }
    }

    /// The name this semantics prints in a refusal.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Scale { .. } => "scale",
            Self::Softcap { .. } => "softcap",
            Self::Suppress { .. } => "suppress",
            Self::Bias { .. } => "bias",
            Self::Gain { .. } => "gain",
            Self::Renormalize => "renormalize",
        }
    }

    /// Checks the parameters, naming the first one that is out of range.
    ///
    /// Called by every constructor and again by [`OutputTransformRegistry::register`], so there is
    /// no path from an unchecked variant to an execution.
    pub fn validate(&self) -> ProcessorResult<()> {
        match self {
            Self::Scale { factor } => Self::require_positive(*factor, "scale.factor"),
            Self::Softcap { cap } => Self::require_positive(*cap, "softcap.cap"),
            Self::Suppress { tokens } => Self::require_distinct(tokens.iter().copied(), "suppress"),
            Self::Bias { entries } => {
                for (token, value) in entries {
                    if !value.is_finite() {
                        return Err(ProcessorRefusal::NonFiniteLogit { token: token.get() });
                    }
                }
                Self::require_distinct(entries.iter().map(|(token, _)| *token), "bias")
            }
            Self::Gain { entries } => {
                for (_, value) in entries {
                    Self::require_positive(*value, "gain.factor")?;
                }
                Self::require_distinct(entries.iter().map(|(token, _)| *token), "gain")
            }
            Self::Renormalize => Ok(()),
        }
    }

    fn require_positive(value: f32, parameter: &'static str) -> ProcessorResult<()> {
        if !value.is_finite() {
            return Err(ProcessorRefusal::SamplingParameterRefused {
                parameter,
                reason: "is not a finite number",
            });
        }
        if value <= 0.0 {
            return Err(ProcessorRefusal::SamplingParameterRefused {
                parameter,
                reason: "is not positive, and a non-positive factor either erases the model's \
                         answer or turns a suppressed token into one that wins every draw",
            });
        }
        Ok(())
    }

    fn require_distinct<I>(tokens: I, stage: &'static str) -> ProcessorResult<()>
    where
        I: Iterator<Item = TokenId>,
    {
        let mut seen = BTreeSet::new();
        for token in tokens {
            if !seen.insert(token) {
                return Err(ProcessorRefusal::DuplicateSamplingStage { stage });
            }
        }
        Ok(())
    }

    /// Runs this transform over the whole logit vector.
    fn apply(&self, logits: &mut Logits) -> ProcessorResult<()> {
        match self {
            Self::Scale { factor } => {
                for token in logits.vocabulary().tokens() {
                    let value = logits.get(token)?;
                    // A suppressed logit multiplied by a positive factor is still `-inf`, so
                    // suppression needs no special case here.
                    logits.set(token, value * factor)?;
                }
                Ok(())
            }
            Self::Softcap { cap } => {
                for token in logits.vocabulary().tokens() {
                    let value = logits.get(token)?;
                    if value == f32::NEG_INFINITY {
                        // `cap * tanh(-inf / cap)` is `-cap`, which is selectable. A softcap that
                        // un-suppressed a token would undo a decision an earlier stage made.
                        continue;
                    }
                    logits.set(token, cap * (value / cap).tanh())?;
                }
                Ok(())
            }
            Self::Suppress { tokens } => {
                for token in tokens {
                    logits.suppress(*token)?;
                }
                Ok(())
            }
            Self::Bias { entries } => {
                for (token, delta) in entries {
                    logits.add(*token, *delta)?;
                }
                Ok(())
            }
            Self::Gain { entries } => {
                for (token, factor) in entries {
                    let value = logits.get(*token)?;
                    logits.set(*token, value * factor)?;
                }
                Ok(())
            }
            Self::Renormalize => {
                let mut peak = f32::NEG_INFINITY;
                for token in logits.vocabulary().tokens() {
                    let value = logits.get(token)?;
                    if value > peak {
                        peak = value;
                    }
                }
                if !peak.is_finite() {
                    // Every token is suppressed. Subtracting `-inf` from `-inf` is a `NaN`, and a
                    // vector of `NaN`s is a distribution in which every comparison is false.
                    return Err(ProcessorRefusal::NoCandidateRemains {
                        stage: "the final renormalization, whose logits are all suppressed",
                    });
                }
                for token in logits.vocabulary().tokens() {
                    let value = logits.get(token)?;
                    if value == f32::NEG_INFINITY {
                        continue;
                    }
                    logits.set(token, value - peak)?;
                }
                Ok(())
            }
        }
    }
}

/// What each registered transform identity does.
///
/// The key is the whole [`OutputTransformStage`] — the stage kind together with the registered
/// semantic identity — because that pair is what a pipeline names and what has to resolve. Keying
/// on the identity alone would make "which kind was this registered under?" a second fact to check
/// after the lookup, and a second fact to check is a fact somebody forgets to check.
///
/// `Default` is derived, and it is not a value this type invents: an empty registry resolves
/// nothing, so every pipeline compiled against one is refused with
/// [`ProcessorRefusal::UnknownOutputTransform`]. "Nothing is registered" is the fail-closed value,
/// which is the one case the tree's rule against a security-relevant `Default` does not cover.
#[derive(Clone, Debug, Default)]
pub struct OutputTransformRegistry {
    entries: BTreeMap<OutputTransformStage, OutputTransformSemantics>,
}

impl OutputTransformRegistry {
    /// A registry with nothing in it.
    ///
    /// Empty *is* the fail-closed value here, not a convenient default: a pipeline compiled against
    /// an empty registry resolves no stage and is refused. That is why [`Default`] is derived
    /// without argument — there is no security-relevant value being invented, only the absence of
    /// every transform.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Registers what one stage's transform does.
    ///
    /// Refuses two things: semantics whose [`OutputTransformSemantics::stage_kind`] is not the
    /// stage's kind, and a second registration of the same stage.
    pub fn register(
        &mut self,
        stage: OutputTransformStage,
        semantics: OutputTransformSemantics,
    ) -> ProcessorResult<()> {
        semantics.validate()?;
        if semantics.stage_kind() != stage.kind {
            return Err(ProcessorRefusal::UnknownOutputTransform {
                stage: stage.kind,
                transform: transform_spelling(&stage),
            });
        }
        if self.entries.contains_key(&stage) {
            return Err(ProcessorRefusal::DuplicateOutputStage {
                stage: stage.kind,
                transform: transform_spelling(&stage),
            });
        }
        self.entries.insert(stage, semantics);
        Ok(())
    }

    /// What one stage does, or nothing.
    ///
    /// `None` is never a permission to skip the stage: [`OutputTransformProgram::compile`] turns it
    /// into [`ProcessorRefusal::UnknownOutputTransform`].
    #[must_use]
    pub fn get(&self, stage: &OutputTransformStage) -> Option<&OutputTransformSemantics> {
        self.entries.get(stage)
    }

    /// How many stages are registered.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// One resolved stage: the kind the pipeline declared and the arithmetic that runs.
#[derive(Clone, Debug, PartialEq)]
struct CompiledStage {
    kind: OutputTransformStageKind,
    semantics: OutputTransformSemantics,
}

/// An output transform pipeline, resolved against a registry and ready to run.
///
/// The stages are held in the order the pipeline declared them and are walked in that order. There
/// is no second list: [`Self::stage_kinds`] reads the same vector [`Self::apply`] executes.
#[derive(Clone, Debug, PartialEq)]
pub struct OutputTransformProgram {
    ordering_version: OutputTransformOrderingVersion,
    stages: Vec<CompiledStage>,
}

impl OutputTransformProgram {
    /// Compiles a pipeline against a registry.
    ///
    /// Five refusals, in the order they are checked: a pipeline with no ordering version, an
    /// ordering version this build does not know, an empty stage list, stages in an order the
    /// version's table does not permit, and a stage the registry does not resolve.
    pub fn compile(
        pipeline: &ModelOutputTransformPipeline,
        registry: &OutputTransformRegistry,
    ) -> ProcessorResult<Self> {
        let ordering_version = pipeline
            .ordering_version
            .ok_or(ProcessorRefusal::OutputPipelineWithoutOrderingVersion)?;
        let order = ordering_version.canonical_order().ok_or(
            ProcessorRefusal::UnknownOutputOrderingVersion {
                version: ordering_version,
            },
        )?;
        if pipeline.stages.is_empty() {
            return Err(ProcessorRefusal::EmptyOutputPipeline);
        }

        let found: Vec<OutputTransformStageKind> =
            pipeline.stages.iter().map(|stage| stage.kind).collect();
        let out_of_order = || ProcessorRefusal::OutputStageOutOfOrder {
            expected: order.to_vec(),
            found: found.clone(),
        };
        let mut previous: Option<usize> = None;
        for kind in &found {
            // A kind the declared version's table does not place is refused rather than skipped:
            // an unplaced stage would run wherever it happened to be written.
            let index = order
                .iter()
                .position(|candidate| candidate == kind)
                .ok_or_else(out_of_order)?;
            if previous.is_some_and(|last| index < last) {
                return Err(out_of_order());
            }
            previous = Some(index);
        }

        let mut seen: BTreeSet<&OutputTransformStage> = BTreeSet::new();
        let mut stages = Vec::with_capacity(pipeline.stages.len());
        for stage in &pipeline.stages {
            if !seen.insert(stage) {
                return Err(ProcessorRefusal::DuplicateOutputStage {
                    stage: stage.kind,
                    transform: transform_spelling(stage),
                });
            }
            let semantics =
                registry
                    .get(stage)
                    .ok_or_else(|| ProcessorRefusal::UnknownOutputTransform {
                        stage: stage.kind,
                        transform: transform_spelling(stage),
                    })?;
            stages.push(CompiledStage {
                kind: stage.kind,
                semantics: semantics.clone(),
            });
        }
        Ok(Self {
            ordering_version,
            stages,
        })
    }

    /// Which ordering this program follows.
    #[must_use]
    pub const fn ordering_version(&self) -> OutputTransformOrderingVersion {
        self.ordering_version
    }

    /// The stage kinds, in execution order.
    ///
    /// An iterator over the vector [`Self::apply`] walks rather than a second list kept beside it.
    pub fn stage_kinds(&self) -> impl Iterator<Item = OutputTransformStageKind> + '_ {
        self.stages.iter().map(|stage| stage.kind)
    }

    /// How many stages run.
    #[must_use]
    pub fn len(&self) -> usize {
        self.stages.len()
    }

    /// Whether the program runs nothing. It never does — [`Self::compile`] refuses an empty
    /// pipeline — and the accessor exists because clippy asks for it beside [`Self::len`].
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.stages.is_empty()
    }

    /// Runs every stage, in the order the pipeline declared.
    ///
    /// This loop is the whole implementation of "the order is data". Swap two stages in the
    /// pipeline and this walks them the other way round; there is no arm here that knows what
    /// should come first.
    pub fn apply(&self, logits: &mut Logits) -> ProcessorResult<()> {
        for stage in &self.stages {
            stage.semantics.apply(logits)?;
        }
        Ok(())
    }
}

/// How a registered semantic identity is spelled in a refusal.
///
/// Namespace, name and version. The schema hash is part of the identity and part of the map key,
/// so two entries that differ only in it do not collide; it is left out of the *message* because a
/// digest in a sentence is not something an operator reads.
fn transform_spelling(stage: &OutputTransformStage) -> String {
    format!(
        "{}/{}/{}",
        stage.transform.namespace(),
        stage.transform.name(),
        stage.transform.version()
    )
}
