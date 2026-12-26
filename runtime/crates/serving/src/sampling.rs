// =============================================================================
// File: sampling.rs
// Description: Step 19 for the serving core: chapter 21's ordered output transforms, built from
//              one request's own generation parameters and run on that request's real logits.
// Example: let step = OrderedSampling::for_request(&parameters)?;
// =============================================================================

//! `TF-P02-022` built the ordered output transform layer in `tenta-processors` — logit bias,
//! penalties, constraints, temperature, the narrowing stages and the selection, in chapter 21's
//! order — and `TF-P02-034` gave the flow a contract for it. Until this module existed the only
//! implementation of that contract on the serving path lived in `runtime/tools/tenta`, installed
//! **no** temperature stage and **no** nucleus stage, and refused any request that asked for one.
//! The two configuration keys were read at `entry.rs` and dropped.
//!
//! This is the consumer. It lives in the core rather than in the binary for two reasons and both
//! are load-bearing:
//!
//! - There are two composition roots — `runtime/tools/tenta` and [`crate::server::HttpServer`]'s
//!   caller — and a step-19 program in one of them is a program the other has to write again. Two
//!   copies of a sampling pipeline are two answers to the same request depending on which door it
//!   came through, which is the divergence `ADR-0004` gives the path one entry to prevent.
//! - `tenta-processors` cannot be a dependency of `runtime/tools/tenta`. `E139` refuses a direct
//!   edge from the entry binary to any crate the core reaches, so a program in the binary that
//!   wanted a real sampler would have to hand-write one. It is a normal dependency of *this*
//!   crate, which E139 says nothing about, and the binary reaches it through here.
//!
//! ## The two programs, and why the default one is greedy to the bit
//!
//! [`OrderedSampling::for_request`] reads the request's own `temperature` and `top_p` and installs
//! one of two programs:
//!
//! - **The greedy program**, at temperature zero or under a `top_k` of one, and nowhere else. No
//!   narrowing stage is installed, nothing is drawn, and the terminal selection is the largest logit
//!   of the untouched row with ties going to the lower token identifier. This is what `tenta run`
//!   asks for of a model whose file declares no sampling: it sends temperature zero. It is the
//!   program the three frozen answers of `ADR-0002` were taken through, so it is written as the same
//!   single in-place scan it has always been.
//! - **The sampled program**, for every other request. It is a real
//!   [`tenta_processors::SamplingPipeline`]: a temperature stage where the temperature is not one,
//!   a nucleus stage where the mass is not one, and a *seeded* selection that draws from the
//!   surviving distribution using the request's own seed. A request that asks for a temperature
//!   now gets one applied instead of a refusal.
//!
//! **Temperature one with nucleus one is a draw from the model's whole distribution**, as OpenAI and
//! vLLM read it. Until 2026-12-25 this build answered that pair greedily, so a request that asked for
//! `1.0` got the argmax and one that asked for `0.999` a draw. What a request gets that names no
//! temperature, of a model whose file declares none, is one value: [`UNNAMED_TEMPERATURE_MILLI`].
//!
//! ## Why the greedy program does not go through the pipeline
//!
//! It would be one definition instead of two, and it is refused on a measured cost.
//! [`tenta_processors::SamplingPipeline::sample`]'s selection stage builds the full ranked softmax
//! over every surviving candidate — an `exp` per token and then a sort — before it decides,
//! *including* for [`tenta_processors::SelectionMethod::Greedy`], which needs an argmax and no
//! ordering at all. Over `qwen38-27b-Q4_K_M`'s 248 320-token vocabulary a pipeline holding nothing
//! but a greedy selection costs **1.96 ms** on a row that arrives sorted, **6.07 ms** on a row
//! shaped like a model's and **18.0 ms** on one that arrives in no order at all, against the
//! **0.18 ms** the single scan below costs on all three. The 2026-08-26 cost round cut the sampled
//! program's price and left that ratio where it was: it is the ranking, not the arithmetic around
//! it, and the ranking is what greedy does not need. So the greedy program keeps the single scan,
//! and `the_two_greedy_programs_select_the_same_token` in this crate's tests pins the two together
//! on rows built to separate them: if either drifts, that test fails. The numbers are in
//! `evidence/TF-P02-034/step19-sampling-cost.md` rather than argued.
//!
//! ## Determinism
//!
//! The draw is anchored to the **position**, not to how many draws have happened:
//! [`tenta_processors::LogicalRng::seek`] moves the counter to `input.position()` before the
//! selection, so the value drawn at position `n` is a pure function of `(seed, n)`. Two
//! consequences follow, and both are properties this path did not have:
//!
//! - The same request with the same seed produces the same answer, whatever else the process did.
//! - A request **resumed** at position `n` draws what the crashed one would have drawn at `n`.
//!   Chapter 21's serializable consumption counter is what a resume would otherwise need to carry,
//!   and `runtime/crates/request-runtime/src/flow.rs` builds all five decode checkpoints as
//!   `hash(label, [state_id, version])` — placeholders that carry no generator state at all. A
//!   generator whose value does not depend on history does not need them.
//!
//! What that does **not** fix is named in `evidence/TF-P02-034/`: sampler-stage state, grammar
//! cursors and branch streams still have nowhere to live across a resume, and the five checkpoints
//! are still hashes of an identity rather than bodies.

use crate::error::{ServingRefusal, ServingResult};
use crate::execute::OutputTransformFactory;
use std::fmt;
use tenta_processors::rng::LogicalRng;
use tenta_processors::sampling::{
    SamplingContext, SamplingPipeline, SamplingPipelineBuilder, SamplingStage, SelectionMethod,
};
use tenta_processors::{Logits, ProcessorRefusal};
use tenta_request_runtime::TokenId;
use tenta_request_runtime::error::{StepCommitRefusal, StepCommitResult};
use tenta_request_runtime::intake::{GenerationParameters, GrammarDialect, ResponseFormat};
use tenta_request_runtime::sample::{
    DeviceDraw, OutputTransformStep, SampledRowPick, SelectionInput, StepLogits, TokenSelection,
};
use tenta_structured_output::{
    ConstraintSpec, GenerationState, GrammarLimits, RecognizerConstraint, TokenConstraint,
    TokenMask, TokenVocabulary, VocabularySize,
};

/// The temperature and the nucleus mass at which no stage is installed.
///
/// Compared in thousandths, the unit the configuration hierarchy carries, so a value that made the
/// round trip through `milli_to_unit` is compared against the number that was written rather than
/// against a float literal that a rounding difference could miss.
const IDENTITY_MILLI: i64 = 1_000;

/// **The temperature of a request that names no sampling at all, of a model whose file declares none**, in thousandths:
/// the one place this default is written. Zero, the greedy pick.
pub const UNNAMED_TEMPERATURE_MILLI: u64 = 0;

/// **The temperature where neither the request nor the model's file names one** ([`UNNAMED_TEMPERATURE_MILLI`]). A
/// nucleus or a bound that somebody named asks for a draw, so beside one the temperature is one: the draw is of the
/// model's own distribution, narrowed.
#[must_use]
pub const fn unnamed_temperature_milli(top_p_milli: u64, top_k: u64) -> u64 {
    if top_p_milli == IDENTITY_MILLI.unsigned_abs() && top_k == 0 {
        UNNAMED_TEMPERATURE_MILLI
    } else {
        IDENTITY_MILLI.unsigned_abs()
    }
}

/// What a request that names no sampling gets of a model whose file declares none, in the words of the start line.
#[must_use]
pub fn unnamed_sampling() -> String {
    if UNNAMED_TEMPERATURE_MILLI == 0 {
        "a request that names no temperature, top_p or top_k is answered greedily, as at temperature 0".to_owned()
    } else {
        format!(
            "a request that names no temperature is drawn at temperature {}",
            UNNAMED_TEMPERATURE_MILLI as f64 / 1000.0
        )
    }
}

/// The admitted model's vocabulary, shared rather than copied.
///
/// [`ConstraintSpec::compile`] takes an **owned** vocabulary, and the vocabulary of a frozen model
/// is thirty-two thousand pieces. Handing it one clone per constrained request would copy that table
/// per request, and rebuilding a diverged constraint would copy it again mid-run. So what is handed
/// over is this: a counted handle that delegates every question to the one table the composition
/// root already opened.
///
/// It exists in this crate rather than in `tenta-structured-output` because it is a *composition*
/// decision — who owns the vocabulary and for how long — and the constraint engine's contract is
/// deliberately just the three questions below.
#[derive(Clone)]
pub struct SharedVocabulary {
    tokens: std::sync::Arc<dyn TokenVocabulary + Send + Sync>,
    /// The admitted model's own tokenizer, which alone knows what kind a token is; none over any other vocabulary.
    model: Option<std::sync::Arc<tenta_tokenizer::Tokenizer>>,
}

impl SharedVocabulary {
    /// Wraps any vocabulary a composition root already owns.
    ///
    /// Behind a trait object rather than over `tenta_tokenizer::Tokenizer` concretely, because the
    /// constraint engine's contract is the three questions of [`TokenVocabulary`] and a type that
    /// insisted on the production tokenizer would make "can this build constrain?" a question only
    /// a run with a model file could answer.
    #[must_use]
    pub fn over(vocabulary: std::sync::Arc<dyn TokenVocabulary + Send + Sync>) -> Self {
        Self {
            tokens: vocabulary,
            model: None,
        }
    }

    /// The vocabulary of an admitted model.
    ///
    /// The door a composition root uses, so a binary that holds an [`crate::model::AdmittedModel`]
    /// never has to name `tenta-tokenizer` to constrain against it. The clone is paid once, here,
    /// at composition time; every request after it shares this one table.
    pub fn of_model(model: &crate::model::AdmittedModel) -> crate::ServingResult<Self> {
        let model = std::sync::Arc::new(model.tokenizer()?.clone());
        Ok(Self {
            tokens: std::sync::Arc::clone(&model) as _,
            model: Some(model),
        })
    }

    /// Whether the model holds `marker` as one token that spells no text (`tenta_tokenizer::Vocabulary::holds_marker`).
    #[must_use]
    pub fn holds_marker(&self, marker: &str) -> bool {
        self.model
            .as_ref()
            .is_some_and(|model| model.vocabulary().holds_marker(marker))
    }
}

impl TokenVocabulary for SharedVocabulary {
    fn size(
        &self,
        limits: &GrammarLimits,
    ) -> tenta_structured_output::ConstraintResult<VocabularySize> {
        self.tokens.size(limits)
    }

    fn token_bytes(&self, token: TokenId) -> tenta_structured_output::ConstraintResult<Vec<u8>> {
        TokenVocabulary::token_bytes(&*self.tokens, token)
    }

    fn end_of_sequence(&self) -> TokenId {
        TokenVocabulary::end_of_sequence(&*self.tokens)
    }
}

/// One request's running constraint, and what it has already been advanced by.
///
/// **The advance is recorded rather than assumed.** `RecognizerConstraint` is a cursor: it must be
/// fed every committed token, in order, exactly once. Step 19 is called once per position and is
/// handed the whole committed prefix, so this compares that prefix against what the cursor has
/// already eaten and feeds it the tail. When the prefix does *not* extend what the cursor has eaten
/// — which is what a rejected speculative proposal leaves behind — the constraint is recompiled and
/// replayed rather than being fed a token that does not follow the one before it. Speculation is
/// inert on this path today; the branch is a safeguard and not a hot path, and it is here because
/// the alternative is a cursor that silently means something else the day speculation is wired.
struct Constrained {
    /// The form the client declared, kept so a diverged cursor can be rebuilt from it.
    spec: ConstraintSpec,
    vocabulary: SharedVocabulary,
    constraint: RecognizerConstraint,
    /// The committed tokens this cursor has been advanced by, in order.
    advanced: Vec<u32>,
}

impl Constrained {
    /// Compiles the declared form against the model's own vocabulary.
    fn compile(
        spec: ConstraintSpec,
        vocabulary: SharedVocabulary,
        limits: &GrammarLimits,
    ) -> ServingResult<Self> {
        let constraint = spec
            .compile(Box::new(vocabulary.clone()), *limits)
            .map_err(constraint_refusal)?;
        Ok(Self {
            spec,
            vocabulary,
            constraint,
            advanced: Vec::new(),
        })
    }

    /// Brings the cursor level with `prefix`, rebuilding it when `prefix` is not an extension.
    fn advance_to(&mut self, prefix: &[u32], limits: &GrammarLimits) -> StepCommitResult<()> {
        if !prefix.starts_with(&self.advanced) {
            let rebuilt = self
                .spec
                .compile(Box::new(self.vocabulary.clone()), *limits)
                .map_err(|refusal| transform_refusal(constraint_refusal(refusal)))?;
            self.constraint = rebuilt;
            self.advanced.clear();
        }
        for token in prefix.iter().skip(self.advanced.len()).copied() {
            self.constraint
                .update(TokenId::new(token))
                .map_err(|refusal| transform_refusal(constraint_refusal(refusal)))?;
            self.advanced.push(token);
        }
        Ok(())
    }

    /// The mask for this position, over the state the flow has reached.
    fn mask(&mut self, state: &GenerationState) -> StepCommitResult<TokenMask> {
        self.constraint
            .allowed_tokens(state)
            .map_err(|refusal| transform_refusal(constraint_refusal(refusal)))
    }
}

/// Which chapter 21 program one request is answered under.
enum Program {
    /// No narrowing stage, no draw: the largest logit of the row, ties to the lower token.
    Greedy,
    /// The ordered pipeline of `tenta-processors`, with the request's own generator.
    Sampled {
        pipeline: SamplingPipeline,
        rng: LogicalRng,
    },
    /// **The device draw** (ABI 45 group 42, `--sampler device`): the token
    /// `SampledPickRepr::of_row` draws from the row under the request's temperature, nucleus mass
    /// and seed at the generation position, answered by the device's sampled pick where the row
    /// stayed on the card and by the same definition on the host where the row crossed.
    Device { draw: DeviceDraw },
}

impl Program {
    const fn name(&self) -> &'static str {
        match self {
            Self::Greedy => "greedy",
            Self::Sampled { .. } => "sampled",
            Self::Device { .. } => "device-sampled",
        }
    }
}

/// **Whether sampled requests draw by the device definition** (`tenta serve --sampler`, ABI 45
/// group 42): set once at start, before any request is served. **On by default** (owner decision of
/// 2026-11-10): `SampledPickRepr::of_row` is the sampler; `--sampler host` keeps the pipeline of
/// `tenta-processors`, which draws other tokens for the same seed.
static DRAW_ON_DEVICE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// **Makes every unconstrained sampled request draw by the device definition** (`--sampler
/// device`); called once, before any request is served.
pub fn draw_on_device(on: bool) {
    DRAW_ON_DEVICE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// **Whether sampled requests draw by the device definition** (`--sampler`), as set at start.
#[must_use]
pub fn draws_on_device() -> bool {
    DRAW_ON_DEVICE.load(std::sync::atomic::Ordering::Relaxed)
}

/// **The sampled pick of `row`** for `draw` at generator counter `position`: the one definition
/// (`SampledPickRepr::of_row`), as the host computes it for a row that crossed.
#[must_use]
pub fn device_definition_pick(row: &[f32], draw: DeviceDraw, position: u64) -> SampledRowPick {
    let pick = tenta_device::plugin::repr::SampledPickRepr::of_row(
        row,
        &device_draw_params(draw, position),
    );
    SampledRowPick {
        token: pick.token,
        candidates: pick.candidates,
        draws: pick.draws,
        counter: position,
    }
}

/// **The parameter record of a draw at generator counter `position`** (ABI 45 group 42).
#[must_use]
pub fn device_draw_params(
    draw: DeviceDraw,
    position: u64,
) -> tenta_device::plugin::repr::SamplingParamsRepr {
    tenta_device::plugin::repr::SamplingParamsRepr {
        temperature: draw.temperature,
        top_p: draw.top_p,
        top_k: draw.top_k,
        soft_cap: draw.soft_cap,
        seed: draw.seed,
        position,
    }
}

/// Chapter 21's ordered output transforms, as the serving core installs them for one request.
///
/// One value per request rather than one shared between requests: the generator, and any stage that
/// later carries a penalty window or a grammar cursor, are one request's state and carrying one
/// request's history into another's is how a sampler leaks an answer across a tenant boundary.
pub struct OrderedSampling {
    program: Program,
    limits: GrammarLimits,
    /// The shape this request requires of its answer, running, or nothing for an unconstrained one.
    ///
    /// It is beside the program rather than inside it because **both** programs are constrained by
    /// it. A greedy request that asked for JSON takes the largest logit *of the allowed tokens*,
    /// which is a different token from the largest logit of the row, and a request that got the
    /// unconstrained answer because it happened not to be sampled would be a constraint that meant
    /// nothing half the time.
    constrained: Option<Constrained>,
    /// **The model's final logit soft-cap** (ABI 71, ADR-0016 amendment of 2026-12-02, decision 8), zero for none: the
    /// first stage of the sampled pipeline and a field of the device draw, so every road draws from the capped row. The
    /// greedy program takes the row's own largest logit: the cap is monotone, so it moves no argmax but where it rounds
    /// two of the largest logits to one value.
    soft_cap: f32,
}

impl fmt::Debug for OrderedSampling {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut view = formatter.debug_struct("OrderedSampling");
        view.field("program", &self.program.name());
        if let Program::Sampled { pipeline, rng } = &self.program {
            view.field("stages", &pipeline.stages().len());
            view.field("seed", &rng.seed());
        }
        view.finish()
    }
}

impl OrderedSampling {
    /// The program for one request, built from that request's own parameters.
    ///
    /// Every refusal comes from `tenta-processors`' own stage constructors and is carried through
    /// rather than restated: a temperature that is not a finite non-negative number and a nucleus
    /// mass outside `(0, 1]` are refused there, and this function has no clamp and no fallback. An
    /// unknown configuration is an error and never a quiet descent to greedy — the greedy program
    /// is reached by asking for it, with a temperature of zero or a bound of one.
    pub fn for_request(
        parameters: &GenerationParameters,
        vocabulary: Option<&SharedVocabulary>,
        soft_cap: f32,
    ) -> ServingResult<Self> {
        Self::for_request_drawing(
            parameters,
            vocabulary,
            DRAW_ON_DEVICE.load(std::sync::atomic::Ordering::Relaxed),
            soft_cap,
        )
    }

    /// **[`Self::for_request`] with the sampler named** rather than read from the process's
    /// `--sampler` choice: `device` installs the device draw for an unconstrained sampled request.
    /// `soft_cap` is the model's final logit soft-cap (zero for none), read by every sampled road.
    pub fn for_request_drawing(
        parameters: &GenerationParameters,
        vocabulary: Option<&SharedVocabulary>,
        device: bool,
        soft_cap: f32,
    ) -> ServingResult<Self> {
        let limits = GrammarLimits::strict();
        let constrained = constrained_for(parameters, vocabulary, &limits)?;
        let temperature_milli = to_milli(parameters.temperature);
        let top_p_milli = to_milli(parameters.top_p);
        if Self::is_greedy(parameters) {
            return Ok(Self {
                program: Program::Greedy,
                limits,
                constrained,
                soft_cap,
            });
        }
        // **The one place a request's draws are rooted**, the host pipeline's, the device's and a verify's alike: a seed of
        // zero drew zero for the first token of every answer
        let seed = tenta_rng::nonzero_seed(parameters.seed);
        // The order the stages are appended in is chapter 21's order, and it is checked a second
        // time by `finish`: a temperature written after a nucleus stage is refused by the builder
        // rather than sorted into shape. `sampling_stages_are_installed_in_chapter_21_order` is the
        // test that fails when these two lines are swapped.
        let mut builder = SamplingPipelineBuilder::current().map_err(program_refusal)?;
        // **The model's soft-cap is the first stage** (ABI 71): the row the model answers is the capped row, so it is
        // capped before any request's stage reads it, as the device draw's definition reads it.
        if soft_cap.to_bits() != 0 {
            builder = builder.then(SamplingStage::soft_cap(soft_cap).map_err(program_refusal)?);
        }
        // **The constraint stage comes first, and it is not optional when a constraint exists.**
        // Chapter 21's order is `logit bias -> penalties -> constraints -> temperature`, and
        // `SamplingPipeline::sample` refuses both halves of the mismatch: a pipeline carrying a
        // constraint with no constraint stage, and a constraint stage with no constraint. So the
        // stage is installed exactly when the request declared a shape.
        if constrained.is_some() {
            builder = builder.then(SamplingStage::Constraint);
        }
        if temperature_milli != IDENTITY_MILLI {
            builder = builder
                .then(SamplingStage::temperature(parameters.temperature).map_err(program_refusal)?);
        }
        if parameters.top_k != 0 {
            builder =
                builder.then(SamplingStage::top_k(parameters.top_k).map_err(program_refusal)?);
        }
        if top_p_milli != IDENTITY_MILLI {
            builder =
                builder.then(SamplingStage::top_p(parameters.top_p).map_err(program_refusal)?);
        }
        // **The device draw** (`--sampler device`), for a request that declared no answer shape:
        // its parameters are admitted here as the device admits them, so a request the device
        // would refuse is refused before it opens.
        if constrained.is_none() && device {
            let draw = DeviceDraw {
                temperature: parameters.temperature,
                top_p: parameters.top_p,
                top_k: parameters.top_k,
                soft_cap,
                seed,
            };
            device_draw_params(draw, 0)
                .admit(u32::MAX)
                .map_err(|defect| ServingRefusal::ExecutorRefused {
                    subject: "a sampled request",
                    reason: format!("its parameters are not a device draw's: {defect:?}"),
                })?;
            return Ok(Self {
                program: Program::Device { draw },
                limits,
                constrained,
                soft_cap,
            });
        }
        let pipeline = builder
            .then(SamplingStage::selection(SelectionMethod::Seeded).map_err(program_refusal)?)
            .finish()
            .map_err(program_refusal)?;
        Ok(Self {
            program: Program::Sampled {
                pipeline,
                rng: LogicalRng::root(seed),
            },
            limits,
            constrained,
            soft_cap,
        })
    }

    /// **Whether these parameters install the greedy program**: temperature zero or a top-k bound of one, nothing else
    /// (temperature one with nucleus one draws), the rule [`Self::for_request`] decides by. Read by speculation (TF-P02-021), which drafts only where
    /// the committed token is the row's own argmax, so it cannot disagree with the program choice.
    #[must_use]
    pub fn is_greedy(parameters: &GenerationParameters) -> bool {
        // **A temperature of zero is the argmax** whatever the nucleus says: the temperature
        // stage answers `argmax_in` at exactly zero, so the sampled program and the greedy one
        // select the same token, and only the greedy one lets speculation draft (a request that
        // asked for `temperature: 0` answered at plain-decode speed until this arm).
        // **A top-k bound of one is the argmax too**: the one token it keeps is the row's largest,
        // the lower index among equals, under every program.
        to_milli(parameters.temperature) == 0 || parameters.top_k == 1
    }

    /// **The token step 19 will select from `logits` at generation position `position`**, asked
    /// ahead of the flow so speculation can verify a draft against the *sampled* answer.
    ///
    /// A sampled draw is `rng.seek(position)` and the row, nothing before it (see `apply`), so a
    /// second program built from the same parameters answers what the request's own program will
    /// answer at that position, without advancing it. That is what makes a draft token confirmed
    /// here the token the flow then selects, and a rejected one the correction the flow selects:
    /// the committed sequence is the one speculation-off commits, for the same seed. Valid for a
    /// request with no declared answer shape (no constraint reads the history) and for stages that
    /// read none; the caller does not use it otherwise.
    pub fn select_at(
        &mut self,
        request: tenta_core_types::RequestId,
        position: u64,
        prompt: &[u32],
        logits: &mut StepLogits,
    ) -> StepCommitResult<u32> {
        let input = SelectionInput::new(request, position, prompt, &[], &[]);
        Ok(self.apply(input, logits)?.token())
    }

    /// The factory a composition root installs on [`crate::ExecutorFlowRuntime`].
    ///
    /// A function rather than a value, because the runtime needs a fresh program per request and a
    /// shared one would carry a generator across a tenant boundary.
    pub fn factory(soft_cap: f32) -> OutputTransformFactory {
        Box::new(move |parameters| {
            Ok(Box::new(Self::for_request(parameters, None, soft_cap)?)
                as Box<dyn OutputTransformStep>)
        })
    }

    /// The same factory, over a vocabulary, so a request may declare the shape of its answer.
    ///
    /// **A second constructor rather than a parameter with a default**, because the difference is
    /// what a deployment *can* do and not how it is configured: a composition with no vocabulary
    /// installed cannot compile a constraint at all, and a request that asked for one is refused
    /// with that sentence rather than being answered without the shape it asked for.
    /// [`Self::factory`] is what a stack with no admitted tokenizer installs — the fixture runtimes
    /// of this crate's tests, and nothing that ships.
    pub fn factory_over(vocabulary: SharedVocabulary, soft_cap: f32) -> OutputTransformFactory {
        Box::new(move |parameters| {
            Ok(
                Box::new(Self::for_request(parameters, Some(&vocabulary), soft_cap)?)
                    as Box<dyn OutputTransformStep>,
            )
        })
    }

    /// Which shape this request's answer is constrained to, as the client named it.
    #[must_use]
    pub fn response_format(&self) -> &'static str {
        self.constrained
            .as_ref()
            .map_or("text", |constrained| match constrained.spec {
                ConstraintSpec::JsonSchema { .. } => "json-schema",
                ConstraintSpec::JsonMode => "json-object",
                ConstraintSpec::Regex { .. } => "regex",
                ConstraintSpec::ContextFreeGrammar { .. } => "grammar-bnf",
                ConstraintSpec::Ebnf { .. } => "grammar-ebnf",
                ConstraintSpec::ToolSchema { .. } => "tool-schema",
                // `ConstraintSpec` is `#[non_exhaustive]`, so this arm is the compiler's, not a
                // default: a seventh form added upstream reports itself as unnamed here rather than
                // as one of the six.
                _ => "a form this build has no name for",
            })
    }

    /// Which of the two programs this request is answered under: `greedy` or `sampled`.
    ///
    /// Reported so a run's raw output carries what actually ran rather than what was configured.
    #[must_use]
    pub const fn program_name(&self) -> &'static str {
        self.program.name()
    }

    /// **Step 19 over a row whose peak the caller has already scanned** (TF-P02-116): `peak` must
    /// be [`scan_row`] of `logits` as they stand. The unconstrained greedy program selects exactly
    /// that peak — its own selection is the same scan of the same row — so it answers from `peak`
    /// without a second pass over the vocabulary; every other program runs [`Self::apply`]
    /// unchanged. A composition root that scans the row for its own report (`tenta`'s row peak)
    /// pays for one scan a token instead of two: 21 µs of host time a seat on a 248,320-logit row.
    pub fn apply_scanned(
        &mut self,
        input: SelectionInput<'_>,
        logits: &mut StepLogits,
        peak: RowPeak,
    ) -> StepCommitResult<TokenSelection> {
        debug_assert_eq!(
            scan_row(logits.values()),
            Some(peak),
            "apply_scanned was handed a peak that is not the row's own scan"
        );
        if matches!(self.program, Program::Greedy) && self.constrained.is_none() {
            return TokenSelection::of(peak.token, peak.candidates);
        }
        self.apply(input, logits)
    }

    /// Whether this program draws from the request's generator.
    ///
    /// The honest form of "is this request sampled": a greedy program consumes no randomness, so a
    /// caller cannot report a seeded answer for a request that took an argmax.
    #[must_use]
    pub const fn draws(&self) -> bool {
        matches!(
            self.program,
            Program::Sampled { .. } | Program::Device { .. }
        )
    }

    /// The stages this request's pipeline runs, in order, or nothing for the greedy program.
    #[must_use]
    pub fn stages(&self) -> &[SamplingStage] {
        match &self.program {
            Program::Greedy | Program::Device { .. } => &[],
            Program::Sampled { pipeline, .. } => pipeline.stages(),
        }
    }
}

impl OutputTransformStep for OrderedSampling {
    fn selects_row_argmax(&self) -> bool {
        matches!(self.program, Program::Greedy) && self.constrained.is_none()
    }

    fn device_draw(&self) -> Option<DeviceDraw> {
        match self.program {
            Program::Device { draw } => Some(draw),
            _ => None,
        }
    }

    fn soft_cap(&self) -> f32 {
        self.soft_cap
    }

    fn apply(
        &mut self,
        input: SelectionInput<'_>,
        logits: &mut StepLogits,
    ) -> StepCommitResult<TokenSelection> {
        // A step answered with the device's pick holds no values: only the greedy program with no
        // constraint selects from the peak alone, and any other program fails closed.
        if logits.pick().is_some() && !self.selects_row_argmax() {
            return Err(StepCommitRefusal::OutputTransformAnswerRefused {
                reason: "was handed a device pick but reads the row",
            });
        }
        // **The device draw** (ABI 45 group 42): the device's sampled pick where the row stayed on
        // the card, held to this position's counter, and the same definition over the row where it
        // crossed. Every other program fails closed on a sampled pick.
        if let Program::Device { draw } = self.program {
            let pick = match logits.sampled() {
                Some(pick) if pick.counter == input.position() => pick,
                Some(_) => {
                    return Err(StepCommitRefusal::OutputTransformAnswerRefused {
                        reason: "was handed a sampled pick drawn at another position",
                    });
                }
                None if logits.pick().is_some() => {
                    return Err(StepCommitRefusal::OutputTransformAnswerRefused {
                        reason: "was handed a greedy pick but draws",
                    });
                }
                None => device_definition_pick(logits.values(), draw, input.position()),
            };
            if pick.token == SampledRowPick::NONE_TOKEN {
                return Err(StepCommitRefusal::OutputTransformAnswerRefused {
                    reason: "was handed a row holding a NaN, positive infinity or no number",
                });
            }
            return TokenSelection::of(pick.token, pick.candidates);
        }
        if logits.sampled().is_some() {
            return Err(StepCommitRefusal::OutputTransformAnswerRefused {
                reason: "was handed a sampled pick but does not draw on the device",
            });
        }
        // Destructured so the constraint and the program are two disjoint borrows: both are `&mut`
        // for the whole of this call and neither is reachable through the other.
        let Self {
            program,
            limits,
            constrained,
            soft_cap: _,
        } = self;
        // **The constraint is advanced before anything reads it.** The prefix a cursor has to have
        // eaten is everything committed plus everything this step already selected ahead of this
        // position — the same prefix `GenerationState` is rebuilt from, so the two cannot come to
        // mean different histories.
        if let Some(constrained) = constrained.as_mut() {
            let prefix: Vec<u32> = input
                .generated()
                .iter()
                .chain(input.pending())
                .copied()
                .collect();
            constrained.advance_to(&prefix, limits)?;
        }
        match program {
            // answered above, before the constraint is touched
            Program::Device { .. } => Err(StepCommitRefusal::OutputTransformAnswerRefused {
                reason: "reached the device draw twice",
            }),
            Program::Greedy => match constrained.as_mut() {
                None => select_largest(logits),
                // **A constrained greedy request is the largest logit of the *allowed* tokens.**
                // Not of the row: those are different tokens, and answering the second would be a
                // declared shape that held for sampled requests and not for greedy ones.
                Some(constrained) => {
                    let vocabulary = VocabularySize::new(logits.vocabulary(), limits)
                        .map_err(transform_refusal)?;
                    let mut state = GenerationState::start(vocabulary);
                    for token in input.generated().iter().chain(input.pending()) {
                        state
                            .commit(TokenId::new(*token), limits)
                            .map_err(transform_refusal)?;
                    }
                    let mask = constrained.mask(&state)?;
                    select_largest_allowed(logits, &mask)
                }
            },
            Program::Sampled { pipeline, rng } => {
                let vocabulary =
                    VocabularySize::new(logits.vocabulary(), limits).map_err(transform_refusal)?;
                // The continuation this position follows, as the penalty stages of chapter 21 read
                // it. No penalty stage is installed today, so nothing reads it; it is built
                // correctly anyway, because the alternative is a stage arriving later and silently
                // being handed an empty history.
                let history: Vec<TokenId> = input
                    .prompt()
                    .iter()
                    .chain(input.generated())
                    .chain(input.pending())
                    .map(|token| TokenId::new(*token))
                    .collect();
                let mut state = GenerationState::start(vocabulary);
                for token in input.generated().iter().chain(input.pending()) {
                    state
                        .commit(TokenId::new(*token), limits)
                        .map_err(transform_refusal)?;
                }
                // The row **moves** into the transform layer and the transformed row moves back.
                // The flow reads the numbers after `apply` returns — a token every stage
                // suppressed is a refusal there — so what goes back is the transformed row and not
                // the original one, which is the whole of what the two `to_vec` calls that stood
                // here defended. Nothing else read this step's own row in between, and copying it
                // twice cost a vocabulary-sized allocation and a megabyte of `memcpy` each, per
                // decoded token; `evidence/TF-P02-034/the-row-was-copied-three-times.md` has the
                // numbers.
                logits.transform(|row| {
                    let mut values = Logits::new(vocabulary, row).map_err(transform_refusal)?;
                    // The whole of this build's determinism claim, in one line. See the module
                    // note: the counter is the position, so the draw is a function of the seed and
                    // the position and of nothing that happened before it.
                    rng.seek(input.position());
                    let draw = {
                        // The constraint stage of the pipeline builds the mask itself and hashes it
                        // into the draw, which is what makes `SamplingDraw::mask` the proof the
                        // constraint was in force at the draw rather than a claim beside it.
                        let held: Option<&mut dyn TokenConstraint> =
                            constrained.as_mut().map(|constrained| {
                                &mut constrained.constraint as &mut dyn TokenConstraint
                            });
                        let mut context = SamplingContext::new(&history, rng, held, &state);
                        pipeline.sample(&mut values, &mut context)
                    }
                    .map_err(transform_refusal)?;
                    let selection = TokenSelection::of(draw.token().get(), draw.candidate_count())?;
                    Ok((values.into_values(), selection))
                })
            }
        }
    }
}

/// The declared shape of one request's answer, compiled, or nothing when it declared none.
///
/// Two refusals rather than one silent answer. A request that names a shape on a composition with
/// no vocabulary installed is refused with that sentence — answering it without the shape would be
/// answering a request nobody made. And a schema, pattern or grammar that nothing satisfies is
/// refused here, while compiling, before a single token exists.
fn constrained_for(
    parameters: &GenerationParameters,
    vocabulary: Option<&SharedVocabulary>,
    limits: &GrammarLimits,
) -> ServingResult<Option<Constrained>> {
    let spec = match &parameters.response_format {
        ResponseFormat::Text => return Ok(None),
        ResponseFormat::JsonObject => ConstraintSpec::JsonMode,
        ResponseFormat::JsonSchema { document } => ConstraintSpec::JsonSchema {
            document: document.clone(),
        },
        ResponseFormat::Regex { pattern } => ConstraintSpec::Regex {
            pattern: pattern.clone(),
        },
        ResponseFormat::Grammar { source, syntax } => match syntax {
            GrammarDialect::Bnf => ConstraintSpec::ContextFreeGrammar {
                source: source.clone(),
            },
            GrammarDialect::Ebnf => ConstraintSpec::Ebnf {
                source: source.clone(),
            },
        },
    };
    let Some(vocabulary) = vocabulary else {
        return Err(ServingRefusal::PortNotInstalled {
            port: "a vocabulary to compile this request's response format against",
        });
    };
    Constrained::compile(spec, vocabulary.clone(), limits).map(Some)
}

/// One constraint refusal, in this crate's vocabulary.
///
/// Carried across with the engine's own message rather than flattened into a class: what was wrong
/// with a schema is the one thing the client can act on, and the engine already wrote that sentence.
fn constraint_refusal(refusal: tenta_structured_output::ConstraintRefusal) -> ServingRefusal {
    ServingRefusal::ResponseFormatRefused {
        reason: refusal.to_string(),
    }
}

/// The terminal selection of a constrained greedy program: the largest logit the mask allows.
///
/// The same rule as [`select_largest`] — ties to the lower token identifier — over a smaller set.
/// An empty mask is not a token: it is the constraint engine's
/// `NoTokenSatisfiesConstraint` reaching the one place it can be observed, and it ends the request
/// rather than widening anything. There is no arm here that falls back to the unconstrained row.
fn select_largest_allowed(
    logits: &StepLogits,
    mask: &TokenMask,
) -> StepCommitResult<TokenSelection> {
    let mut best: Option<(u32, f32)> = None;
    let mut allowed = 0u32;
    for (index, value) in logits.values().iter().enumerate() {
        let token = u32::try_from(index).unwrap_or(u32::MAX);
        let permitted = mask
            .is_allowed(TokenId::new(token))
            .map_err(|refusal| transform_refusal(constraint_refusal(refusal)))?;
        if !permitted {
            continue;
        }
        allowed = allowed.saturating_add(1);
        let better = match best {
            None => true,
            Some((_, held)) => *value > held,
        };
        if better {
            best = Some((token, *value));
        }
    }
    let Some((token, _)) = best else {
        return Err(StepCommitRefusal::OutputTransformRefused {
            refusal: "no token satisfies this request's response format at this position"
                .to_owned(),
        });
    };
    TokenSelection::of(token, allowed)
}

/// The terminal selection of the greedy program: the largest logit of the row.
///
/// Ties go to the lower token identifier, which is the rule
/// [`tenta_processors::Logits::argmax_in`] states and the rule `evidence/TF-P02-029/` compared a
/// device's own scan against. One pass of [`scan_row`] for the token and the candidate count
/// together, and no allocation: this runs once per generated token on the measured path.
fn select_largest(logits: &StepLogits) -> StepCommitResult<TokenSelection> {
    if let Some(pick) = logits.pick() {
        if pick.token == tenta_request_runtime::RowPick::NONE_TOKEN {
            return Err(StepCommitRefusal::OutputTransformAnswerRefused {
                reason: "was handed a row with no number in it",
            });
        }
        return TokenSelection::of(pick.token, pick.candidates);
    }
    let peak =
        scan_row(logits.values()).ok_or(StepCommitRefusal::OutputTransformAnswerRefused {
            reason: "was handed a row with no number in it",
        })?;
    TokenSelection::of(peak.token, peak.candidates)
}

/// How many logits one lane of [`scan_row`] holds between reductions.
///
/// Sixteen `f32` are two vector registers of the widest kind this crate is built for without a
/// target feature, and the compiler keeps the sixteen running maxima and the sixteen counters in
/// registers across the whole row. Eight and thirty-two measured within a microsecond of it.
const SCAN_LANES: usize = 16;

/// What one pass over a row knows: its largest value, the lowest token that carries it, and how
/// many tokens are still candidates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowPeak {
    /// The lowest token identifier whose logit is the row's largest.
    pub token: u32,
    /// That logit.
    pub value: f32,
    /// How many tokens are not suppressed — every logit above negative infinity.
    pub candidates: u32,
}

/// The largest logit of a row, the lowest token that carries it, and how many tokens are still
/// candidates, in one pass.
///
/// **This is the scan the served step pays for, and it was paying three times.** Before
/// `TF-P02-064` the peak was found once for the report ahead of the stages, once more for the
/// selection, and the candidates were counted in a third pass — each a scalar loop carrying its
/// running best through a branch, `321 µs` together over `qwen38-27b-Q4_K_M`'s `248 320` logits,
/// on a path whose device is idle while the host chooses. The rules are the ones the loops had and
/// [`tenta_processors::Logits::argmax_in`] states — the largest value wins, ties go to the lower
/// token, a `NaN` never wins because nothing compares above it — written so the compiler sees
/// them as lanes: [`SCAN_LANES`] running maxima and counters, folded once at the end, then one
/// short pass for the first position that holds the maximum. `21 µs` for the same row.
///
/// `None` for an empty row and for a row with no number in it: a row of nothing but `NaN` has no
/// largest value, and a token chosen from it would be a default where a refusal is required.
#[must_use]
pub fn scan_row(values: &[f32]) -> Option<RowPeak> {
    let mut best = [f32::NEG_INFINITY; SCAN_LANES];
    let mut counts = [0u32; SCAN_LANES];
    let (chunks, remainder) = values.as_chunks::<SCAN_LANES>();
    for chunk in chunks {
        for ((held, count), value) in best.iter_mut().zip(counts.iter_mut()).zip(chunk) {
            *held = if *value > *held { *value } else { *held };
            *count += u32::from(*value > f32::NEG_INFINITY);
        }
    }
    let mut largest = f32::NEG_INFINITY;
    let mut candidates: u32 = counts.iter().sum();
    for value in best.iter().chain(remainder) {
        largest = if *value > largest { *value } else { largest };
    }
    for value in remainder {
        candidates += u32::from(*value > f32::NEG_INFINITY);
    }
    // The first lane-wide chunk that holds the maximum, then the first position inside it. A row
    // of nothing but negative infinity holds its maximum at token zero and has no candidates,
    // which is the refusal `TokenSelection::of` makes.
    let mut base = 0usize;
    for chunk in values.as_chunks::<SCAN_LANES>().0 {
        if chunk
            .iter()
            .fold(false, |held, value| held | (*value == largest))
        {
            break;
        }
        base += SCAN_LANES;
    }
    let offset = values
        .get(base..)?
        .iter()
        .position(|value| *value == largest)?;
    Some(RowPeak {
        token: u32::try_from(base + offset).ok()?,
        value: largest,
        candidates,
    })
}

/// A unit-interval parameter back in the thousandths the configuration hierarchy carries.
///
/// `round` rather than a truncation, so `0.9990000128746033` — which is what `999` becomes after
/// `milli_to_unit` and back through `f32` — is `999` and not `998`. A value outside the range an
/// `i64` can name is impossible here: both keys are bounded by `HardSecurityLimits`, and a value
/// that escaped that bound saturates to something that is not the identity, which installs a stage
/// and lets the stage constructor refuse it.
fn to_milli(value: f32) -> i64 {
    let scaled = (f64::from(value) * 1000.0).round();
    if scaled >= i64::MAX as f64 {
        return i64::MAX;
    }
    if scaled <= i64::MIN as f64 {
        return i64::MIN;
    }
    scaled as i64
}

/// A pipeline that could not be built, as the entry refuses it.
fn program_refusal(refusal: ProcessorRefusal) -> ServingRefusal {
    ServingRefusal::SamplingProgramRefused {
        reason: refusal.to_string(),
    }
}

/// A refusal raised inside step 19, as the flow refuses it.
fn transform_refusal<E: fmt::Display>(refusal: E) -> StepCommitRefusal {
    StepCommitRefusal::OutputTransformRefused {
        refusal: refusal.to_string(),
    }
}
