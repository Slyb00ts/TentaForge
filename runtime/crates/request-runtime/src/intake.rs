// =============================================================================
// File: intake.rs
// Description: Steps 1 to 7: who is asking, whether they may, what they asked, and whether any of
//              it has been seen before.
// Example: let admitted = Intake::accept(context, request, parameters)?.pin(versions)?;
// =============================================================================

//! The first seven steps of chapter 38.1 are one movement: a request arrives, is checked, has its
//! versions pinned, is turned into tokens, is fingerprinted, and the fingerprint is looked up.
//!
//! Two of them carry rules that are easy to state and easy to lose.
//!
//! **Pinning is not remembering.** Step 3 pins the model, processor and configuration versions so
//! that later steps cannot change them. [`PinnedVersions`] is sealed at that step and
//! [`PinnedVersions::still_current`] is how a later step asks whether the world moved — it refuses
//! rather than re-reads, because a request that silently continues against a new model version is a
//! request whose answer belongs to neither version.
//!
//! **The context-window policy is part of the fingerprint.** A prompt truncated on the left and the
//! same prompt whole are different inputs, so they are different prefixes and must not share a
//! cache entry. [`SemanticFingerprint::of`] takes the policy, and
//! `prefix_fingerprint_includes_window_policy` is the test that a truncated prefix does not hit a
//! full one's entry.

use crate::canonical::{CanonicalWriter, schema};
use crate::error::{StepCommitRefusal, StepCommitResult};
use std::collections::BTreeMap;
use std::fmt;
use tenta_core_types::{ContentHash, RequestId, TenantId};
use tenta_security::{AuthorizedOperationKind, SecurityContext};

/// What the caller asked the model to do.
#[derive(Clone, Debug, PartialEq)]
pub struct GenerationParameters {
    /// The most tokens to generate. Zero is refused: a request that asks for nothing is a request
    /// whose result is not a result.
    pub max_tokens: u32,
    /// Sampling temperature. Negative is refused; zero is greedy and legal.
    pub temperature: f32,
    /// Nucleus mass, in `(0, 1]`.
    pub top_p: f32,
    /// **The top-k bound**: at most this many of the largest logits stay candidates; zero is no
    /// bound. A bound past the vocabulary keeps every token.
    pub top_k: u32,
    /// The strings that end the stream.
    pub stop: Vec<String>,
    /// The tokens that end the stream, besides the model's own end-of-sequence token.
    ///
    /// Chapter 21.1 names stop tokens next to stop strings. They are separate from `stop` because
    /// they are resolved before detokenization: a stop token ends the stream whatever text it would
    /// have spelled, and a stop string ends it on the text.
    pub stop_tokens: Vec<u32>,
    /// The wall-clock budget in seconds, or none.
    ///
    /// Chapter 21.1's `max time`. Seconds because `tenta_core_types::SecureClock` answers in
    /// seconds and it is the only clock this runtime decides against.
    pub max_time_seconds: Option<u64>,
    /// The seed the sampler starts from, so a repeat of the request is a repeat of the answer.
    pub seed: u64,
    /// The shape the answer is required to take, or [`ResponseFormat::Text`] for no requirement.
    ///
    /// Chapter 20's constrained forms, **declared** here and **compiled** where a vocabulary is:
    /// this crate holds the shape of the request and cannot depend on `tenta-structured-output`,
    /// which depends on it. So what travels is the untrusted text a client sent and which form it
    /// said it was; turning that into a running constraint is `tenta-serving`'s step, under the
    /// grammar limits, against the admitted model's own vocabulary.
    pub response_format: ResponseFormat,
}

/// What shape a client asked its answer to take.
///
/// One variant per constrained form `tenta-structured-output` compiles, plus the default. It is a
/// *declaration* and carries only untrusted text: nothing here is parsed, and an invalid schema,
/// pattern or grammar is refused where it is compiled rather than where it is written down.
///
/// [`Self::Text`] is not "no format" spelled differently — it is the answer to the question, and it
/// is what a request that names none carries. There is no `Option` around this for the same reason
/// there is no fallback inside it: a request either states a shape or states that it does not care,
/// and both are statements.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ResponseFormat {
    /// No constraint. Every token the model can produce, may be produced.
    #[default]
    Text,
    /// Any JSON value.
    JsonObject,
    /// A JSON Schema document, as the client wrote it.
    JsonSchema { document: String },
    /// A pattern the whole answer must match, anchored at both ends.
    Regex { pattern: String },
    /// A grammar the whole answer must derive, in one of the two spellings chapter 20 names.
    Grammar {
        source: String,
        syntax: GrammarDialect,
    },
}

/// Which spelling a grammar arrived in.
///
/// Two, and not a string: the set is closed in `tenta-structured-output` and a third spelling would
/// be a compilation error at the match that compiles it rather than a grammar that quietly parsed
/// as the other one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrammarDialect {
    Bnf,
    Ebnf,
}

impl ResponseFormat {
    /// The name a report prints for this shape.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::JsonObject => "json-object",
            Self::JsonSchema { .. } => "json-schema",
            Self::Regex { .. } => "regex",
            Self::Grammar {
                syntax: GrammarDialect::Bnf,
                ..
            } => "grammar-bnf",
            Self::Grammar {
                syntax: GrammarDialect::Ebnf,
                ..
            } => "grammar-ebnf",
        }
    }

    /// Whether this shape constrains anything.
    #[must_use]
    pub const fn constrains(&self) -> bool {
        !matches!(self, Self::Text)
    }
}

impl GenerationParameters {
    /// Checks the parameters, naming the first one that is out of range.
    ///
    /// Every clause returns a refusal rather than clamping. A clamped parameter is a request the
    /// caller did not make, answered as though they had.
    pub fn validated(self) -> StepCommitResult<Self> {
        if self.max_tokens == 0 {
            return Err(StepCommitRefusal::GenerationParameterRefused {
                parameter: "max_tokens",
                reason: "is zero, and a request for no tokens has no result",
            });
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(StepCommitRefusal::GenerationParameterRefused {
                parameter: "temperature",
                reason: "is negative or not a number",
            });
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(StepCommitRefusal::GenerationParameterRefused {
                parameter: "top_p",
                reason: "is outside (0, 1]",
            });
        }
        if self.stop.iter().any(String::is_empty) {
            return Err(StepCommitRefusal::GenerationParameterRefused {
                parameter: "stop",
                reason: "holds an empty stop string, which every position begins",
            });
        }
        for (index, token) in self.stop_tokens.iter().enumerate() {
            if self
                .stop_tokens
                .get(..index)
                .is_some_and(|earlier| earlier.contains(token))
            {
                return Err(StepCommitRefusal::GenerationParameterRefused {
                    parameter: "stop_tokens",
                    reason: "names one token twice, and a list that repeats itself hides a mistake",
                });
            }
        }
        if self.max_time_seconds == Some(0) {
            return Err(StepCommitRefusal::GenerationParameterRefused {
                parameter: "max_time_seconds",
                reason: "is zero, so the request would end before its first step",
            });
        }
        Ok(self)
    }

    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.u32(self.max_tokens);
        writer.text(&format!("{:.6}", self.temperature));
        writer.text(&format!("{:.6}", self.top_p));
        // written only where a bound is set, so a request without one keeps the canonical bytes it
        // had before the field existed
        if self.top_k != 0 {
            writer.text("top_k");
            writer.u32(self.top_k);
        }
        writer.u64(self.stop.len() as u64);
        for stop in &self.stop {
            writer.text(stop);
        }
        writer.u64(self.stop_tokens.len() as u64);
        for token in &self.stop_tokens {
            writer.u32(*token);
        }
        match self.max_time_seconds {
            None => writer.u64(0),
            Some(seconds) => {
                writer.u64(1);
                writer.u64(seconds);
            }
        }
        writer.u64(self.seed);
    }
}

/// What the runtime does when the prompt is longer than the pinned window.
///
/// Not a number: the *policy* is what the fingerprint carries, because "the last 2048 tokens of a
/// 4000-token prompt" and "a 2048-token prompt" are different inputs that happen to hold the same
/// tokens.
///
/// Deliberately **not** [`tenta_state::window::ContextWindowPolicy`], and named differently so
/// nobody has to work out which is meant. That one says how much of the past a *layer* attends to —
/// full, sliding, sink-plus-window, compressive — and it is a property of the model's attention.
/// This one says what happens to a *prompt* that does not fit, and it is a property of admission.
/// `TF-P02-030`'s `E137` gate caught them sharing a name, which is exactly the case the allowlist
/// says to resolve by renaming rather than by writing an entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum PromptWindowPolicy {
    /// The prompt is used whole, and one longer than the window is refused.
    Full,
    /// The oldest tokens are dropped to fit.
    TruncateLeft,
    /// A window slides over the prompt, so old positions leave as new ones arrive.
    SlidingWindow,
}

impl PromptWindowPolicy {
    pub const ALL: &'static [Self] = &[Self::Full, Self::TruncateLeft, Self::SlidingWindow];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::TruncateLeft => "truncate-left",
            Self::SlidingWindow => "sliding-window",
        }
    }

    /// This kind's position in [`Self::ALL`], and the only thing binding that hand-written array to
    /// the enum. The match is exhaustive, so a variant added to the enum does not compile until it
    /// is given an ordinal, and `all_tables_are_bound_to_their_enum_by_an_ordinal` then requires
    /// that ordinal to index `ALL` back to the variant — which the array cannot do unless it grew
    /// too.
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Full => 0,
            Self::TruncateLeft => 1,
            Self::SlidingWindow => 2,
        }
    }

    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }
}

impl fmt::Display for PromptWindowPolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The versions this request is answered against, fixed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinnedVersions {
    model: ContentHash,
    processors: ContentHash,
    configuration: ContentHash,
    context_window: usize,
}

impl PinnedVersions {
    #[must_use]
    pub const fn pin(
        model: ContentHash,
        processors: ContentHash,
        configuration: ContentHash,
        context_window: usize,
    ) -> Self {
        Self {
            model,
            processors,
            configuration,
            context_window,
        }
    }

    #[must_use]
    pub const fn context_window(&self) -> usize {
        self.context_window
    }

    #[must_use]
    pub const fn model(&self) -> &ContentHash {
        &self.model
    }

    /// The processor version this request is answered against.
    ///
    /// [`Self::still_current`] compares all three; a caller that wants to say *which* of them a
    /// request is pinned to had only the model to read. A pin nobody can name is a pin nobody can
    /// report — `TF-P02-024` needs the three in a run's record, not one.
    #[must_use]
    pub const fn processors(&self) -> &ContentHash {
        &self.processors
    }

    /// The configuration version this request is answered against.
    #[must_use]
    pub const fn configuration(&self) -> &ContentHash {
        &self.configuration
    }

    /// Whether the world still holds what this request pinned.
    ///
    /// Called before each stateful step. It refuses rather than repinning: a request whose model
    /// version moved under it is not the request that was admitted, and continuing would answer
    /// with a mixture of two versions.
    pub fn still_current(&self, current: &Self) -> StepCommitResult<()> {
        if self.model != current.model {
            return Err(StepCommitRefusal::PinnedVersionChanged { subject: "model" });
        }
        if self.processors != current.processors {
            return Err(StepCommitRefusal::PinnedVersionChanged {
                subject: "processor",
            });
        }
        if self.configuration != current.configuration {
            return Err(StepCommitRefusal::PinnedVersionChanged {
                subject: "configuration",
            });
        }
        // The fourth field, and it was missing. `context_window` is pinned by the same call that
        // pins the other three, it is inside `write_canonical` so it is inside the fingerprint, and
        // a request whose window moved under it is answered against a different admission decision
        // than the one it passed: `accept` refused or truncated the prompt against the old number.
        // Comparing three of four made the check say "still current" about a set it had not fully
        // compared.
        if self.context_window != current.context_window {
            return Err(StepCommitRefusal::PinnedVersionChanged {
                subject: "context window",
            });
        }
        Ok(())
    }

    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.digest(&self.model);
        writer.digest(&self.processors);
        writer.digest(&self.configuration);
        writer.u64(self.context_window as u64);
    }
}

/// What makes two requests the same request, for the cache.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SemanticFingerprint(ContentHash);

impl SemanticFingerprint {
    /// The fingerprint of one prepared input.
    ///
    /// The window policy is inside it. So is the pinned version set, so is the parameter set, and
    /// so are the tokens — everything that changes what the answer would be.
    pub fn of(
        versions: &PinnedVersions,
        policy: PromptWindowPolicy,
        parameters: &GenerationParameters,
        tokens: &[u32],
    ) -> StepCommitResult<Self> {
        let mut writer = CanonicalWriter::new();
        writer.text("semantic-fingerprint");
        versions.write_canonical(&mut writer);
        writer.text(policy.as_str());
        parameters.write_canonical(&mut writer);
        writer.u64(tokens.len() as u64);
        for token in tokens {
            writer.u32(*token);
        }
        Ok(Self(writer.hash(schema("request-flow-fingerprint", 1)?)?))
    }

    #[must_use]
    pub const fn hash(&self) -> &ContentHash {
        &self.0
    }
}

/// What a cache lookup found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CacheOutcome {
    /// Nothing was found; the whole prompt is prefilled.
    Miss,
    /// A committed prefix of this exact input is already in the cache.
    PrefixHit { tokens: usize },
}

impl CacheOutcome {
    /// How many prompt tokens the prefill can skip.
    #[must_use]
    pub const fn reusable_tokens(self) -> usize {
        match self {
            Self::Miss => 0,
            Self::PrefixHit { tokens } => tokens,
        }
    }
}

/// The prefix and state cache, as the flow sees it.
///
/// Keyed by the whole fingerprint, which is why a truncated prompt cannot collide with a full one:
/// the policy is in the key.
#[derive(Debug, Default)]
pub struct PrefixCache {
    entries: BTreeMap<Vec<u8>, usize>,
}

impl PrefixCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Publishes a cacheable prefix. Step 24's local half.
    pub fn publish(&mut self, fingerprint: &SemanticFingerprint, tokens: usize) {
        self.entries
            .insert(fingerprint.hash().digest().to_vec(), tokens);
    }

    /// Step 7.
    #[must_use]
    pub fn lookup(&self, fingerprint: &SemanticFingerprint) -> CacheOutcome {
        match self.entries.get(fingerprint.hash().digest().as_slice()) {
            Some(tokens) => CacheOutcome::PrefixHit { tokens: *tokens },
            None => CacheOutcome::Miss,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Who owns each named resource a request asks for.
///
/// Step 2 of chapter 38.1 validates ownership and scope of the model, the tools and the adapters.
/// A check that compared the context's tenant with itself would pass for every input, so the owning
/// tenant of each resource is an **input** here: the caller resolves the resource and says who owns
/// it, and the context says whether this request may use it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestedResources {
    model: TenantId,
    adapters: Vec<(String, TenantId)>,
    tools: Vec<(String, TenantId)>,
}

impl RequestedResources {
    /// The model alone, owned by `model`.
    #[must_use]
    pub const fn of_model(model: TenantId) -> Self {
        Self {
            model,
            adapters: Vec::new(),
            tools: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_adapter(mut self, name: &str, owner: TenantId) -> Self {
        self.adapters.push((name.to_owned(), owner));
        self
    }

    #[must_use]
    pub fn with_tool(mut self, name: &str, owner: TenantId) -> Self {
        self.tools.push((name.to_owned(), owner));
        self
    }

    #[must_use]
    pub const fn model(&self) -> TenantId {
        self.model
    }

    #[must_use]
    pub fn adapters(&self) -> &[(String, TenantId)] {
        &self.adapters
    }

    #[must_use]
    pub fn tools(&self) -> &[(String, TenantId)] {
        &self.tools
    }

    /// Resolves every named resource against the context, refusing at the first one not owned.
    ///
    /// The refusal names the resource, because "this request may not use adapter *x*" and "this
    /// request may not use anything" are different answers and only one of them is true.
    pub fn admit(&self, context: &SecurityContext) -> StepCommitResult<()> {
        context
            .owns(self.model, "model")
            .map_err(StepCommitRefusal::Authorization)?;
        for (name, owner) in &self.adapters {
            context.owns(*owner, "adapter set").map_err(|_| {
                StepCommitRefusal::ResourceNotOwned {
                    kind: "adapter set",
                    name: name.clone(),
                }
            })?;
        }
        for (name, owner) in &self.tools {
            // A tool is reached through an endpoint, which is the resource class chapter 33 gives
            // it. Naming it as a model or an adapter would give it the wrong scope.
            context
                .owns(*owner, "endpoint")
                .map_err(|_| StepCommitRefusal::ResourceNotOwned {
                    kind: "tool",
                    name: name.clone(),
                })?;
        }
        Ok(())
    }
}

/// A request that has been accepted, validated and pinned.
#[derive(Clone, Debug)]
pub struct AcceptedRequest {
    request: RequestId,
    context: SecurityContext,
    parameters: GenerationParameters,
    policy: PromptWindowPolicy,
    versions: PinnedVersions,
    resources: RequestedResources,
    tokens: Vec<u32>,
    fingerprint: SemanticFingerprint,
}

impl AcceptedRequest {
    /// Steps 1 to 6, in the chapter's order, refusing at the first thing that is wrong.
    ///
    /// Ownership and scope go through the context rather than through a boolean the caller passes:
    /// `TF-P02-018` made [`SecurityContext::admits`] the only answer, and this is a caller of it.
    pub fn accept(
        request: RequestId,
        context: SecurityContext,
        parameters: GenerationParameters,
        policy: PromptWindowPolicy,
        versions: PinnedVersions,
        resources: &RequestedResources,
        prompt: &[u32],
    ) -> StepCommitResult<Self> {
        // Step 2: may this subject do this at all, and does it own what it named. Every named
        // resource is resolved against its own owning tenant — a check against the context's own
        // tenant would be a comparison of a value with itself, which no input can fail.
        context
            .admits(AuthorizedOperationKind::StepCommit)
            .map_err(StepCommitRefusal::Authorization)?;
        resources.admit(&context)?;
        let parameters = parameters.validated()?;
        if prompt.is_empty() {
            return Err(StepCommitRefusal::PromptLengthRefused {
                tokens: 0,
                limit: versions.context_window(),
            });
        }
        // Step 5's consequence, decided by the pinned policy rather than by whatever is convenient.
        let tokens = match policy {
            PromptWindowPolicy::Full => {
                if prompt.len() > versions.context_window() {
                    return Err(StepCommitRefusal::PromptLengthRefused {
                        tokens: prompt.len(),
                        limit: versions.context_window(),
                    });
                }
                prompt.to_vec()
            }
            PromptWindowPolicy::TruncateLeft => {
                let start = prompt.len().saturating_sub(versions.context_window());
                prompt.get(start..).unwrap_or_default().to_vec()
            }
            // Refused, not aliased. These two arms were one arm, so a request that asked for a
            // sliding window was answered with a left truncation under the sliding window's name —
            // and the two are different policies: a left truncation happens once, at admission,
            // and never again, while a sliding window keeps dropping old positions as new ones
            // arrive during generation. Nothing in this crate drops a committed position: the
            // decode loop only appends, and evicting state as the window moves belongs to the
            // cache runtime. Until something implements that, the honest answer to the request is
            // a refusal. The variant stays in the enum because it is a real policy of chapter 38
            // and it is inside the semantic fingerprint; what it does not have is a behaviour here.
            PromptWindowPolicy::SlidingWindow => {
                return Err(StepCommitRefusal::PromptWindowPolicyUnimplemented {
                    policy: PromptWindowPolicy::SlidingWindow,
                });
            }
        };
        let fingerprint = SemanticFingerprint::of(&versions, policy, &parameters, &tokens)?;
        Ok(Self {
            request,
            context,
            parameters,
            policy,
            versions,
            resources: resources.clone(),
            tokens,
            fingerprint,
        })
    }

    /// The named resources the request was admitted for, with their owners.
    #[must_use]
    pub const fn resources(&self) -> &RequestedResources {
        &self.resources
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn context(&self) -> &SecurityContext {
        &self.context
    }

    #[must_use]
    pub const fn parameters(&self) -> &GenerationParameters {
        &self.parameters
    }

    #[must_use]
    pub const fn policy(&self) -> PromptWindowPolicy {
        self.policy
    }

    #[must_use]
    pub const fn versions(&self) -> &PinnedVersions {
        &self.versions
    }

    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    #[must_use]
    pub const fn fingerprint(&self) -> &SemanticFingerprint {
        &self.fingerprint
    }
}
