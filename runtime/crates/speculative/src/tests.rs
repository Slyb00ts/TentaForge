// =============================================================================
// File: tests.rs
// Description: The card's acceptance criteria, against an exact CPU reference target built out of
//              `tenta-reference` operators.
// Example: cargo test -p tenta-speculative
// =============================================================================

//! ## What the target is
//!
//! [`reference_target::ReferenceTarget`] is a one-layer transformer whose every arithmetic step is
//! a `tenta-reference` operator: `qwen::rms_norm`, `qwen::rotate_head`, `qwen::attend`,
//! `residual_add` and `gated_silu`. It is small — four heads of sixteen elements, a vocabulary of
//! twenty-four — and it is **not** a model anybody would serve. What matters is that it is an
//! independent, exact CPU computation: nothing in `tenta-speculative` decides what it answers, so
//! "the accepted prefix is what the target would have produced on its own" is checked against a
//! computation this crate cannot influence rather than against a second run of itself.
//!
//! Comparing two paths that both call this crate's selection would prove nothing about the
//! selection. What the equivalence tests prove is narrower and is the thing that can go wrong:
//! given the same target, speculation commits the same tokens as no speculation, in the same order,
//! with the same state behind them.
//!
//! ## What these tests do not do
//!
//! They do not run a GGUF model, a GPU or the frozen-token check. See `evidence/TF-P02-021/`.

use crate::composition::CompositionPolicy;
use crate::config::{SpeculationConfig, SpeculationFingerprint};
use crate::driver::PlainDecoder;
use crate::error::SpeculationRefusal;
use crate::metrics::AcceptanceStatistic;
use crate::mode::{LossyProfile, VerificationMode};
use crate::ngram::PromptLookupSpeculator;
use crate::phase::SpeculationPhase;
use crate::provider::{
    Proposal, ProposalTicket, ProposedToken, ProviderId, SPECULATOR_SNAPSHOT_SCHEMA_VERSION,
    SpecContext, Speculator, SpeculatorCapabilities, SpeculatorSnapshot,
};
use crate::registry::SpeculatorRegistry;
use crate::rng::SpeculationRngPolicy;
use crate::session::{CycleOutcome, SpeculationSession};
use crate::state::{ConstraintFactory, DecodeState, StateBlock};
use crate::verify::{RejectionReason, VerificationOutcome};
use crate::{SpeculationBudget, SpeculationResult, TargetModel};
use std::sync::{Arc, Mutex};
use tenta_core_types::ContentHash;
use tenta_processors::sampling::SelectionMethod;
use tenta_processors::{LogicalRng, SamplingPipeline, SamplingPipelineBuilder, SamplingStage};
use tenta_request_runtime::{Checkpoint, CheckpointKind, TokenId};
use tenta_structured_output::{
    ByteVocabulary, ConstraintKind, ConstraintResult, ConstraintSnapshot, ConstraintSpec,
    GenerationState, GrammarLimits, TokenConstraint, TokenMask, VocabularySize,
};
use tenta_telemetry::DeclaredWarmup;

const VOCAB: u32 = 24;
const SEED: u64 = 0x5eed_1234_abcd_0001;

/// The reference target's own answer to the frozen prompt, unconstrained, at fifteen positions.
///
/// Recorded in `evidence/TF-P02-021/correctness-equivalence.md` from the run that produced it. It is
/// this crate's local equivalent of a frozen token: a change to the reference target, to the
/// sampling pipeline the tests build, or to the selection moves it, and moving it is a change to an
/// answer that has to be explained rather than re-recorded.
const REFERENCE_ANSWER: [u32; 15] = [5, 15, 5, 14, 23, 23, 4, 12, 3, 23, 23, 23, 22, 6, 6];

/// The same, with `[a-l]*` in force, at eleven positions.
const CONSTRAINED_REFERENCE_ANSWER: [u32; 11] = [5, 23, 23, 7, 5, 5, 23, 23, 8, 0, 0];

fn raw(tokens: &[TokenId]) -> Vec<u32> {
    tokens.iter().map(|token| token.get()).collect()
}

// -------------------------------------------------------------------------------------------
// The exact CPU reference target
// -------------------------------------------------------------------------------------------

mod reference_target {
    use super::VOCAB;
    use crate::error::SpeculationResult;
    use crate::target::TargetModel;
    use tenta_processors::Logits;
    use tenta_reference::qwen;
    use tenta_reference::{gated_silu, residual_add};
    use tenta_request_runtime::TokenId;
    use tenta_structured_output::VocabularySize;

    const HIDDEN: usize = 64;
    const HEADS: usize = 4;
    const HEAD: usize = HIDDEN / HEADS;
    const EPSILON: f32 = 1.0e-5;
    const ROPE_BASE: f32 = 10_000.0;

    /// A one-layer transformer whose every step is a `tenta-reference` operator.
    pub struct ReferenceTarget {
        vocabulary: VocabularySize,
        embedding: Vec<f32>,
        attention_norm: Vec<f32>,
        gate_norm: Vec<f32>,
        up_norm: Vec<f32>,
        scale: f32,
    }

    impl ReferenceTarget {
        pub fn new(vocabulary: VocabularySize, seed: u64) -> Self {
            let mut stream = Stream::new(seed);
            let embedding = (0..VOCAB as usize * HIDDEN)
                .map(|_| stream.next_unit())
                .collect();
            let attention_norm = (0..HIDDEN).map(|_| 0.5 + stream.next_unit()).collect();
            let gate_norm = (0..HIDDEN).map(|_| 0.5 + stream.next_unit()).collect();
            let up_norm = (0..HIDDEN).map(|_| 0.5 + stream.next_unit()).collect();
            Self {
                vocabulary,
                embedding,
                attention_norm,
                gate_norm,
                up_norm,
                scale: 2.0 / (HIDDEN as f32).sqrt(),
            }
        }

        fn embed(&self, token: TokenId) -> Vec<f32> {
            let start = token.get() as usize * HIDDEN;
            self.embedding[start..start + HIDDEN].to_vec()
        }

        /// The normalised hidden state of one position, before the rotary.
        fn hidden(&self, token: TokenId) -> Vec<f32> {
            let mut values = self.embed(token);
            qwen::rms_norm(&mut values, &self.attention_norm, EPSILON);
            values
        }
    }

    impl TargetModel for ReferenceTarget {
        fn logits(&self, prefix: &[TokenId]) -> SpeculationResult<Logits> {
            assert!(
                !prefix.is_empty(),
                "the target is never asked about an empty prefix"
            );
            let context = prefix.len();

            let mut keys = vec![0.0f32; context * HIDDEN];
            let mut values = vec![0.0f32; context * HIDDEN];
            for (position, token) in prefix.iter().enumerate() {
                let hidden = self.hidden(*token);
                values[position * HIDDEN..(position + 1) * HIDDEN].copy_from_slice(&hidden);
                let mut rotated = hidden;
                for head in 0..HEADS {
                    qwen::rotate_head(
                        &mut rotated[head * HEAD..(head + 1) * HEAD],
                        position,
                        HEAD,
                        ROPE_BASE,
                    );
                }
                keys[position * HIDDEN..(position + 1) * HIDDEN].copy_from_slice(&rotated);
            }

            let last = context - 1;
            let query = keys[last * HIDDEN..(last + 1) * HIDDEN].to_vec();
            let mut attention = vec![0.0f32; HIDDEN];
            for head in 0..HEADS {
                let mut head_keys = Vec::with_capacity(context * HEAD);
                let mut head_values = Vec::with_capacity(context * HEAD);
                for position in 0..context {
                    let at = position * HIDDEN + head * HEAD;
                    head_keys.extend_from_slice(&keys[at..at + HEAD]);
                    head_values.extend_from_slice(&values[at..at + HEAD]);
                }
                qwen::attend(
                    &query[head * HEAD..(head + 1) * HEAD],
                    &head_keys,
                    &head_values,
                    context,
                    &mut attention[head * HEAD..(head + 1) * HEAD],
                );
            }

            let residual = values[last * HIDDEN..(last + 1) * HIDDEN].to_vec();
            let merged = residual_add(&residual, &attention).expect("finite residual");
            let mut gate = merged.clone();
            qwen::rms_norm(&mut gate, &self.gate_norm, EPSILON);
            let mut up = merged.clone();
            qwen::rms_norm(&mut up, &self.up_norm, EPSILON);
            let feed = gated_silu(&gate, &up).expect("finite feed-forward");
            let out = residual_add(&merged, &feed).expect("finite output");

            let logits: Vec<f32> = (0..VOCAB as usize)
                .map(|token| {
                    let row = &self.embedding[token * HIDDEN..(token + 1) * HIDDEN];
                    out.iter().zip(row).map(|(a, b)| a * b).sum::<f32>() * self.scale
                })
                .collect();
            Ok(Logits::new(self.vocabulary, logits)?)
        }
    }

    /// `SplitMix64`, so the weights are the same on every machine and in every run.
    struct Stream(u64);

    impl Stream {
        const fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        /// A value in `[-1, 1)`.
        fn next_unit(&mut self) -> f32 {
            let bits = (self.next_u64() >> 40) as f32 / (1_u64 << 24) as f32;
            bits * 2.0 - 1.0
        }
    }
}

use reference_target::ReferenceTarget;

// -------------------------------------------------------------------------------------------
// Test providers
// -------------------------------------------------------------------------------------------

/// A provider that proposes what a test told it to, by position.
struct ScriptedSpeculator {
    capabilities: SpeculatorCapabilities,
    provider: ProviderId,
    script: Vec<Vec<TokenId>>,
    calls: u64,
}

impl ScriptedSpeculator {
    fn new(name: &str, script: Vec<Vec<TokenId>>) -> SpeculationResult<Self> {
        let provider = ProviderId::new(name, 1)?;
        let longest = script.iter().map(Vec::len).max().unwrap_or(1).max(1);
        Ok(Self {
            capabilities: SpeculatorCapabilities::declare(
                provider.clone(),
                longest,
                7,
                1024,
                true,
            )?,
            provider,
            script,
            calls: 0,
        })
    }
}

/// **A provider that does not check whose snapshot it was handed.**
///
/// Exists so the registry's own `snapshot.admit(provider)` can be tested at all. Every shipped
/// provider checks the id inside its own `restore`, so removing the registry's check changed no
/// test — a critic measured that on 2026-09-05 and it was a real coverage hole, not a redundancy
/// worth removing: the registry's promise is that a foreign snapshot set is refused **whole**, and
/// that promise cannot rest on providers written by somebody else.
struct LaxSpeculator {
    inner: ScriptedSpeculator,
    restored: Option<ProviderId>,
}

impl LaxSpeculator {
    fn new(name: &str, script: Vec<Vec<TokenId>>) -> SpeculationResult<Self> {
        Ok(Self {
            inner: ScriptedSpeculator::new(name, script)?,
            restored: None,
        })
    }
}

impl Speculator for LaxSpeculator {
    fn capabilities(&self) -> SpeculatorCapabilities {
        self.inner.capabilities()
    }

    fn propose(&mut self, context: &SpecContext<'_>) -> SpeculationResult<ProposalTicket> {
        self.inner.propose(context)
    }

    fn checkpoint(&self) -> SpeculationResult<SpeculatorSnapshot> {
        self.inner.checkpoint()
    }

    /// Takes whatever it is given, on purpose.
    fn restore(&mut self, snapshot: &SpeculatorSnapshot) -> SpeculationResult<()> {
        self.restored = Some(snapshot.provider().clone());
        Ok(())
    }
}

impl Speculator for ScriptedSpeculator {
    fn capabilities(&self) -> SpeculatorCapabilities {
        self.capabilities.clone()
    }

    fn propose(&mut self, context: &SpecContext<'_>) -> SpeculationResult<ProposalTicket> {
        self.calls += 1;
        let entries = self
            .script
            .get(context.position() as usize)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .take(context.budget().proposal_length())
            .map(|token| ProposedToken::new(token, self.provider.clone()))
            .collect();
        let proposal = Proposal::new(
            context.position(),
            entries,
            context.vocabulary(),
            &context.budget(),
        )?;
        Ok(ProposalTicket::new(proposal, 7))
    }

    fn checkpoint(&self) -> SpeculationResult<SpeculatorSnapshot> {
        Ok(SpeculatorSnapshot::of(
            self.provider.clone(),
            self.calls.to_be_bytes().to_vec(),
        ))
    }

    fn restore(&mut self, snapshot: &SpeculatorSnapshot) -> SpeculationResult<()> {
        snapshot.admit(&self.provider)?;
        let body = snapshot.body();
        if body.len() != 8 {
            return Err(SpeculationRefusal::MalformedSnapshot {
                reason: "body is not the length this provider writes",
            });
        }
        let mut bytes = [0_u8; 8];
        bytes.copy_from_slice(body);
        self.calls = u64::from_be_bytes(bytes);
        Ok(())
    }
}

/// Where an instrumented constraint writes what it produced: the number of tokens it had consumed
/// when it was asked, and the digest of the mask it answered with.
type MaskLog = Arc<Mutex<Vec<(u32, ContentHash)>>>;

/// A constraint that records every mask it produced, with the position it produced it at.
struct RecordingConstraint {
    inner: Box<dyn TokenConstraint>,
    log: MaskLog,
}

impl TokenConstraint for RecordingConstraint {
    fn allowed_tokens(&mut self, state: &GenerationState) -> ConstraintResult<TokenMask> {
        let mask = self.inner.allowed_tokens(state)?;
        let consumed = self.inner.snapshot()?.consumed();
        if let Ok(mut log) = self.log.lock() {
            log.push((consumed, mask.digest()?));
        }
        Ok(mask)
    }

    fn update(&mut self, token: TokenId) -> ConstraintResult<()> {
        self.inner.update(token)
    }

    fn snapshot(&self) -> ConstraintResult<ConstraintSnapshot> {
        self.inner.snapshot()
    }

    fn kind(&self) -> ConstraintKind {
        self.inner.kind()
    }

    fn is_accepting(&self) -> bool {
        self.inner.is_accepting()
    }
}

// -------------------------------------------------------------------------------------------
// Builders
// -------------------------------------------------------------------------------------------

fn limits() -> GrammarLimits {
    GrammarLimits::strict()
}

fn vocabulary() -> VocabularySize {
    VocabularySize::new(VOCAB, &limits()).expect("a vocabulary of twenty-four")
}

fn letters() -> Vec<String> {
    (0..VOCAB)
        .map(|index| ((b'a' + index as u8) as char).to_string())
        .collect()
}

fn byte_vocabulary() -> ByteVocabulary {
    let owned = letters();
    let pieces: Vec<&str> = owned.iter().map(String::as_str).collect();
    ByteVocabulary::spelled(&pieces, VOCAB - 1, &limits()).expect("a byte vocabulary")
}

fn pipeline(constrained: bool) -> SamplingPipeline {
    let mut builder = SamplingPipelineBuilder::current().expect("the current ordering version");
    if constrained {
        builder = builder.then(SamplingStage::Constraint);
    }
    builder
        .then(SamplingStage::temperature(4.0).expect("a legal temperature"))
        .then(SamplingStage::top_k(8).expect("a legal top-k"))
        .then(SamplingStage::selection(SelectionMethod::Seeded).expect("a legal selection"))
        .finish()
        .expect("a pipeline in chapter 21's order")
}

/// The same shape as [`pipeline`], with the greedy selection instead of the seeded one.
///
/// Used by the `FlowBackend` decorator's test, where the point is that the drafter offering exactly
/// what the target produces is accepted whole — a claim that only means something when the target's
/// selection is a function of its logits and not of a generator.
fn greedy_pipeline() -> SamplingPipeline {
    SamplingPipelineBuilder::current()
        .expect("the current ordering version")
        .then(SamplingStage::selection(SelectionMethod::Greedy).expect("a legal selection"))
        .finish()
        .expect("a pipeline in chapter 21's order")
}

/// The generator-slot policy every test in this file configures.
fn config_rng() -> SpeculationRngPolicy {
    SpeculationRngPolicy::of(0, 1).expect("a legal stride")
}

fn budget(proposal: usize, providers: usize) -> SpeculationBudget {
    SpeculationBudget::declare(proposal, providers, 1 << 20).expect("a legal budget")
}

fn config_with(
    mode: VerificationMode,
    policy: CompositionPolicy,
    proposal: usize,
    constrained: bool,
) -> SpeculationConfig {
    let providers = policy.providers().len();
    SpeculationConfig::new(
        mode,
        policy,
        budget(proposal, providers),
        SpeculationRngPolicy::of(0, 1).expect("a legal stride"),
        pipeline(constrained),
        vocabulary(),
    )
    .expect("a legal configuration")
}

fn prompt() -> Vec<TokenId> {
    [0_u32, 3, 1, 4, 1, 5]
        .into_iter()
        .map(TokenId::new)
        .collect()
}

fn regex_factory(log: Option<MaskLog>) -> ConstraintFactory {
    ConstraintFactory::new(Box::new(move || {
        let spec = ConstraintSpec::Regex {
            pattern: "[a-l]*".to_owned(),
        };
        let compiled = spec.compile(Box::new(byte_vocabulary()), limits())?;
        let boxed: Box<dyn TokenConstraint> = match &log {
            None => Box::new(compiled),
            Some(log) => Box::new(RecordingConstraint {
                inner: Box::new(compiled),
                log: Arc::clone(log),
            }),
        };
        Ok(boxed)
    }))
}

fn state(constraint: Option<ConstraintFactory>) -> DecodeState {
    state_seeded(SEED, constraint)
}

/// The same state over another generator root.
///
/// The seed is what makes the realisation a realisation: the selection is
/// [`SelectionMethod::Seeded`] over a temperature-4 top-8 distribution, so a different root is a
/// different answer to the same prompt from the same target. `ADR-0006`'s property is stated per
/// seed, so the tests that assert it need more than one.
fn state_seeded(seed: u64, constraint: Option<ConstraintFactory>) -> DecodeState {
    DecodeState::open(
        prompt(),
        vocabulary(),
        LogicalRng::root(seed),
        constraint,
        limits(),
    )
    .expect("a state over a legal prompt")
}

fn target() -> ReferenceTarget {
    ReferenceTarget::new(vocabulary(), 0xfeed_face_dead_beef)
}

fn registry_of(speculators: Vec<Box<dyn Speculator>>) -> SpeculatorRegistry {
    let mut registry = SpeculatorRegistry::new();
    for speculator in speculators {
        registry.register(speculator).expect("a distinct provider");
    }
    registry
}

/// The tokens the plain path produces for `steps` positions, with the answer digest and the
/// blocks behind them.
fn plain_sequence(steps: usize, constrained: bool) -> (Vec<TokenId>, ContentHash, Vec<StateBlock>) {
    plain_sequence_seeded(SEED, steps, constrained)
}

/// The same, from another generator root.
fn plain_sequence_seeded(
    seed: u64,
    steps: usize,
    constrained: bool,
) -> (Vec<TokenId>, ContentHash, Vec<StateBlock>) {
    let config = config_with(
        VerificationMode::Lossless,
        CompositionPolicy::fallback(vec![
            ProviderId::new("prompt-lookup", 1).expect("a legal provider name"),
        ])
        .expect("a legal policy"),
        4,
        constrained,
    );
    let factory = constrained.then(|| regex_factory(None));
    let mut plain =
        PlainDecoder::open(config, state_seeded(seed, factory)).expect("a plain decoder");
    let tokens = plain.run(&target(), steps).expect("a plain run");
    let digest = plain.state().answer_digest().expect("a digest");
    let blocks = plain.state().blocks().to_vec();
    (tokens, digest, blocks)
}

fn run_session(
    session: &mut SpeculationSession,
    target: &dyn TargetModel,
    steps: usize,
) -> Vec<CycleOutcome> {
    let mut outcomes = Vec::new();
    while (session.state().position() as usize) < steps {
        outcomes.push(session.cycle(target).expect("a cycle"));
    }
    outcomes
}

/// A token the plain path did not choose at this position.
fn wrong(token: TokenId) -> TokenId {
    TokenId::new((token.get() + 7) % VOCAB)
}

/// A script that forces every acceptance shape: two accepted then a rejection, a bare rejection,
/// and a fully accepted proposal that has to be paid for with a bonus token.
fn mixed_script(plain: &[TokenId]) -> Vec<Vec<TokenId>> {
    plain
        .iter()
        .enumerate()
        .map(|(position, token)| match position % 3 {
            0 => {
                let next = plain.get(position + 1).copied().unwrap_or(wrong(*token));
                vec![*token, next, wrong(*token)]
            }
            1 => vec![wrong(*token)],
            _ => vec![*token],
        })
        .collect()
}

fn spec_session(
    script: Vec<Vec<TokenId>>,
    proposal: usize,
    constrained: bool,
    log: Option<MaskLog>,
    mode: VerificationMode,
) -> SpeculationSession {
    spec_session_seeded(SEED, script, proposal, constrained, log, mode)
}

/// The same, from another generator root.
fn spec_session_seeded(
    seed: u64,
    script: Vec<Vec<TokenId>>,
    proposal: usize,
    constrained: bool,
    log: Option<MaskLog>,
    mode: VerificationMode,
) -> SpeculationSession {
    let provider = ProviderId::new("scripted", 1).expect("a legal provider name");
    let policy = CompositionPolicy::fallback(vec![provider]).expect("a legal policy");
    let config = config_with(mode, policy, proposal, constrained);
    let registry = registry_of(vec![Box::new(
        ScriptedSpeculator::new("scripted", script).expect("a scripted provider"),
    )]);
    let factory = constrained.then(|| regex_factory(log));
    SpeculationSession::open(config, registry, state_seeded(seed, factory)).expect("a session")
}

// -------------------------------------------------------------------------------------------
// Acceptance criterion: the answer does not change
// -------------------------------------------------------------------------------------------

#[test]
fn speculative_matches_non_speculative_token_for_token() {
    let steps = 14;
    let (plain, _, _) = plain_sequence(steps, false);
    let script = mixed_script(&plain);
    let mut session = spec_session(script, 4, false, None, VerificationMode::Lossless);
    let outcomes = run_session(&mut session, &target(), steps);

    let reached = session.state().position() as usize;
    let (plain, plain_digest, plain_blocks) = plain_sequence(reached, false);
    let speculative = session.state().committed().to_vec();

    assert_eq!(
        raw(&plain),
        REFERENCE_ANSWER[..reached].to_vec(),
        "the reference target's own answer moved"
    );

    // The criterion is equality of the whole sequence, not the length of a common prefix.
    assert_eq!(
        speculative,
        plain,
        "speculation changed the model's answer at position {:?}",
        speculative
            .iter()
            .zip(&plain)
            .position(|(left, right)| left != right)
    );
    assert_eq!(
        session.state().answer_digest().expect("a digest"),
        plain_digest,
        "the answer behind the same tokens differs"
    );
    assert_eq!(
        session.state().rng().counter(),
        reached as u64,
        "the generator is not where the plain path would have left it"
    );
    assert_eq!(
        session.state().blocks(),
        plain_blocks.as_slice(),
        "a draft block survived a commit"
    );

    // The test would pass vacuously if nothing was ever accepted or nothing ever rejected.
    let accepted: usize = outcomes
        .iter()
        .filter_map(CycleOutcome::verification)
        .map(|verification| verification.accepted().len())
        .sum();
    let rejected = outcomes
        .iter()
        .filter_map(CycleOutcome::verification)
        .filter(|verification| {
            matches!(verification.outcome(), VerificationOutcome::Rejected { .. })
        })
        .count();
    assert!(accepted > 0, "no proposal was ever accepted");
    assert!(rejected > 0, "no proposal was ever rejected");
}

#[test]
fn prompt_lookup_speculation_matches_non_speculative_token_for_token() {
    let steps = 14;
    let provider = ProviderId::new("prompt-lookup", 1).expect("a legal provider name");
    let policy = CompositionPolicy::fallback(vec![provider]).expect("a legal policy");
    let config = config_with(VerificationMode::Lossless, policy, 4, false);
    let registry = registry_of(vec![Box::new(
        PromptLookupSpeculator::new(2, 4).expect("a prompt-lookup provider"),
    )]);
    let mut session = SpeculationSession::open(config, registry, state(None)).expect("a session");
    run_session(&mut session, &target(), steps);

    let reached = session.state().position() as usize;
    let (plain, plain_digest, _) = plain_sequence(reached, false);
    assert_eq!(session.state().committed(), plain.as_slice());
    assert_eq!(
        session.state().answer_digest().expect("a digest"),
        plain_digest
    );
}

#[test]
fn constrained_speculation_matches_the_constrained_plain_path() {
    let steps = 10;
    let (plain, _, _) = plain_sequence(steps, true);
    let script = mixed_script(&plain);
    let mut session = spec_session(script, 3, true, None, VerificationMode::Lossless);
    run_session(&mut session, &target(), steps);

    let reached = session.state().position() as usize;
    let (plain, plain_digest, _) = plain_sequence(reached, true);
    assert_eq!(
        raw(&plain),
        CONSTRAINED_REFERENCE_ANSWER[..reached].to_vec(),
        "the constrained reference answer moved"
    );
    assert_eq!(session.state().committed(), plain.as_slice());
    assert_eq!(
        session.state().answer_digest().expect("a digest"),
        plain_digest
    );
    // Every committed token is one the grammar allows: `[a-l]*` admits tokens 0..=11, and the
    // end-of-sequence token wherever the output may legally end — which for this pattern is
    // everywhere. Nothing from `m` to `w` may appear.
    for token in session.state().committed() {
        assert!(
            token.get() < 12 || token.get() == VOCAB - 1,
            "the grammar admits a..l and the end token, got {token}"
        );
    }
}

// -------------------------------------------------------------------------------------------
// Acceptance criterion: deterministic generator consumption
// -------------------------------------------------------------------------------------------

#[test]
fn rng_consumption_independent_of_attempts() {
    let steps = 12;
    let (plain, _, _) = plain_sequence(steps, false);

    let always_right: Vec<Vec<TokenId>> = plain
        .iter()
        .enumerate()
        .map(|(position, _)| plain[position..].iter().copied().take(4).collect())
        .collect();
    let always_wrong: Vec<Vec<TokenId>> = plain.iter().map(|token| vec![wrong(*token)]).collect();
    let mixed = mixed_script(&plain);

    let mut counters = Vec::new();
    let mut sequences = Vec::new();
    for (script, proposal) in [
        (always_right, 4_usize),
        (always_wrong, 1),
        (mixed, 3),
        (Vec::new(), 4),
    ] {
        let mut session = spec_session(script, proposal, false, None, VerificationMode::Lossless);
        while (session.state().position() as usize) < steps {
            session.cycle(&target()).expect("a cycle");
        }
        // Compare at exactly the same position, so the counters are comparable.
        let position = session.state().position();
        counters.push((position, session.state().rng().counter()));
        sequences.push(session.state().committed()[..steps].to_vec());
    }

    for (position, counter) in &counters {
        assert_eq!(
            *counter, *position,
            "the generator's counter is not the committed position under a stride of one"
        );
    }
    let first = sequences.first().expect("four runs").clone();
    for sequence in &sequences {
        assert_eq!(
            *sequence, first,
            "the answer depended on the proposal shape"
        );
    }
}

#[test]
fn an_invalid_generator_slot_is_refused() {
    assert_eq!(
        SpeculationRngPolicy::of(0, 0),
        Err(SpeculationRefusal::InvalidRngStride {
            requested: 0,
            limit: crate::rng::MAX_DRAWS_PER_POSITION,
        })
    );
    assert!(SpeculationRngPolicy::of(0, crate::rng::MAX_DRAWS_PER_POSITION + 1).is_err());
}

// -------------------------------------------------------------------------------------------
// Acceptance criterion: the constraint
// -------------------------------------------------------------------------------------------

#[test]
fn grammar_rejected_draft_token_never_accepted() {
    let steps = 6;
    let denied = TokenId::new(20);
    let script: Vec<Vec<TokenId>> = (0..steps + 4).map(|_| vec![denied]).collect();
    let mut session = spec_session(script, 2, true, None, VerificationMode::Lossless);
    let outcomes = run_session(&mut session, &target(), steps);

    assert!(!outcomes.is_empty());
    for outcome in &outcomes {
        let verification = outcome.verification().expect("a verification");
        assert!(verification.accepted().is_empty());
        match verification.outcome() {
            VerificationOutcome::Rejected {
                reason, proposed, ..
            } => {
                assert_eq!(reason, RejectionReason::ConstraintDenied);
                assert_eq!(proposed, denied);
            }
            other => panic!("a token the grammar denies was not rejected: {other:?}"),
        }
    }
    assert!(
        !session.state().committed().contains(&denied),
        "a token the grammar denies reached the committed tokens"
    );
    for record in session.state().outbox() {
        assert!(
            !record.tokens().contains(&denied),
            "a token the grammar denies reached the outbox"
        );
    }
}

#[test]
fn mask_source_is_shared() {
    let steps = 8;

    let plain_log: MaskLog = Arc::new(Mutex::new(Vec::new()));
    let config = config_with(
        VerificationMode::Lossless,
        CompositionPolicy::fallback(vec![
            ProviderId::new("scripted", 1).expect("a legal provider name"),
        ])
        .expect("a legal policy"),
        3,
        true,
    );
    let mut plain = PlainDecoder::open(
        config,
        state(Some(regex_factory(Some(Arc::clone(&plain_log))))),
    )
    .expect("a plain decoder");
    let plain_tokens = plain.run(&target(), steps).expect("a plain run");

    let spec_log: MaskLog = Arc::new(Mutex::new(Vec::new()));
    let mut session = spec_session(
        mixed_script(&plain_tokens),
        3,
        true,
        Some(Arc::clone(&spec_log)),
        VerificationMode::Lossless,
    );
    run_session(&mut session, &target(), steps);

    let plain_entries = plain_log.lock().expect("the plain log").clone();
    let spec_entries = spec_log.lock().expect("the speculative log").clone();

    // The path without speculation asks the constraint once per position, in order.
    assert_eq!(plain_entries.len(), steps);
    for (position, (consumed, _)) in plain_entries.iter().enumerate() {
        assert_eq!(*consumed as usize, position);
    }

    // Every mask the speculative path used at a position is the mask the plain path used there.
    // Not "an equal mask computed the same way" — the digests are of the mask value that narrowed
    // the selection and that the acceptance check read, and `draw_at` produces exactly one of them
    // per position.
    assert!(!spec_entries.is_empty());
    let mut compared = 0_usize;
    for (consumed, digest) in &spec_entries {
        if let Some((_, expected)) = plain_entries
            .iter()
            .find(|(position, _)| position == consumed)
        {
            assert_eq!(
                digest, expected,
                "the two paths used different masks at position {consumed}"
            );
            compared += 1;
        }
    }
    assert!(
        compared >= steps,
        "the comparison covered {compared} of {steps} positions"
    );
}

// -------------------------------------------------------------------------------------------
// Acceptance criterion: the lossy mode is visible
// -------------------------------------------------------------------------------------------

#[test]
fn lossy_mode_enters_execution_fingerprint() {
    let policy = CompositionPolicy::fallback(vec![
        ProviderId::new("scripted", 1).expect("a legal provider name"),
    ])
    .expect("a legal policy");
    let lossless = config_with(VerificationMode::Lossless, policy, 3, false);
    let lossy = lossless.with_mode(VerificationMode::lossy(LossyProfile::TopKAgreement {
        k: 3,
    }));

    let lossless_print = lossless.fingerprint().expect("a fingerprint");
    let lossy_print = lossy.fingerprint().expect("a fingerprint");
    assert_ne!(lossless_print, lossy_print);
    assert_ne!(lossless_print.digest(), lossy_print.digest());
    assert!(!lossless_print.is_lossy());
    assert_eq!(lossy_print.lossy_profile(), Some("top-k-agreement(3)"));

    // A fingerprint that does not carry the lossy mark is refused for a lossy configuration, and
    // the refusal names the undeclared profile rather than reporting a hash mismatch.
    let undeclared = SpeculationFingerprint::declared(lossy_print.digest().clone(), None);
    assert_eq!(
        undeclared.admit(&lossy),
        Err(SpeculationRefusal::LossyModeMissingFromFingerprint {
            profile: "top-k-agreement(3)".to_owned(),
        })
    );
    assert_eq!(lossy_print.admit(&lossy), Ok(()));
    assert_eq!(
        lossless_print.admit(&lossy),
        Err(SpeculationRefusal::LossyModeMissingFromFingerprint {
            profile: "top-k-agreement(3)".to_owned(),
        })
    );
    assert_eq!(
        lossy_print.admit(&lossless),
        Err(SpeculationRefusal::FingerprintMismatch)
    );
}

/// A surviving candidate the target did *not* draw, at each position of the plain run.
///
/// Computed through the same [`crate::draw_at`] the two paths use, so it is a token the target's
/// own distribution kept and did not choose — exactly what a lossy profile is for.
fn second_choices(plain: &[TokenId]) -> Vec<TokenId> {
    let config = config_with(
        VerificationMode::Lossless,
        CompositionPolicy::fallback(vec![
            ProviderId::new("scripted", 1).expect("a legal provider name"),
        ])
        .expect("a legal policy"),
        1,
        false,
    );
    let model = target();
    let generation = GenerationState::start(vocabulary());
    plain
        .iter()
        .enumerate()
        .map(|(position, token)| {
            let mut history = prompt();
            history.extend_from_slice(&plain[..position]);
            let mut logits = model.logits(&history).expect("target logits");
            let mut rng = LogicalRng::root(SEED);
            let drawn = crate::draw_at(
                &config,
                position as u64,
                &mut logits,
                &history,
                &mut rng,
                None,
                &generation,
            )
            .expect("a draw");
            // The first surviving candidate that is *not* the one the selection drew. Not
            // `ranked[1]`: under a seeded selection the drawn token is not always the most
            // probable, so `ranked[1]` is sometimes the drawn token itself.
            drawn
                .draw()
                .ranked()
                .iter()
                .find(|(candidate, _)| *candidate != drawn.token())
                .map_or_else(|| wrong(*token), |(candidate, _)| *candidate)
        })
        .collect()
}

#[test]
fn a_lossy_profile_accepts_what_lossless_rejects() {
    let steps = 6;
    let (plain, _, _) = plain_sequence(steps, false);
    let second = second_choices(&plain);
    assert!(
        second
            .iter()
            .zip(&plain)
            .any(|(other, chosen)| other != chosen),
        "the second choice is the chosen token everywhere, so the test would prove nothing"
    );
    let script: Vec<Vec<TokenId>> = second.iter().map(|token| vec![*token]).collect();

    let mut strict = spec_session(script.clone(), 1, false, None, VerificationMode::Lossless);
    let strict_outcomes = run_session(&mut strict, &target(), steps);
    let strict_accepted: usize = strict_outcomes
        .iter()
        .filter_map(CycleOutcome::verification)
        .map(|verification| verification.accepted().len())
        .sum();
    assert_eq!(
        strict_accepted, 0,
        "lossless verification accepted a token the target did not choose"
    );

    let mut relaxed = spec_session(
        script,
        1,
        false,
        None,
        VerificationMode::lossy(LossyProfile::TopKAgreement { k: 2 }),
    );
    let relaxed_outcomes = run_session(&mut relaxed, &target(), steps);
    let lossy_accepted = relaxed_outcomes
        .iter()
        .filter_map(CycleOutcome::verification)
        .flat_map(|verification| verification.accepted().iter())
        .filter(|accepted| accepted.is_lossy())
        .count();
    assert!(
        lossy_accepted > 0,
        "a lossy profile that accepts nothing is not a lossy profile"
    );
    assert_ne!(
        relaxed.state().committed(),
        strict.state().committed(),
        "a lossy run that answers exactly like the lossless one proves nothing"
    );
}

#[test]
fn a_lossy_profile_still_cannot_break_the_grammar() {
    let steps = 5;
    let denied = TokenId::new(20);
    let script: Vec<Vec<TokenId>> = (0..steps + 4).map(|_| vec![denied]).collect();
    let mut session = spec_session(
        script,
        1,
        true,
        None,
        VerificationMode::lossy(LossyProfile::TopKAgreement { k: VOCAB }),
    );
    let outcomes = run_session(&mut session, &target(), steps);
    for outcome in &outcomes {
        let verification = outcome.verification().expect("a verification");
        assert!(matches!(
            verification.outcome(),
            VerificationOutcome::Rejected {
                reason: RejectionReason::ConstraintDenied,
                ..
            }
        ));
    }
    assert!(!session.state().committed().contains(&denied));
}

// -------------------------------------------------------------------------------------------
// Acceptance criterion: rollback from every phase
// -------------------------------------------------------------------------------------------

#[derive(Debug, PartialEq, Eq)]
struct Observation {
    position: u64,
    version: u64,
    blocks: Vec<StateBlock>,
    rng_counter: u64,
    outbox: usize,
    constraint: Option<ConstraintSnapshot>,
    logical: ContentHash,
}

fn observe(state: &DecodeState) -> Observation {
    Observation {
        position: state.position(),
        version: state.version().get(),
        blocks: state.blocks().to_vec(),
        rng_counter: state.rng().counter(),
        outbox: state.outbox().len(),
        constraint: state.constraint_snapshot().expect("a constraint snapshot"),
        logical: state.logical_digest().expect("a digest"),
    }
}

/// **The safe point names its blocks by content, because `logical_digest` does not cover them.**
///
/// The guard at the end of `rollback_to` compared `logical_digest` and promised beside itself that
/// "a field someone adds and forgets to restore fails here". Blocks live in `physical_digest`, not
/// in `logical_digest`, so for the block vector that promise was empty. `physical_digest` cannot be
/// compared whole — it carries the representation generation, which a rollback deliberately moves
/// **forward** — so the safe point carries the block half on its own.
///
/// **What this test can and cannot show, said plainly.** It shows the digest is sensitive to the
/// blocks, which is what makes the new guard mean something. It does not drive the guard to fire,
/// because no operation reachable through today's public API leaves a state whose blocks differ in
/// content at the safe point's count — rollback truncates and never rewrites. It is a guard against
/// a change nobody has made yet, exactly like the logical one beside it, and pretending otherwise
/// would be worse than saying so.
#[test]
fn a_safe_point_names_its_blocks_by_content() {
    let (plain, _, _) = plain_sequence(12, true);
    let build = || {
        spec_session(
            mixed_script(&plain),
            3,
            true,
            None,
            VerificationMode::Lossless,
        )
    };

    let mut session = build();
    session.cycle(&target()).expect("a first cycle");
    let early = session.state().safe_point().expect("a safe point");
    let early_blocks = session.state().blocks().len();

    session.cycle(&target()).expect("a second cycle");
    let later = session.state().safe_point().expect("a safe point");
    assert!(
        session.state().blocks().len() > early_blocks,
        "the second cycle published no block, so this test compares nothing"
    );
    assert_ne!(
        early.blocks_digest(),
        later.blocks_digest(),
        "two different block vectors carry the same digest"
    );

    // And the rollback a real interruption performs satisfies the new guard: it runs through
    // `abandon`, which is the only door to `rollback_to`, and the guard is inside it — so a passing
    // interruption is the guard agreeing that the blocks came back as the safe point named them.
    let blocks_before = session.state().blocks().len();
    let digest_before = session
        .state()
        .safe_point()
        .expect("a safe point")
        .blocks_digest()
        .clone();
    let outcome = session
        .cycle_interrupted_after(&target(), Some(SpeculationPhase::SEQUENCE[0]))
        .expect("an interrupted cycle");
    assert!(outcome.committed().is_empty());
    assert_eq!(session.state().blocks().len(), blocks_before);
    assert_eq!(
        session
            .state()
            .safe_point()
            .expect("a safe point")
            .blocks_digest(),
        &digest_before,
        "the rollback restored the count but not the contents"
    );
}

#[test]
fn rollback_from_each_phase() {
    let (plain, _, _) = plain_sequence(12, true);
    for phase in SpeculationPhase::SEQUENCE {
        let mut session = spec_session(
            mixed_script(&plain),
            3,
            true,
            None,
            VerificationMode::Lossless,
        );
        // Two committed cycles, so the safe point is not the origin and the rollback has something
        // to be wrong about.
        session.cycle(&target()).expect("a first cycle");
        session.cycle(&target()).expect("a second cycle");

        let before = observe(session.state());
        let generation_before = session.state().representation_generation();

        let outcome = session
            .cycle_interrupted_after(&target(), Some(*phase))
            .expect("an interrupted cycle");
        assert_eq!(outcome.interrupted(), Some(*phase));
        assert!(
            outcome.committed().is_empty(),
            "an interrupted cycle committed tokens at {phase}"
        );

        let after = observe(session.state());
        assert_eq!(
            after, before,
            "the state after an interruption at {phase} is not the safe point"
        );
        assert!(
            session.state().representation_generation() > generation_before,
            "the rollback at {phase} changed nothing, so it did not undo the draft"
        );
        assert_eq!(session.state().draft_blocks(), 0);
    }
}

#[test]
fn an_interrupted_cycle_does_not_change_the_answer() {
    let steps = 12;
    let (plain, _, _) = plain_sequence(steps, true);
    let mut session = spec_session(
        mixed_script(&plain),
        3,
        true,
        None,
        VerificationMode::Lossless,
    );

    // A preemption at every phase, between real cycles.
    let mut phases = SpeculationPhase::SEQUENCE.iter().cycle();
    while (session.state().position() as usize) < steps {
        let phase = phases.next().copied();
        let interrupted = session
            .cycle_interrupted_after(&target(), phase)
            .expect("an interrupted cycle");
        assert!(interrupted.committed().is_empty());
        session.cycle(&target()).expect("a resumed cycle");
    }

    let reached = session.state().position() as usize;
    let (plain, plain_digest, plain_blocks) = plain_sequence(reached, true);
    assert_eq!(
        session.state().committed(),
        plain.as_slice(),
        "an interrupted speculation changed the answer"
    );
    assert_eq!(
        session.state().answer_digest().expect("a digest"),
        plain_digest
    );
    assert_eq!(session.state().blocks(), plain_blocks.as_slice());
}

#[test]
fn a_safe_point_over_draft_blocks_is_refused() {
    let mut state = state(None);
    state
        .append_draft(&[TokenId::new(1), TokenId::new(2)])
        .expect("a draft");
    assert_eq!(
        state.safe_point(),
        Err(SpeculationRefusal::ForeignSafePoint {
            reason: "would be taken over uncommitted draft blocks",
        })
    );
}

#[test]
fn a_rejected_proposal_leaves_no_trace() {
    let steps = 9;
    let (plain, _, _) = plain_sequence(steps, false);
    let rejected: Vec<TokenId> = plain.iter().map(|token| wrong(*token)).collect();
    let script: Vec<Vec<TokenId>> = rejected.iter().map(|token| vec![*token]).collect();
    let mut session = spec_session(script, 1, false, None, VerificationMode::Lossless);
    run_session(&mut session, &target(), steps);

    // Positional, not "appears anywhere": the same token id is committed at other positions where
    // the target chose it, and that is not a trace of a rejection. What must be true is that the
    // token proposed *at position p* is not the token committed at position p.
    for (position, proposed) in rejected.iter().enumerate() {
        assert_ne!(
            plain.get(position),
            Some(proposed),
            "the script proposed the right token"
        );
        assert_ne!(
            session.state().committed().get(position),
            Some(proposed),
            "the token rejected at position {position} was committed there anyway"
        );
    }
    for block in session.state().blocks() {
        assert!(block.is_committed(), "a draft block outlived its cycle");
    }
    assert_eq!(
        session.metrics().accepted(),
        0,
        "a rejected proposal was counted as accepted"
    );
    // Every cycle of this run is a rejection, so every cycle is a correction. Since 2026-09-05
    // that is a claim and not an identity: `corrections` used to be the literal `1` per cycle, so
    // this line could not fail. Its counterpart lives in
    // `a_fully_accepted_proposal_is_paid_with_a_bonus_token`, where the same quantity must be zero
    // over the same number of cycles — one of the two fails for any definition of `corrections`
    // that is not "the target substituted its own token".
    assert_eq!(session.metrics().corrections(), session.metrics().cycles());
    assert!(session.metrics().cycles() > 0, "no cycle ran");
}

// -------------------------------------------------------------------------------------------
// Acceptance criterion: the snapshot reproduces the proposals
// -------------------------------------------------------------------------------------------

/// The proposals one prompt-lookup provider makes over `steps` positions, starting at `from`.
///
/// The history **grows** one token per step, taken from `history`, because that is what makes the
/// provider's match hint load-bearing. Over a fixed history the hint converges after the first call
/// and every later call finds the same occurrence with or without it, so a trace over a fixed
/// history cannot tell a restored provider from a cold one. Growing it moves the search ceiling
/// away from the hint, and then the two walk the history differently.
fn proposal_trace(
    provider: &mut PromptLookupSpeculator,
    history: &[TokenId],
    from: usize,
    steps: usize,
) -> Vec<Vec<TokenId>> {
    let budget = budget(4, 1);
    let prompt_length = prompt().len().min(history.len());
    (from..from.saturating_add(steps))
        .map(|step| {
            let upto = prompt_length.saturating_add(step).min(history.len());
            let committed = &history[prompt_length..upto];
            let context = SpecContext::new(
                committed.len() as u64,
                &history[..prompt_length],
                committed,
                vocabulary(),
                budget,
            );
            provider
                .propose(&context)
                .expect("a proposal")
                .proposal()
                .tokens()
        })
        .collect()
}

#[test]
fn snapshot_restore_reproduces_proposals() {
    // The pattern `1, 4` occurs several times and is followed by different tokens each time, so
    // which occurrence the provider finds decides what it proposes.
    let history: Vec<TokenId> = prompt()
        .into_iter()
        .chain([1_u32, 4, 1, 4, 1, 4, 1, 4].into_iter().map(TokenId::new))
        .collect();
    const WARMUP: usize = 4;
    const STEPS: usize = 4;

    // What a speculator that is never stopped proposes over the steps after the warm-up. This is
    // the sequence chapter 25 requires a restore to reproduce, and it is taken from a speculator
    // that was never checkpointed, never restored and never interrupted.
    let mut uninterrupted = PromptLookupSpeculator::new(2, 4).expect("a provider");
    proposal_trace(&mut uninterrupted, &history, 0, WARMUP);
    let expected = proposal_trace(&mut uninterrupted, &history, WARMUP, STEPS);
    assert!(
        expected.iter().any(|proposal| !proposal.is_empty()),
        "the trace being compared is empty at every step, so it would compare equal to anything"
    );

    // The snapshot is taken at exactly that point, from a second speculator that ran the same
    // warm-up.
    let mut interrupted = PromptLookupSpeculator::new(2, 4).expect("a provider");
    proposal_trace(&mut interrupted, &history, 0, WARMUP);
    let snapshot = interrupted.checkpoint().expect("a snapshot");

    // A third speculator is driven into a *different* state, then restored from that snapshot. What
    // it proposes next has to be what the un-interrupted one proposed, not merely what another copy
    // of the same snapshot proposes.
    let mut resumed = PromptLookupSpeculator::new(2, 4).expect("a provider");
    proposal_trace(&mut resumed, &history, 0, WARMUP + STEPS);
    resumed.restore(&snapshot).expect("a restore");
    assert_eq!(
        proposal_trace(&mut resumed, &history, WARMUP, STEPS),
        expected,
        "a restored speculator did not propose what the un-interrupted one proposed"
    );

    // And the speculator the snapshot was taken from goes on to propose the same thing, which is
    // what makes the snapshot a picture of that speculator rather than of some third state.
    assert_eq!(
        proposal_trace(&mut interrupted, &history, WARMUP, STEPS),
        expected,
        "the checkpointed speculator diverged from the un-interrupted one without being restored"
    );
}

#[test]
fn snapshot_state_is_load_bearing() {
    // A history where the pattern occurs twice, so the hint decides which occurrence is found and
    // therefore what is proposed.
    let history: Vec<TokenId> = [1_u32, 4, 7, 2, 3, 1, 4, 9, 5, 1, 4]
        .into_iter()
        .map(TokenId::new)
        .collect();
    let budget = budget(4, 1);
    fn context<'a>(
        committed: &'a [TokenId],
        budget: SpeculationBudget,
        vocabulary: VocabularySize,
    ) -> SpecContext<'a> {
        SpecContext::new(committed.len() as u64, &[], committed, vocabulary, budget)
    }
    let vocabulary = vocabulary();

    let mut warmed = PromptLookupSpeculator::new(2, 4).expect("a provider");
    let first = warmed
        .propose(&context(&history, budget, vocabulary))
        .expect("a proposal")
        .proposal()
        .tokens();
    let hint = warmed.hint().expect("a match hint");
    let snapshot = warmed.checkpoint().expect("a snapshot");

    // The same provider with the hint restored proposes what the warmed one proposes next.
    let mut restored = PromptLookupSpeculator::new(2, 4).expect("a provider");
    restored.restore(&snapshot).expect("a restore");
    assert_eq!(restored.hint(), Some(hint));
    assert_eq!(
        restored
            .propose(&context(&history, budget, vocabulary))
            .expect("a proposal")
            .proposal()
            .tokens(),
        warmed
            .propose(&context(&history, budget, vocabulary))
            .expect("a proposal")
            .proposal()
            .tokens()
    );

    // And a provider whose hint was dropped searches from the end instead, which is a different
    // walk over the same history — so the field the snapshot carries is not decoration.
    let mut cold = PromptLookupSpeculator::new(2, 4).expect("a provider");
    assert_eq!(cold.hint(), None);
    let cold_first = cold
        .propose(&context(&history, budget, vocabulary))
        .expect("a proposal")
        .proposal()
        .tokens();
    assert_eq!(
        cold_first, first,
        "the first proposal is hint-free either way"
    );
    assert_ne!(
        cold.hint(),
        None,
        "a successful lookup has to leave a hint behind"
    );
}

#[test]
fn snapshot_version_mismatch_rejected() {
    let mut provider = PromptLookupSpeculator::new(2, 4).expect("a provider");
    let snapshot = provider.checkpoint().expect("a snapshot");
    let stale = SpeculatorSnapshot::at_version(
        SPECULATOR_SNAPSHOT_SCHEMA_VERSION + 1,
        ProviderId::new("prompt-lookup", 1).expect("a legal provider name"),
        snapshot.body().to_vec(),
    );
    assert_eq!(
        provider.restore(&stale),
        Err(SpeculationRefusal::SnapshotVersionMismatch {
            expected: SPECULATOR_SNAPSHOT_SCHEMA_VERSION,
            found: SPECULATOR_SNAPSHOT_SCHEMA_VERSION + 1,
        })
    );
}

#[test]
fn snapshot_of_another_provider_is_rejected() {
    let mut provider = PromptLookupSpeculator::new(2, 4).expect("a provider");
    let foreign = SpeculatorSnapshot::of(
        ProviderId::new("some-other-provider", 1).expect("a legal provider name"),
        vec![0_u8; 25],
    );
    assert!(matches!(
        provider.restore(&foreign),
        Err(SpeculationRefusal::SnapshotProviderMismatch { .. })
    ));
}

/// **A checkpoint carries the position it was taken at, and until 2026-09-05 nothing compared it.**
///
/// The field is in `SpeculationCheckpoint` and is hashed into its digest, so it looked guarded. It
/// was not: a checkpoint taken after four cycles restored without a word into a session standing
/// one cycle in, and every provider then held a state describing a history that session had not
/// lived. That is precisely what the snapshot exists to prevent, so the check is a refusal and not
/// a caller's responsibility.
#[test]
fn a_checkpoint_from_another_position_is_rejected() {
    let (plain, _, _) = plain_sequence(6, false);
    let build = || {
        spec_session(
            mixed_script(&plain),
            3,
            false,
            None,
            VerificationMode::Lossless,
        )
    };

    let mut ahead = build();
    run_session(&mut ahead, &target(), 4);
    let far = ahead.checkpoint().expect("a checkpoint");

    // Same configuration, same fingerprint, same schema version — every other guard is satisfied
    // and only the position differs, which is what makes this test about the position.
    let mut behind = build();
    behind.cycle(&target()).expect("a cycle");
    let here = behind.state().position();
    assert_ne!(here, far.position(), "the two sessions stand together");
    assert_eq!(
        behind.restore(&far),
        Err(SpeculationRefusal::CheckpointPositionMismatch {
            expected: here,
            found: far.position(),
        })
    );

    // And its own checkpoint still restores, so the refusal above is about the position and not
    // about restore having stopped working.
    let own = behind.checkpoint().expect("a checkpoint");
    assert_eq!(behind.restore(&own), Ok(()));
}

/// **What a resume puts back, and what it cannot — both halves pinned.**
///
/// [`DecodeState::resume`] rebuilds the state from a token list, and a token list does not carry
/// where the commit boundaries fell: a run commits in groups and publishes one `StateVersion` and
/// one outbox record per **commit**, not per token. So the version and the outbox's record
/// boundaries do **not** come back, and both belong to the flow anyway — `StepCommit` owns them.
///
/// This test exists because the round that wrote `resume` first claimed it produced the state a run
/// would have reached, and `answer_digest` could not have caught the difference: it flattens the
/// outbox to its tokens, so record boundaries are invisible to it. A caller reading only that digest
/// would have concluded the two states were equal.
#[test]
fn a_resume_reconstructs_what_the_tokens_determine_and_says_so() {
    let policy = || {
        CompositionPolicy::fallback(vec![
            ProviderId::new("prompt-lookup", 1).expect("a legal provider name"),
        ])
        .expect("a legal policy")
    };
    let config = || config_with(VerificationMode::Lossless, policy(), 4, false);
    let registry = || {
        registry_of(vec![Box::new(
            PromptLookupSpeculator::new(2, 4).expect("a prompt-lookup provider"),
        )])
    };

    let mut original =
        SpeculationSession::open(config(), registry(), state(None)).expect("session");
    run_session(&mut original, &target(), 4);
    let committed = original.state().committed().to_vec();

    let resumed = DecodeState::resume(
        state(None),
        &committed,
        &config().rng(),
        original.state().representation_generation(),
    )
    .expect("a resumed state");

    // --- what the tokens determine, and what therefore comes back ---
    assert_eq!(resumed.committed(), original.state().committed());
    assert_eq!(resumed.position(), original.state().position());
    assert_eq!(resumed.history(), original.state().history());
    assert_eq!(resumed.blocks(), original.state().blocks());
    assert_eq!(
        resumed.rng().checkpoint_body(),
        original.state().rng().checkpoint_body(),
        "the generator's slot is a function of the position and nothing else"
    );
    assert_eq!(
        resumed.answer_digest().expect("a digest"),
        original.state().answer_digest().expect("a digest")
    );

    assert_eq!(
        resumed.representation_generation(),
        original.state().representation_generation(),
        "the resume restarted the representation generation, which chapter 17 forbids: a counter \
         that went backwards is one a stale writer could reuse"
    );

    // --- and what does not, stated rather than hidden ---
    assert_ne!(
        resumed.outbox().len(),
        original.state().outbox().len(),
        "if these ever agree, this test has stopped describing the thing it was written for and \
         the doc comment on `DecodeState::resume` has to be re-read"
    );
    assert_eq!(
        resumed.outbox().len(),
        1,
        "a resume appends the whole prefix as one record"
    );
    assert_ne!(
        resumed.version(),
        original.state().version(),
        "the version is published per commit, so a token list cannot put it back"
    );

    // A generation of zero over a committed prefix is refused: a state that committed anything
    // advanced at least once.
    assert!(matches!(
        DecodeState::resume(state(None), &committed, &config().rng(), 0),
        Err(SpeculationRefusal::ForeignSafePoint { .. })
    ));
}

/// **A generation legitimately far below the token count is accepted.**
///
/// [`DecodeState::resume`] carried a guard for a few minutes on 2026-09-05 that refused a
/// representation generation below the **number of tokens** being replayed. The counter does not
/// count tokens: `advance_representation` runs once per **draft** and once per **rollback**, so a
/// run whose speculation commits three tokens a cycle stands at generation four with twelve tokens
/// committed. That guard would have refused exactly the resume it was added to protect, and the
/// test written beside it could not have caught it — its workload commits one token a cycle, so
/// the counter and the token count were equal there.
///
/// This one uses a fully-accepting drafter, where every cycle commits its accepted prefix **and**
/// the bonus token, and asserts the separation before relying on it.
#[test]
fn a_resume_is_accepted_when_the_generation_is_below_the_token_count() {
    let steps = 10;
    let (plain, _, _) = plain_sequence(steps, false);
    let script: Vec<Vec<TokenId>> = (0..plain.len())
        .map(|position| plain[position..].iter().copied().take(3).collect())
        .collect();
    let mut session = spec_session(script, 3, false, None, VerificationMode::Lossless);
    run_session(&mut session, &target(), steps);

    let committed = session.state().committed().to_vec();
    let generation = session.state().representation_generation();
    assert!(
        generation < committed.len() as u64,
        "this workload commits one token a cycle ({generation} vs {}), so it cannot tell a \
         counter of drafts from a counter of tokens",
        committed.len()
    );

    assert!(
        DecodeState::resume(state(None), &committed, &config_rng(), generation).is_ok(),
        "a resume whose generation is below the token count was refused"
    );
}

/// **A genuine resume: a second session that never ran a cycle continues where the first stopped.**
///
/// This replaces a test written earlier the same day that proved nothing. That one drove the second
/// session through the *same cycles* before restoring, so the providers were already in the target
/// state and `restore` was a no-op — a critic gutted `SpeculationSession::restore` to an empty body
/// and the whole suite still passed. Recorded rather than quietly replaced, because a test that
/// cannot fail is worse than no test: it reports coverage that is not there.
///
/// What makes this one real is [`DecodeState::resume`]: the second session is opened **at the first
/// one's position, from its committed tokens, without a target model and without a single cycle**.
/// Its provider therefore has no history hint of its own, and the proposals it makes afterwards can
/// only match the first session's if `restore` actually put the snapshot back.
#[test]
fn a_resumed_session_that_never_ran_a_cycle_proposes_what_the_first_one_would() {
    // The pattern `1, 4` occurs several times followed by different tokens, so which occurrence the
    // provider is holding decides what it proposes — that is what makes the snapshot load-bearing.
    const WARMUP: usize = 4;
    const AFTER: usize = 4;
    let build = || {
        let provider = ProviderId::new("prompt-lookup", 1).expect("a legal provider name");
        let policy = CompositionPolicy::fallback(vec![provider]).expect("a legal policy");
        config_with(VerificationMode::Lossless, policy, 4, false)
    };
    let registry = || {
        registry_of(vec![Box::new(
            PromptLookupSpeculator::new(2, 4).expect("a prompt-lookup provider"),
        )])
    };

    let mut original =
        SpeculationSession::open(build(), registry(), state(None)).expect("a session");
    run_session(&mut original, &target(), WARMUP);
    let checkpoint = original.checkpoint().expect("a checkpoint");
    let committed = original.state().committed().to_vec();
    assert!(!committed.is_empty(), "the warm-up committed nothing");

    // The resume: the state rebuilt from the tokens the flow committed — no cycles, no target.
    let resumed_state = DecodeState::resume(
        state(None),
        &committed,
        &build().rng(),
        original.state().representation_generation(),
    )
    .expect("a resumed state");
    assert_eq!(
        resumed_state.position(),
        original.state().position(),
        "the resume did not reach the position the checkpoint was taken at"
    );
    let mut resumed =
        SpeculationSession::open(build(), registry(), resumed_state).expect("a session");

    // **The provider is demonstrably fresh before the restore, and demonstrably the first one's
    // after it.** Asserted on the checkpoint value rather than on downstream behaviour, because
    // behaviour alone is not enough: this crate's prompt-lookup provider can re-derive its match
    // from the history it is handed, so over a history without a repeated pattern it proposes the
    // same thing warm or cold — which is exactly how the first version of this test came to pass
    // with `restore` gutted to an empty body.
    let cold = resumed.checkpoint().expect("a checkpoint");
    assert_ne!(
        cold.snapshots(),
        checkpoint.snapshots(),
        "the resumed session's providers were already in the first one's state, so this test \
         cannot tell a restore from a no-op"
    );
    assert_eq!(
        resumed.restore(&checkpoint),
        Ok(()),
        "the position check refused a genuine resume"
    );
    assert_eq!(
        resumed.checkpoint().expect("a checkpoint").snapshots(),
        checkpoint.snapshots(),
        "the restore did not put the first session's provider state back"
    );

    // And now the two run on and must agree token for token.
    run_session(&mut original, &target(), AFTER);
    run_session(&mut resumed, &target(), AFTER);
    assert_eq!(
        resumed.state().committed(),
        original.state().committed(),
        "the resumed session did not continue as the first one would"
    );
    assert_eq!(
        resumed.state().answer_digest().expect("a digest"),
        original.state().answer_digest().expect("a digest")
    );
}

/// **A registry restores every provider, each from its own snapshot.**
///
/// Every `registry_of` in this file until 2026-09-05 held **one** provider, so the whole of
/// `SpeculatorRegistry::restore` — the indexing, the per-provider `admit`, the length check — was
/// covered only by "it does something" against "it does nothing". A critic measured the hole with
/// two mutations that changed nothing else and passed the whole suite: `.take(1)`, which restores
/// only the first provider, and `snapshots.get(0)`, which hands every provider the first one's
/// state. Both are the class of defect that puts a request's speculation into another request's
/// history.
#[test]
fn a_registry_restores_every_provider_from_its_own_snapshot() {
    let alpha = ProviderId::new("alpha", 1).expect("a legal provider name");
    let beta = ProviderId::new("beta", 1).expect("a legal provider name");
    let policy = CompositionPolicy::parallel(vec![alpha, beta]).expect("a legal policy");

    // Two providers whose states diverge: each is driven a different number of times, so their
    // snapshots differ and a restore that confuses them is visible.
    let build = || {
        registry_of(vec![
            Box::new(ScriptedSpeculator::new("alpha", vec![vec![TokenId::new(1)]; 8]).expect("a")),
            Box::new(ScriptedSpeculator::new("beta", vec![vec![TokenId::new(2)]; 8]).expect("b")),
        ])
    };
    let vocabulary = vocabulary();
    let budget = budget(1, 2);
    let history: Vec<TokenId> = prompt();

    let mut warmed = build();
    for position in 0..3_u64 {
        let context = SpecContext::new(position, &[], &history, vocabulary, budget);
        warmed.propose(&policy, &context).expect("a proposal");
    }
    let snapshots = warmed.checkpoint().expect("snapshots");
    assert_eq!(snapshots.len(), 2, "the registry checkpointed one provider");
    assert_ne!(
        snapshots[0].digest().expect("a digest"),
        snapshots[1].digest().expect("a digest"),
        "the two providers are indistinguishable, so this test cannot see a confusion"
    );

    let mut cold = build();
    let before = cold.checkpoint().expect("snapshots");
    assert_ne!(before, snapshots, "the cold registry is already warm");

    cold.restore(&snapshots).expect("a restore");
    assert_eq!(
        cold.checkpoint().expect("snapshots"),
        snapshots,
        "the registry did not put every provider back from its own snapshot"
    );

    // A set of the wrong size is refused rather than partially applied — **both** wrong sizes. The
    // short one was covered; the long one was not, and the registry's own length check is the only
    // thing that refuses it, because indexing a longer set never runs off the end.
    assert!(cold.restore(&snapshots[..1]).is_err());
    let mut too_many = snapshots.clone();
    too_many.push(snapshots[0].clone());
    assert!(
        cold.restore(&too_many).is_err(),
        "a snapshot set longer than the registry was accepted, so the length check is doing nothing"
    );

    // **The registry's own `admit` is what refuses a set from a different registry**, and it is
    // tested against a provider that does **not** check — because every shipped one does, so
    // removing the registry's check changed no test at all until `LaxSpeculator` existed. The
    // registry's promise is that a foreign set is refused *whole*, and that promise may not rest on
    // providers somebody else wrote.
    let mut lax = registry_of(vec![
        Box::new(LaxSpeculator::new("alpha", vec![vec![TokenId::new(1)]; 8]).expect("a")),
        Box::new(LaxSpeculator::new("beta", vec![vec![TokenId::new(2)]; 8]).expect("b")),
    ]);
    let crossed = vec![snapshots[1].clone(), snapshots[0].clone()];
    assert!(
        lax.restore(&crossed).is_err(),
        "a snapshot set whose entries belong to the other provider was accepted, and the providers \
         underneath do not check — so nothing checked"
    );
    // The same registry takes its own set, so the refusal above is about the crossing.
    let own = lax.checkpoint().expect("snapshots");
    assert!(lax.restore(&own).is_ok());
}

/// **A snapshot restores a provider's state, never its configuration.**
///
/// `ProviderId` is a name and a version, so two `prompt-lookup@1` built with different pattern
/// lengths are indistinguishable to `SpeculatorSnapshot::admit`. Until 2026-09-05 `restore` wrote
/// the snapshot's pattern length straight into the provider, so a snapshot from a differently
/// configured peer silently changed what this provider proposes — fail-closed in the letter, open
/// in the fact.
#[test]
fn a_snapshot_may_not_reconfigure_the_provider_it_restores() {
    let mut wide = PromptLookupSpeculator::new(4, 4).expect("a provider");
    let narrow = PromptLookupSpeculator::new(2, 4).expect("a provider");
    let foreign = narrow.checkpoint().expect("a snapshot");

    // The name and the version match, so `admit` passes and the refusal has to come from the body.
    assert_eq!(
        foreign.provider(),
        wide.checkpoint().expect("own").provider()
    );
    assert!(matches!(
        wide.restore(&foreign),
        Err(SpeculationRefusal::MalformedSnapshot { .. })
    ));

    // Its own snapshot still restores.
    let own = wide.checkpoint().expect("a snapshot");
    assert_eq!(wide.restore(&own), Ok(()));
}

#[test]
fn a_session_checkpoint_of_the_wrong_version_or_fingerprint_is_rejected() {
    let (plain, _, _) = plain_sequence(4, false);
    let mut session = spec_session(
        mixed_script(&plain),
        3,
        false,
        None,
        VerificationMode::Lossless,
    );
    session.cycle(&target()).expect("a cycle");
    let checkpoint = session.checkpoint().expect("a checkpoint");
    assert_eq!(session.restore(&checkpoint), Ok(()));

    let mut lossy = spec_session(
        mixed_script(&plain),
        3,
        false,
        None,
        VerificationMode::lossy(LossyProfile::TopKAgreement { k: 2 }),
    );
    assert_eq!(
        lossy.restore(&checkpoint),
        Err(SpeculationRefusal::FingerprintMismatch),
        "a lossless prefix must not resume under a lossy configuration"
    );
}

#[test]
fn speculation_checkpoint_fills_the_decode_payload() {
    let (plain, _, _) = plain_sequence(4, true);
    let mut session = spec_session(
        mixed_script(&plain),
        3,
        true,
        None,
        VerificationMode::Lossless,
    );
    let outcome = session.cycle(&target()).expect("a cycle");
    let detokenizer = Checkpoint::new(
        CheckpointKind::Detokenizer,
        session
            .state()
            .logical_digest()
            .expect("a digest for the stand-in detokenizer checkpoint"),
    );
    let payload = session
        .decode_payload(outcome.committed().to_vec(), detokenizer)
        .expect("this crate's checkpoints")
        .expect("a legal decode payload");
    assert_eq!(payload.accepted_tokens(), outcome.committed());
    assert_eq!(payload.speculation().kind(), CheckpointKind::Speculation);
    assert_eq!(payload.rng().kind(), CheckpointKind::Rng);
    assert_eq!(payload.constraints().kind(), CheckpointKind::Constraint);
}

// -------------------------------------------------------------------------------------------
// Acceptance criterion: unknown variants are errors
// -------------------------------------------------------------------------------------------

#[test]
fn unknown_verification_mode_is_error() {
    assert_eq!(
        VerificationMode::parse("lossless"),
        Ok(VerificationMode::Lossless)
    );
    for spelling in ["", "Lossless", "lossy", "fast", "approximate", "default"] {
        assert_eq!(
            VerificationMode::parse(spelling),
            Err(SpeculationRefusal::UnknownVerificationMode {
                spelling: spelling.to_owned(),
            }),
            "`{spelling}` must not parse to a mode"
        );
    }
}

#[test]
fn unknown_rejection_reason_is_error() {
    for reason in [
        RejectionReason::ConstraintDenied,
        RejectionReason::TargetDisagreed,
        RejectionReason::LossyThresholdNotReached,
    ] {
        assert_eq!(RejectionReason::parse(reason.as_str()), Ok(reason));
    }
    assert_eq!(
        RejectionReason::parse("other"),
        Err(SpeculationRefusal::UnknownRejectionReason {
            spelling: "other".to_owned(),
        })
    );
}

#[test]
fn unknown_lossy_profile_is_error() {
    assert_eq!(
        LossyProfile::parse("top-k-agreement", 3.0),
        Ok(LossyProfile::TopKAgreement { k: 3 })
    );
    assert!(matches!(
        LossyProfile::parse("probability-ratio", 0.5),
        Ok(LossyProfile::ProbabilityRatio { .. })
    ));
    assert_eq!(
        LossyProfile::parse("whatever", 1.0),
        Err(SpeculationRefusal::UnknownLossyProfile {
            spelling: "whatever".to_owned(),
        })
    );
    // A parameter outside the profile's domain is refused rather than clamped.
    assert!(LossyProfile::parse("probability-ratio", 0.0).is_err());
    assert!(LossyProfile::parse("probability-ratio", 1.5).is_err());
    assert!(LossyProfile::parse("top-k-agreement", 0.0).is_err());
}

#[test]
fn unknown_provider_is_error() {
    let registry = registry_of(vec![Box::new(
        PromptLookupSpeculator::new(2, 4).expect("a provider"),
    )]);
    let policy = CompositionPolicy::fallback(vec![
        ProviderId::new("eagle-like", 1).expect("a legal provider name"),
    ])
    .expect("a legal policy");
    assert_eq!(
        registry.admit(&policy),
        Err(SpeculationRefusal::UnknownProvider {
            provider: "eagle-like@1".to_owned(),
        })
    );
    let config = config_with(VerificationMode::Lossless, policy, 4, false);
    assert!(matches!(
        SpeculationSession::open(config, registry, state(None)),
        Err(SpeculationRefusal::UnknownProvider { .. })
    ));
}

#[test]
fn a_provider_cannot_be_registered_twice() {
    let mut registry = SpeculatorRegistry::new();
    registry
        .register(Box::new(
            PromptLookupSpeculator::new(2, 4).expect("a provider"),
        ))
        .expect("the first registration");
    assert_eq!(
        registry.register(Box::new(
            PromptLookupSpeculator::new(3, 2).expect("a provider")
        )),
        Err(SpeculationRefusal::DuplicateProvider {
            provider: "prompt-lookup@1".to_owned(),
        })
    );
}

// -------------------------------------------------------------------------------------------
// Acceptance criterion: the budget bounds an untrusted configuration
// -------------------------------------------------------------------------------------------

#[test]
fn speculation_budget_is_bounded() {
    assert_eq!(
        SpeculationBudget::declare(crate::MAX_PROPOSAL_LENGTH + 1, 1, 1024),
        Err(SpeculationRefusal::ProposalTooLong {
            requested: crate::MAX_PROPOSAL_LENGTH + 1,
            limit: crate::MAX_PROPOSAL_LENGTH,
        })
    );
    assert_eq!(
        SpeculationBudget::declare(2, crate::MAX_PARALLEL_PROVIDERS + 1, 1024),
        Err(SpeculationRefusal::TooManyProviders {
            requested: crate::MAX_PARALLEL_PROVIDERS + 1,
            limit: crate::MAX_PARALLEL_PROVIDERS,
        })
    );
    assert_eq!(
        SpeculationBudget::declare(2, 1, crate::MAX_SPECULATION_MEMORY_BYTES + 1),
        Err(SpeculationRefusal::MemoryBudgetTooLarge {
            requested: crate::MAX_SPECULATION_MEMORY_BYTES + 1,
            limit: crate::MAX_SPECULATION_MEMORY_BYTES,
        })
    );
    assert!(SpeculationBudget::declare(0, 1, 1024).is_err());
    assert!(SpeculationBudget::declare(2, 0, 1024).is_err());
    assert!(SpeculationBudget::declare(2, 1, 0).is_err());

    // A provider declaring more than the ceiling is refused where it declares it, not where its
    // proposal is allocated.
    assert!(
        SpeculatorCapabilities::declare(
            ProviderId::new("greedy", 1).expect("a legal provider name"),
            crate::MAX_PROPOSAL_LENGTH + 1,
            0,
            0,
            false,
        )
        .is_err()
    );

    // A proposal past the budget is refused before it becomes a proposal.
    let over: Vec<ProposedToken> = (0..3)
        .map(|index| {
            ProposedToken::new(
                TokenId::new(index),
                ProviderId::new("greedy", 1).expect("a legal provider name"),
            )
        })
        .collect();
    assert_eq!(
        Proposal::new(0, over, vocabulary(), &budget(2, 1)),
        Err(SpeculationRefusal::ProposalTooLong {
            requested: 3,
            limit: 2,
        })
    );

    // And a proposal outside the vocabulary is refused before anything indexes with it.
    assert_eq!(
        Proposal::new(
            0,
            vec![ProposedToken::new(
                TokenId::new(VOCAB + 5),
                ProviderId::new("greedy", 1).expect("a legal provider name"),
            )],
            vocabulary(),
            &budget(2, 1),
        ),
        Err(SpeculationRefusal::ProposalOutsideVocabulary {
            token: VOCAB + 5,
            vocabulary: VOCAB,
        })
    );

    // A policy with more providers than the budget is refused when the configuration is built.
    let many: Vec<ProviderId> = (0..crate::MAX_PARALLEL_PROVIDERS)
        .map(|index| {
            ProviderId::new(&format!("provider-{index}"), 1).expect("a legal provider name")
        })
        .collect();
    let policy = CompositionPolicy::parallel(many).expect("a legal policy");
    assert!(matches!(
        SpeculationConfig::new(
            VerificationMode::Lossless,
            policy,
            budget(2, 1),
            SpeculationRngPolicy::of(0, 1).expect("a legal stride"),
            pipeline(false),
            vocabulary(),
        ),
        Err(SpeculationRefusal::TooManyProviders { .. })
    ));
}

// -------------------------------------------------------------------------------------------
// Composition and attribution
// -------------------------------------------------------------------------------------------

fn scripted(name: &str, tokens: Vec<u32>) -> Box<dyn Speculator> {
    let script = vec![tokens.into_iter().map(TokenId::new).collect::<Vec<_>>()];
    Box::new(ScriptedSpeculator::new(name, script).expect("a scripted provider"))
}

fn propose_under(
    policy: CompositionPolicy,
    entries: Vec<Box<dyn Speculator>>,
) -> Vec<(u32, String)> {
    let mut registry = registry_of(entries);
    let budget = budget(4, policy.providers().len());
    let context = SpecContext::new(0, &[], &[], vocabulary(), budget);
    registry
        .propose(&policy, &context)
        .expect("a composed proposal")
        .into_ticket()
        .into_proposal()
        .entries()
        .iter()
        .map(|entry| (entry.token().get(), entry.provider().to_string()))
        .collect()
}

#[test]
fn composition_policies_attribute_every_accepted_token() {
    let alpha = ProviderId::new("alpha", 1).expect("a legal provider name");
    let beta = ProviderId::new("beta", 1).expect("a legal provider name");

    // Fallback: the first provider with anything to offer supplies the whole proposal.
    assert_eq!(
        propose_under(
            CompositionPolicy::fallback(vec![alpha.clone(), beta.clone()]).expect("a policy"),
            vec![scripted("alpha", vec![]), scripted("beta", vec![5, 6])],
        ),
        vec![(5, "beta@1".to_owned()), (6, "beta@1".to_owned())]
    );

    // Parallel: the longest proposal wins.
    assert_eq!(
        propose_under(
            CompositionPolicy::parallel(vec![alpha.clone(), beta.clone()]).expect("a policy"),
            vec![scripted("alpha", vec![1]), scripted("beta", vec![5, 6, 7])],
        ),
        vec![
            (5, "beta@1".to_owned()),
            (6, "beta@1".to_owned()),
            (7, "beta@1".to_owned()),
        ]
    );

    // **The tie, which is the case the doc comment settles and nothing tested.**
    // `CompositionPolicy::Parallel` says "ties going to the earlier provider in the list", and the
    // implementation was `max_by_key`, which returns the *last* maximum — so on equal lengths the
    // later provider supplied the tokens. The order of providers enters the execution fingerprint,
    // so this was the fingerprint declaring one provider and the run attributing to another.
    assert_eq!(
        propose_under(
            CompositionPolicy::parallel(vec![alpha.clone(), beta.clone()]).expect("a policy"),
            vec![scripted("alpha", vec![1, 2]), scripted("beta", vec![5, 6])],
        ),
        vec![(1, "alpha@1".to_owned()), (2, "alpha@1".to_owned())],
        "a tie went to the later provider"
    );
    // And the same tie with the list written the other way round, so the assertion above is about
    // the list order and not about the name `alpha`.
    assert_eq!(
        propose_under(
            CompositionPolicy::parallel(vec![beta.clone(), alpha.clone()]).expect("a policy"),
            vec![scripted("alpha", vec![1, 2]), scripted("beta", vec![5, 6])],
        ),
        vec![(5, "beta@1".to_owned()), (6, "beta@1".to_owned())],
        "a tie did not follow the list order"
    );

    // Merge: offset by offset, and the attribution survives the merge.
    assert_eq!(
        propose_under(
            CompositionPolicy::merge(vec![alpha.clone(), beta.clone()]).expect("a policy"),
            vec![scripted("alpha", vec![1]), scripted("beta", vec![5, 6, 7])],
        ),
        vec![
            (1, "alpha@1".to_owned()),
            (6, "beta@1".to_owned()),
            (7, "beta@1".to_owned()),
        ]
    );

    // A policy naming one provider twice is refused: which of the two supplied a token would have
    // no answer.
    assert!(matches!(
        CompositionPolicy::merge(vec![alpha.clone(), alpha]),
        Err(SpeculationRefusal::DuplicateProvider { .. })
    ));
    assert_eq!(
        CompositionPolicy::fallback(Vec::new()),
        Err(SpeculationRefusal::EmptyComposition)
    );
}

#[test]
fn the_accepted_token_names_the_provider_that_supplied_it() {
    let (plain, _, _) = plain_sequence(6, false);
    let mut session = spec_session(
        mixed_script(&plain),
        3,
        false,
        None,
        VerificationMode::Lossless,
    );
    let outcomes = run_session(&mut session, &target(), 6);
    let attributed: Vec<String> = outcomes
        .iter()
        .filter_map(CycleOutcome::verification)
        .flat_map(|verification| verification.accepted().iter())
        .map(|accepted| accepted.provider().to_string())
        .collect();
    assert!(!attributed.is_empty());
    assert!(attributed.iter().all(|provider| provider == "scripted@1"));
}

// -------------------------------------------------------------------------------------------
// What the scheduler reads
// -------------------------------------------------------------------------------------------

#[test]
fn the_scheduler_reads_five_quantities_under_the_inventory_names() {
    use tenta_telemetry::metrics::MetricKind;

    let (plain, _, _) = plain_sequence(9, false);
    let mut session = spec_session(
        mixed_script(&plain),
        3,
        false,
        None,
        VerificationMode::Lossless,
    );
    run_session(&mut session, &target(), 9);

    let metrics = session.metrics();
    assert!(metrics.cycles() > 0);
    assert!(metrics.proposed() > 0);
    assert!(metrics.accepted() > 0);
    assert!(metrics.acceptance_rate() > 0.0 && metrics.acceptance_rate() <= 1.0);
    assert!(
        metrics.draft_cost_nanos() > 0,
        "a draft that cost nothing was not measured"
    );
    assert!(
        metrics.verify_cost_nanos() > 0,
        "a verify that cost nothing was not measured"
    );
    assert_eq!(metrics.memory_bytes(), 1024);
    assert!((metrics.device_sharing() - 1.0).abs() < f64::EPSILON);

    let names: Vec<MetricKind> = metrics
        .readings()
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    assert_eq!(
        names,
        vec![
            MetricKind::SpeculationAcceptanceRate,
            MetricKind::SpeculationDraftCost,
            MetricKind::SpeculationVerifyCost,
            MetricKind::MemoryPerRequest,
            MetricKind::ContentionDomainContention,
        ]
    );
}

#[test]
fn the_acceptance_rate_is_reduced_the_way_adr_0003_requires() {
    let steps = 9;
    let (plain, _, _) = plain_sequence(steps, false);
    let script = mixed_script(&plain);

    // One declared warm-up whose result is not counted, then ten counted trials.
    let warmup = DeclaredWarmup::of(1);
    let mut rates = Vec::new();
    for trial in 0..(warmup.get() as usize + 10) {
        let mut session = spec_session(script.clone(), 3, false, None, VerificationMode::Lossless);
        run_session(&mut session, &target(), steps);
        if trial >= warmup.get() as usize {
            rates.push(session.metrics().acceptance_rate());
        }
    }
    assert_eq!(rates.len(), 10);

    let statistic = AcceptanceStatistic::over(warmup, rates).expect("a reduction");
    let provenance = statistic.statistics().provenance();
    assert_eq!(provenance.counted(), 10);
    assert_eq!(provenance.discarded_after_the_fact(), 0);
    assert_eq!(statistic.statistics().interval().degrees_of_freedom(), 9);
    assert!(statistic.meets_adr_0003());
    // The session is a pure function of its inputs, so the ten trials agree exactly and the
    // interval is zero-width. That is a fact about this workload, not a property of speculation.
    assert!(statistic.statistics().sample_deviation().abs() < f64::EPSILON);
}

#[test]
fn a_fully_accepted_proposal_is_paid_with_a_bonus_token() {
    let steps = 10;
    let (plain, _, _) = plain_sequence(steps, false);
    let script: Vec<Vec<TokenId>> = (0..plain.len())
        .map(|position| plain[position..].iter().copied().take(3).collect())
        .collect();
    let mut session = spec_session(script, 3, false, None, VerificationMode::Lossless);
    let outcomes = run_session(&mut session, &target(), steps);

    for outcome in &outcomes {
        let verification = outcome.verification().expect("a verification");
        if verification.outcome() != VerificationOutcome::Exhausted {
            continue;
        }
        assert_eq!(
            outcome.committed().len(),
            verification.accepted().len() + 1,
            "a fully accepted proposal committed no bonus token"
        );
    }
    let exhausted = outcomes
        .iter()
        .filter_map(CycleOutcome::verification)
        .filter(|verification| verification.outcome() == VerificationOutcome::Exhausted)
        .count();
    assert!(exhausted > 0, "no proposal was accepted whole");

    // **The counterpart of the assertion in `a_rejected_proposal_leaves_no_trace`.** Every cycle
    // here is exhausted, so no cycle is a correction — while `cycles()` is not zero. Before
    // 2026-09-05 `corrections` was the literal `1` per cycle and this assertion could not have
    // been written; together the two pin the quantity from both sides, and no definition that is
    // not "the target substituted its own token" survives both.
    assert!(session.metrics().cycles() > 0, "no cycle ran");
    assert_eq!(
        session.metrics().corrections(),
        0,
        "a proposal the target accepted whole was counted as a correction"
    );

    let reached = session.state().position() as usize;
    let (plain, digest, _) = plain_sequence(reached, false);
    assert_eq!(session.state().committed(), plain.as_slice());
    assert_eq!(session.state().answer_digest().expect("a digest"), digest);
}

#[test]
fn committable_is_the_only_definition_of_the_commit_token_list() {
    // The two used to be written separately: `Verification::committable` had no bonus-token branch
    // and the session built its own list. A consumer following the doc comment would have committed
    // one token fewer than the state advanced by on every fully accepted proposal, which is a
    // different answer from the non-speculative path. This walks both outcomes and asserts the two
    // now agree because there is only one of them.
    let steps = 6;
    let (plain, _, _) = plain_sequence(steps + 12, false);

    // Every proposal accepted whole.
    let script: Vec<Vec<TokenId>> = (0..plain.len())
        .map(|position| plain[position..].iter().copied().take(3).collect())
        .collect();
    let mut session = spec_session(script, 3, false, None, VerificationMode::Lossless);
    let mut exhausted = 0_usize;
    let mut cursor = 0_usize;
    for outcome in run_session(&mut session, &target(), steps) {
        let verification = outcome.verification().expect("a verification");
        assert_eq!(verification.outcome(), VerificationOutcome::Exhausted);
        exhausted += 1;
        // The expected list is read off the non-speculative sequence, not off the session — so a
        // list one token short is a failure here rather than a comparison of a thing with itself.
        let accepted = verification.accepted().len();
        let bonus = plain[cursor + accepted];
        let expected = plain[cursor..=cursor + accepted].to_vec();
        cursor += accepted + 1;
        let committed = outcome.committed().to_vec();
        assert_eq!(
            committed, expected,
            "the session committed the wrong tokens"
        );
        assert_eq!(
            verification.committable(Some(bonus)).expect("a token list"),
            expected,
            "the session committed a list `committable` does not produce"
        );
        // Without it there is no list at all, rather than a list one token short — which is the
        // shape the two definitions used to differ by.
        assert_eq!(
            verification.committable(None),
            Err(SpeculationRefusal::BonusTokenDoesNotMatchOutcome {
                outcome: "a fully accepted",
                offered: false,
            })
        );
    }
    assert!(exhausted > 0, "no proposal was accepted whole");

    // Every proposal rejected at its first offset.
    let script: Vec<Vec<TokenId>> = (0..plain.len())
        .map(|position| vec![TokenId::new((plain[position].get() + 1) % VOCAB)])
        .collect();
    let mut session = spec_session(script, 3, false, None, VerificationMode::Lossless);
    let mut rejected = 0_usize;
    for (cursor, outcome) in run_session(&mut session, &target(), steps)
        .into_iter()
        .enumerate()
    {
        let verification = outcome.verification().expect("a verification");
        assert!(matches!(
            verification.outcome(),
            VerificationOutcome::Rejected { .. }
        ));
        rejected += 1;
        // Nothing was accepted, so the whole list is the target's own correction — again read off
        // the non-speculative sequence rather than off the session. One rejected proposal commits
        // one token, so the cycle index is the position.
        let expected = vec![plain[cursor]];
        let committed = outcome.committed().to_vec();
        assert_eq!(
            committed, expected,
            "the session committed the wrong tokens"
        );
        assert_eq!(
            verification.committable(None).expect("a token list"),
            expected,
            "the session committed a list `committable` does not produce"
        );
        // A rejection already carries the target's own token; a bonus on top of it would be a
        // second definition of the same list.
        assert_eq!(
            verification.committable(Some(TokenId::new(1))),
            Err(SpeculationRefusal::BonusTokenDoesNotMatchOutcome {
                outcome: "a rejected",
                offered: true,
            })
        );
    }
    assert!(rejected > 0, "no proposal was rejected");

    // An interrupted verification decided nothing, so it commits nothing — the same refusal the
    // session raises rather than a second rule.
    let script: Vec<Vec<TokenId>> = (0..plain.len())
        .map(|position| plain[position..].iter().copied().take(3).collect())
        .collect();
    let mut session = spec_session(script, 3, false, None, VerificationMode::Lossless);
    let interrupted = session
        .cycle_interrupted_after(&target(), Some(SpeculationPhase::PartialAcceptance))
        .expect("an interrupted cycle");
    let verification = interrupted.verification().expect("a verification");
    assert!(matches!(
        verification.outcome(),
        VerificationOutcome::Interrupted { .. }
    ));
    for bonus in [None, Some(TokenId::new(1))] {
        assert_eq!(
            verification.committable(bonus),
            Err(SpeculationRefusal::CommitWithoutVerification {
                phase: SpeculationPhase::PartialAcceptance,
            })
        );
    }
}

#[test]
fn a_provider_with_nothing_to_offer_still_advances_the_step() {
    let steps = 5;
    let mut session = spec_session(Vec::new(), 3, false, None, VerificationMode::Lossless);
    let outcomes = run_session(&mut session, &target(), steps);

    assert_eq!(outcomes.len(), steps);
    for outcome in &outcomes {
        assert_eq!(outcome.proposed(), 0);
        assert_eq!(outcome.committed().len(), 1);
    }
    assert_eq!(session.metrics().acceptance_rate(), 0.0);

    let (plain, digest, blocks) = plain_sequence(steps, false);
    assert_eq!(session.state().committed(), plain.as_slice());
    assert_eq!(session.state().answer_digest().expect("a digest"), digest);
    assert_eq!(session.state().blocks(), blocks.as_slice());
}

// -------------------------------------------------------------------------------------------
// `ADR-0006`: `Lossless` is realisation equality, and the acceptance rate says so
// -------------------------------------------------------------------------------------------

/// Five generator roots. One is not a property: with a single seed, "the two paths agree" is also
/// what a rule that merely preserved the target's *law* would produce whenever it happened to draw
/// the same tokens, and it is what a degenerate selection that ignored the generator entirely would
/// produce always.
const REALISATION_SEEDS: [u64; 5] = [
    SEED,
    0x0000_0000_0000_0001,
    0x9e37_79b9_7f4a_7c15,
    0xdead_beef_cafe_f00d,
    0xffff_ffff_ffff_fffe,
];

#[test]
fn lossless_is_realisation_equality_across_seeds() {
    let steps = 12;
    let mut answers: Vec<Vec<u32>> = Vec::new();
    let mut accepted_total = 0_usize;
    let mut rejected_total = 0_usize;

    for seed in REALISATION_SEEDS {
        let (plain, _, _) = plain_sequence_seeded(seed, steps, false);
        let script = mixed_script(&plain);
        let mut session =
            spec_session_seeded(seed, script, 4, false, None, VerificationMode::Lossless);
        let outcomes = run_session(&mut session, &target(), steps);

        let reached = session.state().position() as usize;
        let (plain, plain_digest, plain_blocks) = plain_sequence_seeded(seed, reached, false);

        // The property `ADR-0006` decided: the *same realisation*, token for token, not another
        // sample from the same law.
        assert_eq!(
            session.state().committed(),
            plain.as_slice(),
            "seed {seed:#018x}: speculation changed the answer at position {:?}",
            session
                .state()
                .committed()
                .iter()
                .zip(&plain)
                .position(|(left, right)| left != right)
        );
        assert_eq!(
            session.state().answer_digest().expect("a digest"),
            plain_digest,
            "seed {seed:#018x}: the answer behind the same tokens differs"
        );
        assert_eq!(
            session.state().blocks(),
            plain_blocks.as_slice(),
            "seed {seed:#018x}: a draft block survived a commit"
        );

        accepted_total += outcomes
            .iter()
            .filter_map(CycleOutcome::verification)
            .map(|verification| verification.accepted().len())
            .sum::<usize>();
        rejected_total += outcomes
            .iter()
            .filter_map(CycleOutcome::verification)
            .filter(|verification| {
                matches!(verification.outcome(), VerificationOutcome::Rejected { .. })
            })
            .count();
        answers.push(raw(&plain[..steps]));
    }

    assert!(accepted_total > 0, "no proposal was ever accepted");
    assert!(rejected_total > 0, "no proposal was ever rejected");

    // Non-vacuity, and the whole reason the seeds are plural. If the selection did not depend on
    // the generator, every seed would give one answer and "the paths agree" would be a statement
    // about determinism rather than about realisation. It has to be possible for the answer to
    // move, or the equality above proves nothing about *which* sample was committed.
    let distinct: std::collections::BTreeSet<&Vec<u32>> = answers.iter().collect();
    assert!(
        distinct.len() >= 2,
        "the answer does not depend on the seed, so realisation equality is vacuous here: {answers:?}"
    );

    // And the equality is tied to *this* seed, not to the target alone: the speculative answer for
    // one seed is not the plain answer for another.
    let first = &answers[0];
    assert!(
        answers[1..].iter().any(|other| other != first),
        "every seed produced the same answer"
    );
}

#[test]
fn the_acceptance_rate_counts_realisation_agreement_not_rejection_sampling() {
    let steps = 12;
    let (plain, _, _) = plain_sequence(steps, false);
    let script = mixed_script(&plain);
    let mut session = spec_session(script.clone(), 4, false, None, VerificationMode::Lossless);
    let outcomes = run_session(&mut session, &target(), steps);
    let reached = session.state().position() as usize;

    // An independent recomputation of what the metric should carry, taken from the *plain* path
    // rather than from the verifier. The target's realised token at position `p` is `plain[p]`, so
    // realisation agreement over the proposal that started at `p` is the length of the common
    // prefix of `script[p]` and `plain[p..]` — verification stops at the first disagreement — and
    // the step then advances by that prefix plus one token of the target's own, whether that token
    // is the correction of a rejection or the bonus of a full acceptance.
    let (plain, _, _) = plain_sequence(reached + 4, false);
    let mut expected_accepted = 0_usize;
    let mut expected_proposed = 0_usize;
    let mut position = 0_usize;
    for _ in &outcomes {
        let proposal = script.get(position).cloned().unwrap_or_default();
        expected_proposed += proposal.len();
        let agreed = proposal
            .iter()
            .zip(&plain[position..])
            .take_while(|(proposed, realised)| proposed == realised)
            .count();
        expected_accepted += agreed;
        position += agreed + 1;
    }
    assert_eq!(
        position, reached,
        "the recomputation walked a different path"
    );

    let metrics = session.metrics();
    assert_eq!(
        metrics.proposed(),
        expected_proposed as u64,
        "the denominator is not the drafted block"
    );
    assert_eq!(
        metrics.accepted(),
        expected_accepted as u64,
        "the numerator is not the count of drafted tokens that named the target's own draw"
    );
    let expected_rate = expected_accepted as f64 / expected_proposed as f64;
    assert!(
        (metrics.acceptance_rate() - expected_rate).abs() < f64::EPSILON,
        "reported {} against a realisation-agreement rate of {expected_rate}",
        metrics.acceptance_rate()
    );

    // Neither zero nor one, so the equality above is an agreement about a mixed run and not about a
    // run in which everything or nothing was accepted.
    assert!(
        metrics.acceptance_rate() > 0.0 && metrics.acceptance_rate() < 1.0,
        "a degenerate rate proves nothing: {}",
        metrics.acceptance_rate()
    );
}

/// A second, independent set of reference weights, used as a *draft* over the same vocabulary.
///
/// It is a fixture, not a draft model anybody would train: what it supplies is a genuine second
/// distribution `q` over the same twenty-four tokens, which is the one thing the deterministic
/// providers in this crate cannot supply.
const DRAFT_WEIGHT_SEED: u64 = 0x0bad_c0de_1234_5678;

/// How many positions the divergence measurement walks.
const DIVERGENCE_POSITIONS: usize = 24;

/// The recorded measurement. See `evidence/TF-P02-021/acceptance-rate-divergence.md`.
const DIVERGENCE_MEAN_REJECTION: f64 = 0.495_573_5;
const DIVERGENCE_MEAN_REALISATION: f64 = 0.166_620_9;

#[test]
fn realisation_agreement_and_rejection_sampling_acceptance_diverge() {
    use crate::mask::draw_at;

    let config = config_with(
        VerificationMode::Lossless,
        CompositionPolicy::fallback(vec![
            ProviderId::new("scripted", 1).expect("a legal provider name"),
        ])
        .expect("a legal policy"),
        4,
        false,
    );
    let target = target();
    let draft = ReferenceTarget::new(vocabulary(), DRAFT_WEIGHT_SEED);

    let mut walk = state(None);
    let mut rejection = Vec::with_capacity(DIVERGENCE_POSITIONS);
    let mut realisation = Vec::with_capacity(DIVERGENCE_POSITIONS);

    for _ in 0..DIVERGENCE_POSITIONS {
        let position = walk.position();
        let history = walk.history();
        let generation = walk.generation_state().clone();

        let mut target_logits = target.logits(&history).expect("the target's logits");
        let mut target_rng = walk.rng();
        let target_draw = draw_at(
            &config,
            position,
            &mut target_logits,
            &history,
            &mut target_rng,
            None,
            &generation,
        )
        .expect("the target's draw");

        let mut draft_logits = draft.logits(&history).expect("the draft's logits");
        let mut draft_rng = walk.rng();
        let draft_draw = draw_at(
            &config,
            position,
            &mut draft_logits,
            &history,
            &mut draft_rng,
            None,
            &generation,
        )
        .expect("the draft's draw");

        let p: std::collections::BTreeMap<u32, f64> = target_draw
            .draw()
            .ranked()
            .iter()
            .map(|(token, probability)| (token.get(), *probability))
            .collect();
        let q: std::collections::BTreeMap<u32, f64> = draft_draw
            .draw()
            .ranked()
            .iter()
            .map(|(token, probability)| (token.get(), *probability))
            .collect();
        let at = |table: &std::collections::BTreeMap<u32, f64>, token: &u32| {
            table.get(token).copied().unwrap_or(0.0)
        };

        // Rejection sampling accepts an offset with probability `min(1, p/q)` under a draft that
        // drew from `q`, whose expectation is `sum_x min(p(x), q(x))` — one minus the total
        // variation distance between the two distributions.
        rejection.push(p.iter().map(|(token, prob)| prob.min(at(&q, token))).sum());
        // This engine accepts an offset when the draft's token *is* the target's own seeded draw,
        // whose probability over both draws is `sum_x p(x) q(x)`.
        realisation.push(p.iter().map(|(token, prob)| prob * at(&q, token)).sum());

        // The regime in which the two do *not* diverge, checked rather than asserted in prose: a
        // deterministic draft — which is what every provider in this crate is today — puts all of
        // `q` on one token, and then `sum_x min(p, q)` and `sum_x p q` are both `p(that token)`.
        // The divergence measured above needs a draft that samples.
        let chosen = draft_draw.token().get();
        let point_rejection = at(&p, &chosen).min(1.0);
        let point_realisation = at(&p, &chosen);
        assert!(
            (point_rejection - point_realisation).abs() < f64::EPSILON,
            "the two quantities parted company for a point-mass draft"
        );

        walk.commit(&[target_draw.token()], 0).expect("a commit");
        walk.settle_rng(&config.rng()).expect("a settled generator");
    }

    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    let mean_rejection = mean(&rejection);
    let mean_realisation = mean(&realisation);
    println!(
        "positions={DIVERGENCE_POSITIONS} rejection_mean={mean_rejection:.7} \
         realisation_mean={mean_realisation:.7} gap_mean={:.7} ratio={:.4}",
        mean_rejection - mean_realisation,
        mean_rejection / mean_realisation
    );
    for (index, (left, right)) in rejection.iter().zip(&realisation).enumerate() {
        println!("  position={index} rejection={left:.7} realisation={right:.7}");
    }

    // The two quantities are not the same number for the same draft and the same target. This is
    // the fact `ADR-0006` names and deliberately leaves unquantified for a real pair.
    for (index, (left, right)) in rejection.iter().zip(&realisation).enumerate() {
        assert!(
            left > right,
            "position {index}: rejection-sampling acceptance {left} did not exceed realisation \
             agreement {right}"
        );
    }
    assert!((mean_rejection - DIVERGENCE_MEAN_REJECTION).abs() < 5.0e-7);
    assert!((mean_realisation - DIVERGENCE_MEAN_REALISATION).abs() < 5.0e-7);
}

// -------------------------------------------------------------------------------------------
// This crate as a `FlowBackend` decorator
// -------------------------------------------------------------------------------------------

/// **Speculation reaching the serving path's own contract, and what that still does not close.**
///
/// The card's last acceptance criterion wants the two paths compared on the models' frozen prompts,
/// and that proof needs speculation to be *reachable* from the flow. Measured 2026-09-05: nothing in
/// the workspace depends on this crate, so it is not reachable at all. [`SpeculatingBackend`] is the
/// road — a `FlowBackend` that speculates in front of another `FlowBackend`, which the orphan rule
/// allows here because the trait is foreign and the type is local.
///
/// **It does not close the criterion and this test does not pretend to.** What is left is one edge
/// in `runtime/crates/serving/Cargo.toml` and a composition decision, both outside this card's
/// `code_scope`. What changed is the size of the thing that is blocking.
#[test]
fn this_crate_speculates_through_the_flow_backend_contract() {
    use crate::flow::SpeculatingBackend;
    use tenta_core_types::{RequestId, SchemaId};
    use tenta_executor::identity::StateReadLeaseId;
    use tenta_request_runtime::intake::PinnedVersions;
    use tenta_request_runtime::stub::{FlowBackend, StubBackend, StubModel, StubVocabulary};
    use tenta_request_runtime::{PreparedStepContext, SubmissionJournal};
    use tenta_security::{
        AdmissionBinding, AdmissionRequest, AdmissionSubject, AuthorizationStateMachine,
        AuthorizedOperationKind, PolicyVersion, ProvisionedClock, RevocationEpoch, ScopeSet,
        SecureTimestamp, SecurityContext,
    };
    use tenta_state::identity::StateId;

    let pin = |label: &str| {
        let mut writer = tenta_request_runtime::canonical::CanonicalWriter::new();
        writer.text(label);
        writer
            .hash(SchemaId::new("speculative-flow-test", 1).expect("a schema"))
            .expect("a digest")
    };
    let machine = Arc::new(AuthorizationStateMachine::new().expect("secure installation entropy"));
    let security_context = tenta_core_types::SecurityContextId::new(3).expect("a context");
    let tenant = tenta_core_types::TenantId::new(3).expect("a tenant");
    machine
        .open(SecurityContext::issued(
            security_context,
            tenant,
            tenta_security::SubjectId::new("speculative").expect("a subject"),
            ScopeSet::all(),
            PolicyVersion::new(1),
            RevocationEpoch::new(1),
            SecureTimestamp::from_seconds(u64::MAX),
        ))
        .expect("a context");
    let admission: AdmissionBinding = machine
        .admit(
            &ProvisionedClock::at(SecureTimestamp::from_seconds(1_000)),
            AdmissionRequest {
                context: security_context,
                operation: AuthorizedOperationKind::StepCommit,
                subject: AdmissionSubject::Request {
                    request: RequestId::new(1).expect("a request"),
                    tenant,
                    security_context,
                },
                attempt: tenta_executor::identity::OperationAttemptId::new(1).expect("an attempt"),
                idempotency_key: tenta_executor::recovery::OperationIdempotencyKey::new(pin(
                    "idempotency",
                )),
                payload_hash: pin("payload"),
                expires_at: SecureTimestamp::from_seconds(u64::MAX),
            },
        )
        .expect("an admission");
    let mut journal = SubmissionJournal::new();
    let precondition = tenta_request_runtime::StatePrecondition::new(
        StateId::new(1).expect("a state"),
        tenta_core_types::StateVersion::from_raw(1),
        tenta_core_types::WriterEpoch::initial(),
        pin("anchor"),
        pin("fingerprint"),
        tenta_state::encoding::NumericalLineage::exact()
            .root()
            .expect("a lineage"),
        tenta_state::encoding::StateErrorContractId::new(1).expect("an error contract"),
        pin("encoding"),
        tenta_memory::RepresentationGeneration::initial(),
        pin("replica"),
    );
    let key = tenta_request_runtime::AttemptKey::seal(
        RequestId::new(1).expect("a request"),
        tenta_core_types::StepId::new(1).expect("a step"),
        tenant,
        security_context,
        tenta_core_types::PlanEpoch::initial(),
        tenta_core_types::BindingGeneration::initial(),
        pin("payload"),
        pin("claims"),
    )
    .expect("an attempt key");
    let intent_record = tenta_request_runtime::SubmissionIntent::record(
        RequestId::new(1).expect("a request"),
        tenta_core_types::StepId::new(1).expect("a step"),
        tenta_core_types::PlanEpoch::initial(),
        Vec::new(),
    )
    .expect("an intent");
    let mut consumption = tenta_request_runtime::AdmissionConsumption::over(
        machine.clone(),
        tenta_request_runtime::ProcessLocalConsumptionJournal::boxed(),
    )
    .expect("a consumption");
    let intent = journal
        .open(
            key,
            intent_record,
            vec![precondition.clone()],
            admission,
            &mut consumption,
            &ProvisionedClock::at(SecureTimestamp::from_seconds(1_000)),
        )
        .expect("an opened intent");
    let allocation = tenta_request_runtime::AllocationKey::seal(
        intent,
        0,
        precondition.requirement_hash().expect("a requirement"),
    )
    .expect("an allocation");
    journal
        .record_allocation(allocation.clone())
        .expect("a key");
    let lease = StateReadLeaseId::new(1).expect("a lease");
    journal
        .record_allocated(&allocation, lease)
        .expect("a lease record");
    let snapshot = tenta_request_runtime::ResolvedStateSnapshot::seal(
        &[precondition],
        vec![(StateId::new(1).expect("a state"), lease)],
    )
    .expect("a snapshot");
    journal
        .publish_prepared(intent, snapshot)
        .expect("prepared");
    let context = PreparedStepContext::from_prepared_record(
        journal.record(intent).expect("the prepared record"),
    )
    .expect("a prepared context");

    // The stub's vocabulary is this crate's, entry for entry: the decorator turns the inner
    // backend's row into `Logits` of the configured size, so a mismatch would be a shape error
    // rather than a speculation one and this test would be about the wrong thing.
    let entries: Vec<String> = letters();
    let words = StubVocabulary::of(entries.iter().map(String::as_str).collect())
        .expect("a legal stub vocabulary");
    let script = vec![1_u32, 2, 3, 1, 2, 3];
    let model = StubModel::scripted(words, script.clone()).expect("a scripted stub model");
    let versions = PinnedVersions::pin(pin("model"), pin("processors"), pin("configuration"), 64);
    let inner = StubBackend::declared(model, versions).expect("a stub backend");

    // One scripted provider offering the next two tokens of the script — a perfect drafter.
    let provider = ProviderId::new("scripted", 1).expect("a legal provider name");
    let policy = CompositionPolicy::fallback(vec![provider]).expect("a legal policy");
    let config = SpeculationConfig::new(
        VerificationMode::Lossless,
        policy,
        budget(2, 1),
        SpeculationRngPolicy::of(0, 1).expect("a legal stride"),
        greedy_pipeline(),
        vocabulary(),
    )
    .expect("a legal configuration");
    let offers: Vec<Vec<TokenId>> = (0..script.len())
        .map(|at| {
            script[at..]
                .iter()
                .copied()
                .take(2)
                .map(TokenId::new)
                .collect()
        })
        .collect();
    let registry = registry_of(vec![Box::new(
        ScriptedSpeculator::new("scripted", offers).expect("a scripted provider"),
    )]);

    let mut backend =
        SpeculatingBackend::over(inner, config, registry, vocabulary(), limits(), SEED)
            .expect("a speculating backend");

    let request = RequestId::new(1).expect("a legal request id");

    // The three declarations are the inner backend's, untouched: this decorator has an opinion
    // about two of the twenty-six steps and about nothing else.
    assert_eq!(
        backend.isolation(),
        backend.inner().isolation(),
        "the decorator invented an isolation contract of its own"
    );
    assert_eq!(
        backend.current_versions(),
        backend.inner().current_versions()
    );
    assert!(backend.is_end_of_sequence(VOCAB - 1));

    // Step 11 and the history: `logits` is the one call that carries the committed prefix, which is
    // how a stateful backend learns it, and how this one does.
    assert!(backend.history().is_empty());
    let _ = backend
        .logits(request, 0, &[], &context)
        .expect("the inner backend answered a row");
    let _ = backend
        .logits(request, 1, &[1], &context)
        .expect("the inner backend answered a row");
    assert_eq!(backend.history(), &[TokenId::new(1)]);

    // **Step 17 declines when the prefix is not this position's**, which is what the real flow
    // always hands it: `propose` runs at the top of a decode step, before that step's `logits`, so
    // the continuation this type has seen is one token short. Recorded as a case rather than left
    // implicit, because the first version of this module proposed anyway and then verified at the
    // wrong position.
    assert!(
        backend
            .propose(request, 2, &[1], &context)
            .expect("a proposal")
            .is_empty(),
        "the decorator proposed on a prefix that is not the position's"
    );
    assert!(backend.outstanding().is_none());

    // Step 17 with the prefix the position needs: the proposal is the configured provider's, not
    // the inner backend's.
    let proposed = backend
        .propose(request, 1, &[1], &context)
        .expect("a proposal");
    assert_eq!(
        proposed,
        vec![2, 3],
        "the decorator did not propose through its own registry"
    );
    assert!(
        backend.outstanding().is_some(),
        "the proposal was not held for the verify that follows it"
    );

    // Step 18: the target confirms what the target itself would draw. The stub's script is exactly
    // the proposal, so a perfect drafter is accepted whole and the correction is the bonus token.
    let verified = backend
        .verify(request, 1, &proposed, &context)
        .expect("a verification");
    assert_eq!(
        verified.accepted(),
        &[2, 3],
        "the target refused tokens it produced itself"
    );
    assert!(
        backend.outstanding().is_none(),
        "the proposal outlived the verification that consumed it"
    );
}
