// =============================================================================
// File: output_transforms.rs
// Description: TF-P02-034's acceptance criteria: step 19 of the request flow running the ordered
//              output transforms of chapter 21 on the step's real logits.
// Example: cargo test -p tenta-request-runtime --test output_transforms
// =============================================================================

//! `TF-P02-022` built the ordered output transform layer and nothing called it. This file is where
//! it is called, through the contract `TF-P02-034` added to the flow.
//!
//! ## Why these tests are here and not in `src/flow_tests.rs`
//!
//! `tenta-processors` and `tenta-structured-output` **depend on** `tenta-request-runtime`. The
//! pipeline can therefore only be reached from a dev-dependency, and in the *unit* test target that
//! produces two instances of this crate in one graph — `TokenId` from the crate under test and
//! `TokenId` from the copy the pipeline was compiled against are then different types. An
//! integration test links the library the ordinary way, both sides see one instance, and the two
//! crates fit together as they will in the serving path.
//!
//! ## What is proved here, and how
//!
//! Every claim is made on the **numbers**. `RequestFlow::last_sampling` returns the logits as the
//! transforms left them, and the assertions read those values and the token that came out of them.
//! No test in this file asserts that `FlowStep::SampleWithConstraints` was entered: a recorder
//! entry is a witness that a step ran and it is not evidence that it did anything.
//!
//! ## The declared tolerance
//!
//! `TRANSFORM_TOLERANCE` is `1e-6`, written here before the differential run and not moved
//! afterwards. The reference scale is the largest absolute logit in the fixture, `2.078`, so the
//! tolerance is about `5e-7` relative.

use std::fmt;
use std::sync::Arc;
use tenta_core_types::{
    ContentHash, PlanEpoch, RequestId, SchemaId, SecurityContextId, StateVersion,
    StepDurabilityClass, TenantId, WriterEpoch,
};
use tenta_executor::identity::{OperationAttemptId, StateReadLeaseId};
use tenta_executor::recovery::OperationIdempotencyKey;
use tenta_executor::slot::{RequestSlotId, SlotRegistry};
use tenta_memory::RepresentationGeneration;
use tenta_processors::rng::LogicalRng;
use tenta_processors::sampling::{
    SAMPLING_ORDER_SCHEMA_VERSION, SamplingContext, SamplingPipeline, SamplingPipelineBuilder,
    SamplingStage, SelectionMethod,
};
use tenta_processors::{Logits, ProcessorRefusal};
use tenta_request_runtime::canonical::CanonicalWriter;
use tenta_request_runtime::intake::RequestedResources;
use tenta_request_runtime::{
    AcceptedRequest, FlowSetup, GenerationParameters, InMemoryStepCommitStore, OutputTransformStep,
    PinnedVersions, PrefixCache, PreparedStepContext, ProcessLocalConsumptionJournal,
    PromptWindowPolicy, RecordingTransport, RequestFlow, Reservation, ReservationKind,
    SelectionInput, StatePrecondition, StepCommitRefusal, StepCommitStore, StepLogits, StopReason,
    StubBackend, StubModel, StubVocabulary, SubmissionIntent, SubmissionJournal, TokenId,
    TokenSelection, WalStepCommitStore,
};
use tenta_security::{
    AdmissionRequest, AdmissionSubject, AuthorizationStateMachine, AuthorizedOperationKind,
    PolicyVersion, ProvisionedClock, RevocationEpoch, ScopeSet, SecureTimestamp, SecurityContext,
    SubjectId,
};
use tenta_state::encoding::{NumericalLineage, StateErrorContractId};
use tenta_state::identity::StateId;
use tenta_state::tiering::persistent::RecordingStore;
use tenta_structured_output::{
    ConstraintSpec, GenerationState, GrammarLimits, RecognizerConstraint, TokenConstraint,
    VocabularySize,
};

// ---------------------------------------------------------------------------
// Constants the fixture and the assertions share
// ---------------------------------------------------------------------------

const REQUEST: u64 = 7;
const TENANT: u64 = 3;
const CONTEXT: u64 = 3;
const VOCABULARY: u32 = 11;
const END_OF_SEQUENCE: u32 = 10;
/// "Witaj żubrze" as the fixture vocabulary spells it, then `!`.
const SCRIPT: &[u32] = &[0, 1, 2, 3, 4, 5, 6, 9];
const PROMPT: &[u32] = &[0, 1, 2, 5];

/// The absolute tolerance of the differential comparison, fixed before the run.
const TRANSFORM_TOLERANCE: f32 = 1e-6;

// ---------------------------------------------------------------------------
// The step-19 implementation: `TF-P02-022`'s pipeline, driving the flow
// ---------------------------------------------------------------------------

/// The consumer the output transform layer did not have.
///
/// `apply` builds `tenta_processors::Logits` from the step's own vector, runs the chapter 21
/// pipeline over it, and writes the transformed values back. There is no sampling rule in this
/// file: every number that changes is changed by `SamplingPipeline::sample`.
struct PipelineTransforms {
    pipeline: SamplingPipeline,
    rng: LogicalRng,
    limits: GrammarLimits,
    vocabulary: VocabularySize,
    constraint: Option<RecognizerConstraint>,
    /// The logits as the backend produced them, per position, before any transform ran.
    seen: Vec<(u64, Vec<f32>)>,
}

impl fmt::Debug for PipelineTransforms {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PipelineTransforms")
            .field("stages", &self.pipeline.stages().len())
            .field("constrained", &self.constraint.is_some())
            .finish()
    }
}

impl PipelineTransforms {
    fn new(pipeline: SamplingPipeline, constraint: Option<RecognizerConstraint>) -> Self {
        let limits = GrammarLimits::strict();
        Self {
            pipeline,
            rng: LogicalRng::root(parameters().seed),
            vocabulary: VocabularySize::new(VOCABULARY, &limits).expect("a vocabulary size"),
            limits,
            constraint,
            seen: Vec::new(),
        }
    }

    fn boxed(pipeline: SamplingPipeline) -> Box<dyn OutputTransformStep> {
        Box::new(Self::new(pipeline, None))
    }

    /// Greedy, no constraint, no processor: the neutral configuration the card measures against.
    fn neutral() -> Box<dyn OutputTransformStep> {
        Self::boxed(greedy())
    }
}

fn transform_refusal<E: fmt::Display>(refusal: E) -> StepCommitRefusal {
    StepCommitRefusal::OutputTransformRefused {
        refusal: refusal.to_string(),
    }
}

impl OutputTransformStep for PipelineTransforms {
    fn apply(
        &mut self,
        input: SelectionInput<'_>,
        logits: &mut StepLogits,
    ) -> Result<TokenSelection, StepCommitRefusal> {
        self.seen.push((input.position(), logits.values().to_vec()));
        let history: Vec<TokenId> = input
            .prompt()
            .iter()
            .chain(input.generated())
            .chain(input.pending())
            .map(|token| TokenId::new(*token))
            .collect();
        let mut state = GenerationState::start(self.vocabulary);
        for token in input.generated().iter().chain(input.pending()) {
            state
                .commit(TokenId::new(*token), &self.limits)
                .map_err(transform_refusal)?;
        }
        let mut values =
            Logits::new(self.vocabulary, logits.values().to_vec()).map_err(transform_refusal)?;
        // The constraint is moved out for the duration of the draw so that the pipeline's borrow of
        // it ends before it is advanced below.
        let mut constraint = self.constraint.take();
        let drawn = {
            let rng = &mut self.rng;
            let mut context = SamplingContext::new(
                &history,
                rng,
                constraint
                    .as_mut()
                    .map(|held| held as &mut dyn TokenConstraint),
                &state,
            );
            self.pipeline.sample(&mut values, &mut context)
        };
        self.constraint = constraint;
        let draw = drawn.map_err(transform_refusal)?;
        // The constraint is advanced here, which is right for a step that commits and wrong for one
        // that does not. Re-synchronising a constraint with a step the flow refused after selection
        // needs the constraint checkpoint in the commit, and wiring that is `TF-P02-024`'s; the
        // tests below that use a constraint run one step.
        if let Some(constraint) = self.constraint.as_mut() {
            constraint.update(draw.token()).map_err(transform_refusal)?;
        }
        logits.replace(values.values().to_vec())?;
        TokenSelection::of(draw.token().get(), draw.candidate_count())
    }
}

/// A step-19 implementation that selects a token every transform suppressed.
///
/// **A deliberate corruption.** It exists to exercise the flow's refusal and it is declared as such
/// here, because a probe that returns a wrong answer without saying so is a probe whose green run
/// means nothing.
#[derive(Debug)]
struct SuppressingTransforms {
    token: u32,
}

impl OutputTransformStep for SuppressingTransforms {
    fn apply(
        &mut self,
        _input: SelectionInput<'_>,
        logits: &mut StepLogits,
    ) -> Result<TokenSelection, StepCommitRefusal> {
        let mut values = logits.values().to_vec();
        let slot = values
            .get_mut(self.token as usize)
            .expect("the fixture token is inside the vocabulary");
        *slot = f32::NEG_INFINITY;
        logits.replace(values)?;
        TokenSelection::of(self.token, VOCABULARY)
    }
}

// ---------------------------------------------------------------------------
// Pipelines
// ---------------------------------------------------------------------------

fn greedy() -> SamplingPipeline {
    SamplingPipelineBuilder::current()
        .expect("the ordering this build declares")
        .then(SamplingStage::selection(SelectionMethod::Greedy).expect("a selection"))
        .finish()
        .expect("a pipeline")
}

/// Greedy, with one token's logit lifted by `bias`.
fn biased(token: u32, bias: f32) -> SamplingPipeline {
    SamplingPipelineBuilder::current()
        .expect("the ordering this build declares")
        .then(SamplingStage::logit_bias(vec![(TokenId::new(token), bias)]).expect("a bias"))
        .then(SamplingStage::selection(SelectionMethod::Greedy).expect("a selection"))
        .finish()
        .expect("a pipeline")
}

const REPETITION: f32 = 1.2;
const PRESENCE: f32 = 0.5;

/// The two penalties of the same phase, in the order the caller asked for.
///
/// Both orders are legal — chapter 21 fixes the order of the *phases* and leaves the order within
/// one configurable — and they compute different things: `(x / p) - q` is not `(x - q) / p`.
fn penalties(repetition_first: bool) -> SamplingPipeline {
    let repetition = SamplingStage::repetition_penalty(REPETITION).expect("a penalty");
    let presence = SamplingStage::presence_penalty(PRESENCE).expect("a penalty");
    let (first, second) = if repetition_first {
        (repetition, presence)
    } else {
        (presence, repetition)
    };
    SamplingPipelineBuilder::current()
        .expect("the ordering this build declares")
        .then(first)
        .then(second)
        .then(SamplingStage::selection(SelectionMethod::Greedy).expect("a selection"))
        .finish()
        .expect("a pipeline")
}

// ---------------------------------------------------------------------------
// Flow fixtures
// ---------------------------------------------------------------------------

fn hash(label: &str) -> ContentHash {
    let mut writer = CanonicalWriter::new();
    writer.text(label);
    writer
        .hash(SchemaId::new("transform-test", 1).expect("a schema"))
        .expect("a hash")
}

fn context() -> SecurityContext {
    SecurityContext::issued(
        SecurityContextId::new(CONTEXT).expect("a context"),
        TenantId::new(TENANT).expect("a tenant"),
        SubjectId::new("transforms").expect("a subject"),
        ScopeSet::all(),
        PolicyVersion::new(1),
        RevocationEpoch::new(1),
        SecureTimestamp::from_seconds(u64::MAX),
    )
}

/// One machine, behind one handle.
///
/// `Arc` and not a value: admission and revocation for one `SecurityContextId` linearise in one
/// machine, so every flow of that context is handed the same one.
fn authority() -> Arc<AuthorizationStateMachine> {
    let machine = AuthorizationStateMachine::new().expect("secure installation entropy");
    machine.open(context()).expect("a fresh context");
    Arc::new(machine)
}

/// How long the fixture's admission grant authorises this request's operations for.
///
/// Finite, and deliberately: a horizon that could not run out would be the "never expires" this
/// card was sent back for. It is long enough that no test reaches it by accident — the furthest any
/// of them moves the clock is 500 seconds — and
/// `an_expired_authorization_grant_refuses_the_next_commit` uses a short one of its own.
const AUTHORIZATION_HORIZON_SECONDS: u64 = 3_600;

fn versions() -> PinnedVersions {
    PinnedVersions::pin(hash("model"), hash("processors"), hash("configuration"), 64)
}

fn parameters() -> GenerationParameters {
    GenerationParameters {
        max_tokens: 16,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        stop: vec!["\n\nUser:".to_owned()],
        stop_tokens: Vec::new(),
        max_time_seconds: None,
        response_format: tenta_request_runtime::intake::ResponseFormat::Text,
        seed: 11,
    }
}

fn resources() -> RequestedResources {
    RequestedResources::of_model(TenantId::new(TENANT).expect("a tenant"))
}

fn accepted(prompt: &[u32], parameters: GenerationParameters) -> AcceptedRequest {
    AcceptedRequest::accept(
        RequestId::new(REQUEST).expect("a request"),
        context(),
        parameters,
        PromptWindowPolicy::Full,
        versions(),
        &resources(),
        prompt,
    )
    .expect("an accepted request")
}

fn backend() -> StubBackend {
    backend_of(SCRIPT)
}

fn backend_of(script: &[u32]) -> StubBackend {
    let vocabulary = StubVocabulary::fixture().expect("a vocabulary");
    let model = StubModel::scripted(vocabulary, script.to_vec()).expect("a model");
    StubBackend::declared(model, versions()).expect("a declared backend")
}

fn grants() -> Vec<Reservation> {
    ReservationKind::ALL
        .iter()
        .map(|kind| Reservation::granted(*kind, 1024).expect("a grant"))
        .collect()
}

fn setup_over<S: StepCommitStore>(
    store: S,
    prompt: &[u32],
    parameters: GenerationParameters,
    transforms: Box<dyn OutputTransformStep>,
) -> FlowSetup<S, StubBackend> {
    setup_scripted(store, SCRIPT, prompt, parameters, transforms)
}

fn setup_scripted<S: StepCommitStore>(
    store: S,
    script: &[u32],
    prompt: &[u32],
    parameters: GenerationParameters,
    transforms: Box<dyn OutputTransformStep>,
) -> FlowSetup<S, StubBackend> {
    FlowSetup {
        store,
        backend: backend_of(script),
        transforms,
        authority: authority(),
        clock: ProvisionedClock::at(SecureTimestamp::from_seconds(1_000)),
        authorization_horizon_seconds: AUTHORIZATION_HORIZON_SECONDS,
        durability: StepDurabilityClass::Ephemeral,
        reservations: grants(),
        cache: PrefixCache::new(),
        prefill_chunk_tokens: 2,
        prefill_end_cut: None,
        prefill_tail_cut: None,
        slots: SlotRegistry::new(4, 32).expect("a registry"),
        slot: RequestSlotId::new(0),
        accepted: accepted(prompt, parameters),
    }
}

fn opened(
    transforms: Box<dyn OutputTransformStep>,
) -> RequestFlow<InMemoryStepCommitStore, StubBackend> {
    opened_with(PROMPT, parameters(), transforms)
}

fn opened_with(
    prompt: &[u32],
    parameters: GenerationParameters,
    transforms: Box<dyn OutputTransformStep>,
) -> RequestFlow<InMemoryStepCommitStore, StubBackend> {
    opened_scripted(SCRIPT, prompt, parameters, transforms)
}

fn opened_scripted(
    script: &[u32],
    prompt: &[u32],
    parameters: GenerationParameters,
    transforms: Box<dyn OutputTransformStep>,
) -> RequestFlow<InMemoryStepCommitStore, StubBackend> {
    let mut flow = RequestFlow::open(setup_scripted(
        InMemoryStepCommitStore::ephemeral(),
        script,
        prompt,
        parameters,
        transforms,
    ))
    .expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    flow
}

fn prepared_context() -> PreparedStepContext {
    let mut journal = SubmissionJournal::new();
    let precondition = StatePrecondition::new(
        StateId::new(1).expect("a state"),
        StateVersion::from_raw(1),
        WriterEpoch::initial(),
        hash("anchor"),
        hash("fingerprint"),
        NumericalLineage::exact().root().expect("a lineage root"),
        StateErrorContractId::new(1).expect("a contract"),
        hash("encoding-map"),
        RepresentationGeneration::initial(),
        hash("replica-set"),
    );
    let key = tenta_request_runtime::AttemptKey::seal(
        RequestId::new(REQUEST).expect("a request"),
        tenta_core_types::StepId::new(1).expect("a step"),
        TenantId::new(TENANT).expect("a tenant"),
        SecurityContextId::new(CONTEXT).expect("a context"),
        PlanEpoch::initial(),
        tenta_core_types::BindingGeneration::initial(),
        hash("payload"),
        hash("claims"),
    )
    .expect("an attempt key");
    let intent_record = SubmissionIntent::record(
        RequestId::new(REQUEST).expect("a request"),
        tenta_core_types::StepId::new(1).expect("a step"),
        PlanEpoch::initial(),
        Vec::new(),
    )
    .expect("an intent");
    let machine = authority();
    let admission = machine
        .admit(
            &ProvisionedClock::at(SecureTimestamp::from_seconds(1_000)),
            AdmissionRequest {
                context: SecurityContextId::new(CONTEXT).expect("a context"),
                operation: AuthorizedOperationKind::StepCommit,
                subject: AdmissionSubject::Request {
                    request: RequestId::new(REQUEST).expect("a request"),
                    tenant: TenantId::new(TENANT).expect("a tenant"),
                    security_context: SecurityContextId::new(CONTEXT).expect("a context"),
                },
                attempt: OperationAttemptId::new(1).expect("an attempt"),
                idempotency_key: OperationIdempotencyKey::new(hash("idempotency")),
                payload_hash: hash("payload"),
                expires_at: SecureTimestamp::from_seconds(u64::MAX),
            },
        )
        .expect("an admission");
    let mut consumption = tenta_request_runtime::AdmissionConsumption::over(
        Arc::clone(&machine),
        ProcessLocalConsumptionJournal::boxed(),
    )
    .expect("an admission consumption");
    let intent = journal
        .open(
            key,
            intent_record,
            vec![precondition.clone()],
            admission,
            &mut consumption,
            &ProvisionedClock::at(SecureTimestamp::from_seconds(1_000)),
        )
        .expect("a journalled attempt");
    let allocation = tenta_request_runtime::AllocationKey::seal(
        intent,
        0,
        precondition.requirement_hash().expect("a requirement"),
    )
    .expect("an allocation key");
    journal
        .record_allocation(allocation.clone())
        .expect("a recorded allocation");
    let lease = StateReadLeaseId::new(1).expect("a lease");
    journal
        .record_allocated(&allocation, lease)
        .expect("an allocated lease");
    let snapshot = tenta_request_runtime::ResolvedStateSnapshot::seal(
        &[precondition],
        vec![(StateId::new(1).expect("a state"), lease)],
    )
    .expect("a state snapshot");
    journal
        .publish_prepared(intent, snapshot)
        .expect("a prepared record");
    PreparedStepContext::from_prepared_record(journal.record(intent).expect("the journal record"))
        .expect("a validated prepared context")
}

/// The logits the backend produces at one position, untouched.
///
/// The continuation is the one the flow would hand at that position — the script's own prefix —
/// because `logits` now takes it and the backend refuses a continuation that is not as long as the
/// position it precedes. A reference taken from a different continuation would be a reference to a
/// different pass.
fn raw_logits(position: u64) -> Vec<f32> {
    let mut backend = backend();
    let context = prepared_context();
    let continuation: Vec<u32> = SCRIPT
        .iter()
        .copied()
        .take(usize::try_from(position).expect("a position that fits"))
        .collect();
    tenta_request_runtime::FlowBackend::logits(
        &mut backend,
        RequestId::new(REQUEST).expect("a request"),
        position,
        &continuation,
        &context,
    )
    .expect("the backend's logits")
    .into_values()
}

fn committed_text(flow: &RequestFlow<InMemoryStepCommitStore, StubBackend>) -> String {
    flow.committed_output()
        .expect("a committed outbox")
        .into_iter()
        .map(|(_, text)| text)
        .collect()
}

// ---------------------------------------------------------------------------
// Neutral configuration: the card must not have moved anything
// ---------------------------------------------------------------------------

/// The baseline: what the flow committed before step 19 ran anything.
///
/// Recorded in `evidence/TF-P02-034/differential_correctness.md`, taken from the tree at `e56ac61`
/// where the sampling step was a recorder entry and the committed tokens were whatever the backend
/// verified. With the neutral configuration — greedy, no constraint, no processor — the same run
/// through the real chapter 21 pipeline has to produce exactly this.
const BASELINE_TOKENS: &[u32] = &[0, 1, 2, 3, 4, 5, 6, 9];
const BASELINE_TEXT: &str = "Witaj żubrze!";
/// Four prefill chunks over a four-token prompt at two tokens a chunk, then the decode commits.
const BASELINE_COMMITS: usize = 10;

#[test]
fn neutral_configuration_commits_the_baseline_tokens() {
    let mut flow = opened(PipelineTransforms::neutral());
    flow.run_to_stop().expect("a generation");
    flow.finish().expect("a finalized request");

    assert_eq!(flow.generated(), BASELINE_TOKENS);
    assert_eq!(committed_text(&flow), BASELINE_TEXT);
    assert_eq!(
        flow.detokenizer().stopped(),
        Some(&StopReason::EndOfSequence)
    );
    assert_eq!(flow.commits(), BASELINE_COMMITS);
    let accounting = flow.accounting().expect("a finalized request accounts");
    assert_eq!(accounting.prompt_tokens(), PROMPT.len());
    assert_eq!(accounting.generated_tokens(), BASELINE_TOKENS.len());
    assert_eq!(accounting.commits(), BASELINE_COMMITS);
}

#[test]
fn neutral_configuration_leaves_every_logit_where_the_backend_put_it() {
    let mut flow = opened(PipelineTransforms::neutral());
    flow.decode_step().expect("a decode step");

    let record = flow
        .last_sampling()
        .first()
        .expect("step 19 decided a position");
    let raw = raw_logits(0);
    assert_eq!(
        record.transformed().values(),
        raw.as_slice(),
        "a pipeline with no processor moved a logit"
    );
    assert_eq!(record.selection().token(), BASELINE_TOKENS[0]);
    assert_eq!(record.selection().candidates(), VOCABULARY);
}

#[test]
fn step_nineteen_reaches_the_backend_at_every_position_it_decides() {
    let mut flow = opened(PipelineTransforms::neutral());
    flow.run_to_stop().expect("a generation");
    // One logit read per position decided, and the positions are the generation's own, in order.
    let expected: Vec<u64> = (0..=BASELINE_TOKENS.len() as u64).collect();
    assert_eq!(flow.backend().logit_requests(), expected.as_slice());
}

// ---------------------------------------------------------------------------
// The transforms happen, and the proof is the numbers
// ---------------------------------------------------------------------------

#[test]
fn a_processor_changes_the_logits_and_the_token_that_comes_out_of_them() {
    // The backend's peak at position zero is the script's token and the runner-up is token 1, so
    // the gap is not `StubModel::PEAK_MARGIN` on its own: the stub raises the peak by that margin
    // *and* steps every other logit down by `LOGIT_STEP`, so what separates the two best tokens is
    // the sum of them. The gap is computed from the fixture below rather than written down, and
    // then checked against the two constants so the sentence above cannot drift from the numbers.
    let raw = raw_logits(0);
    let peak = BASELINE_TOKENS[0];
    let runner_up = 1_u32;
    let gap = raw[peak as usize] - raw[runner_up as usize];
    assert!(gap > 0.0, "the fixture's peak is not a peak");
    assert_eq!(
        gap,
        (StubModel::BASE_LOGIT + StubModel::PEAK_MARGIN)
            - (StubModel::BASE_LOGIT - StubModel::LOGIT_STEP),
        "the fixture's peak-to-runner-up gap is not the margin plus one step"
    );

    let mut flow = opened(PipelineTransforms::boxed(biased(runner_up, gap + 0.5)));
    flow.decode_step().expect("a decode step");
    let record = flow
        .last_sampling()
        .first()
        .expect("step 19 decided a position");

    // The effect on the numbers, first: exactly one logit moved, and it moved by the bias.
    let transformed = record.transformed().values();
    assert_eq!(transformed.len(), raw.len());
    for (token, (after, before)) in transformed.iter().zip(raw.iter()).enumerate() {
        if token as u32 == runner_up {
            assert!(
                (after - (before + gap + 0.5)).abs() <= TRANSFORM_TOLERANCE,
                "the biased logit is {after}, and the bias says {}",
                before + gap + 0.5
            );
        } else {
            assert_eq!(after, before, "token {token} moved and nothing biased it");
        }
    }

    // And the consequence: the token the flow committed is the one the moved logits name, not the
    // one the backend proposed.
    assert_eq!(record.selection().token(), runner_up);
    assert_eq!(flow.generated(), &[runner_up]);
    assert_ne!(flow.generated(), &[peak]);
}

#[test]
fn a_bias_smaller_than_the_margin_does_not_move_the_answer() {
    let raw = raw_logits(0);
    let peak = BASELINE_TOKENS[0];
    let gap = raw[peak as usize] - raw[1];
    let mut flow = opened(PipelineTransforms::boxed(biased(1, gap / 2.0)));
    flow.decode_step().expect("a decode step");
    assert_eq!(flow.generated(), &[peak]);
}

// ---------------------------------------------------------------------------
// The order is a contract
// ---------------------------------------------------------------------------

/// The two penalties of one phase, applied in the caller's order, computed here independently.
///
/// Written from chapter 21's definitions and not from `tenta-processors`: the repetition penalty
/// divides a positive logit and multiplies a negative one, the presence penalty subtracts once for
/// any token already produced. This is the reference the differential comparison is made against.
fn reference_penalties(values: &[f32], history: &[u32], repetition_first: bool) -> Vec<f32> {
    let mut out = values.to_vec();
    let mut distinct: Vec<u32> = Vec::new();
    for token in history {
        if !distinct.contains(token) {
            distinct.push(*token);
        }
    }
    let repetition = |value: f32| {
        if value > 0.0 {
            value / REPETITION
        } else {
            value * REPETITION
        }
    };
    let presence = |value: f32| value - PRESENCE;
    for token in distinct {
        let slot = &mut out[token as usize];
        *slot = if repetition_first {
            presence(repetition(*slot))
        } else {
            repetition(presence(*slot))
        };
    }
    out
}

#[test]
fn permuting_two_stages_of_one_phase_changes_what_the_flow_commits() {
    let mut first = opened(PipelineTransforms::boxed(penalties(true)));
    first.decode_step().expect("a decode step");
    let mut second = opened(PipelineTransforms::boxed(penalties(false)));
    second.decode_step().expect("a decode step");

    let one = first
        .last_sampling()
        .first()
        .expect("step 19 decided a position")
        .clone();
    let other = second
        .last_sampling()
        .first()
        .expect("step 19 decided a position")
        .clone();

    // Both orders are legal — the two stages are in the same phase — and they are different
    // computations. A flow that ran a fixed sequence of its own instead of the pipeline's order
    // would produce the same numbers twice, and this is the assertion that would fail.
    assert_ne!(
        one.transformed().values(),
        other.transformed().values(),
        "permuting the pipeline changed nothing, so the flow is not running the pipeline's order"
    );
    assert_ne!(
        one.selection().token(),
        other.selection().token(),
        "permuting the pipeline did not change the token it selected"
    );
    assert_eq!(first.generated(), &[one.selection().token()]);
    assert_eq!(second.generated(), &[other.selection().token()]);
}

#[test]
fn a_permutation_across_phases_is_refused_and_cannot_reach_a_flow() {
    // Temperature belongs to a phase chapter 21 puts *after* the constraints. Asking for it before
    // is not a configuration, it is a different contract, and the builder refuses it — so there is
    // no pipeline to put into a `FlowSetup` and no flow that can run one.
    let refusal = SamplingPipelineBuilder::current()
        .expect("the ordering this build declares")
        .then(SamplingStage::temperature(0.7).expect("a temperature"))
        .then(SamplingStage::Constraint)
        .then(SamplingStage::selection(SelectionMethod::Greedy).expect("a selection"))
        .finish()
        .expect_err("an out-of-order pipeline is refused");
    assert!(
        matches!(refusal, ProcessorRefusal::SamplingStageOutOfOrder { .. }),
        "the builder answered {refusal} for a pipeline whose phases are out of order"
    );
}

// ---------------------------------------------------------------------------
// Differential correctness against an independent reference
// ---------------------------------------------------------------------------

#[test]
fn transformed_logits_match_an_independently_computed_reference() {
    for repetition_first in [true, false] {
        let mut flow = opened(PipelineTransforms::boxed(penalties(repetition_first)));
        flow.decode_step().expect("a decode step");
        let record = flow
            .last_sampling()
            .first()
            .expect("step 19 decided a position");
        let produced = record.transformed().values();
        let reference = reference_penalties(&raw_logits(0), PROMPT, repetition_first);

        assert_eq!(produced.len(), reference.len());
        let mut worst = 0.0_f32;
        let mut scale = 0.0_f32;
        for (after, expected) in produced.iter().zip(reference.iter()) {
            worst = worst.max((after - expected).abs());
            scale = scale.max(expected.abs());
        }
        assert!(
            worst <= TRANSFORM_TOLERANCE,
            "repetition_first={repetition_first}: {} elements, max error {worst}, reference scale \
             {scale}, tolerance {TRANSFORM_TOLERANCE}",
            produced.len()
        );
        println!(
            "repetition_first={repetition_first} elements={} max_error={worst:e} \
             reference_scale={scale} tolerance={TRANSFORM_TOLERANCE:e} headroom={:e}",
            produced.len(),
            TRANSFORM_TOLERANCE - worst
        );
    }
}

// ---------------------------------------------------------------------------
// Fail-closed
// ---------------------------------------------------------------------------

#[test]
fn an_unknown_sampling_order_version_is_refused_and_never_becomes_greedy() {
    let unknown = SAMPLING_ORDER_SCHEMA_VERSION + 1;
    let refusal =
        SamplingPipelineBuilder::for_version(unknown).expect_err("an unknown ordering is refused");
    assert!(
        matches!(refusal, ProcessorRefusal::UnknownSamplingOrderVersion { version } if version == unknown),
        "the builder answered {refusal} for an ordering version it does not know"
    );
    // And there is nowhere in `tenta-request-runtime` for a fallback to hide: the crate ships no
    // implementation of the step-19 contract at all, so a configuration that cannot be built has no
    // flow rather than a greedy one.
    let library = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/lib.rs"))
        .expect("the library source is readable");
    assert!(
        !library.contains("impl OutputTransformStep"),
        "the library declares an implementation of the step-19 contract"
    );
}

#[test]
fn a_token_every_transform_suppressed_does_not_reach_a_commit() {
    let mut flow = opened(Box::new(SuppressingTransforms { token: 3 }));
    let refusal = flow
        .decode_step()
        .expect_err("a suppressed token is refused");
    assert_eq!(
        refusal,
        StepCommitRefusal::SuppressedTokenSelected { token: 3 }
    );
    assert!(flow.generated().is_empty());
    assert!(
        flow.committed_output().expect("an outbox").is_empty(),
        "a refused step left output behind"
    );
}

#[test]
fn a_constraint_narrows_the_candidates_before_the_selection() {
    let limits = GrammarLimits::strict();
    let vocabulary = StubVocabulary::fixture().expect("a vocabulary");
    let constraint = ConstraintSpec::Regex {
        pattern: "[az][je]".to_owned(),
    }
    .compile(Box::new(vocabulary), limits)
    .expect("the pattern admits a token of this vocabulary");

    let pipeline = SamplingPipelineBuilder::current()
        .expect("the ordering this build declares")
        .then(SamplingStage::Constraint)
        .then(SamplingStage::selection(SelectionMethod::Greedy).expect("a selection"))
        .finish()
        .expect("a pipeline");
    let transforms = PipelineTransforms::new(pipeline, Some(constraint));

    let mut flow = opened(Box::new(transforms));
    flow.decode_step().expect("a decode step");
    let record = flow
        .last_sampling()
        .first()
        .expect("step 19 decided a position");

    // Unconstrained, greedy takes the backend's peak. The pattern's first byte can only be `a` or
    // `z`, so `Wit` is not a candidate and `aj` is the best that is.
    let raw = raw_logits(0);
    let peak = BASELINE_TOKENS[0];
    assert_eq!(record.selection().token(), 1);
    assert_ne!(record.selection().token(), peak);
    assert!(
        record.selection().candidates() < VOCABULARY,
        "the constraint left the whole vocabulary as candidates"
    );
    // The constraint narrows the candidate set; it does not rewrite the distribution.
    assert_eq!(record.transformed().values(), raw.as_slice());
    assert_eq!(flow.generated(), &[1]);
}

// ---------------------------------------------------------------------------
// Emission behind the commit
// ---------------------------------------------------------------------------

/// A token step 19 selected and the store did not commit never leaves the flow.
///
/// The interruption is in the write-ahead medium, and every claim below is checked on a **reopened**
/// store: a test that inspects the same in-memory structure it interrupted is a test of the
/// structure. The sweep runs every interruption point of the decode commit, so the test is not
/// resting on one lucky number.
#[test]
fn a_selected_token_that_did_not_commit_does_not_leave_the_flow() {
    let mut refused = 0;
    let mut sampled = 0;
    for stop_after in 0..40 {
        let medium = RecordingStore::new().interrupting_after(stop_after);
        let setup = setup_over(
            WalStepCommitStore::new(medium)
                .recording_consumptions(ProcessLocalConsumptionJournal::boxed()),
            PROMPT,
            parameters(),
            PipelineTransforms::neutral(),
        );
        let Ok(mut flow) = RequestFlow::open(setup) else {
            continue;
        };
        if flow.choose_plan(&[PlanEpoch::initial()]).is_err() || flow.prefill().is_err() {
            continue;
        }
        let Err(_) = flow.decode_step() else {
            continue;
        };
        refused += 1;

        // Some interruption points land in the step's durable preparation, which chapter 22 puts
        // *before* the backend is called: there step 19 never ran and there is no selected token to
        // ask about. The store half below is checked for every refusal; the token half is checked
        // wherever step 19 got that far, and the counter at the end requires that it did.
        if let Some(record) = flow.last_sampling().first() {
            sampled += 1;
            let selected = record.selection().token();
            // Nothing of it is in the flow's own account of what it produced.
            assert!(
                !flow.generated().contains(&selected),
                "the flow counted a token whose commit was interrupted"
            );
        }

        // And nothing of it is in the store a restart would find. The decode commit is the one that
        // would carry the first generated token, so a chain longer than the prefill's chunks would
        // mean it landed.
        let reopened = WalStepCommitStore::recover(flow.store().medium().restarted())
            .expect("a recovered store");
        let chain = reopened
            .chain(RequestId::new(REQUEST).expect("a request"))
            .expect("a chain");
        assert!(
            chain.len() <= flow.expected_prefill_chunks(),
            "a decode commit landed after its write was interrupted"
        );
        let outbox = reopened
            .committed_outbox(RequestId::new(REQUEST).expect("a request"))
            .expect("an outbox");
        assert!(
            outbox.is_empty(),
            "the interrupted decode step left an outbox record behind"
        );

        // And a dispatcher finds nothing to hand a transport.
        let mut transport = RecordingTransport::new();
        let delivered = flow.dispatch_outbox(&mut transport).unwrap_or_default();
        assert!(
            delivered.is_empty() && transport.sent().is_empty(),
            "text reached a transport for a step that did not commit"
        );
    }
    assert!(
        refused > 0,
        "no interruption point refused a decode step, so the sweep proves nothing"
    );
    assert!(
        sampled > 0,
        "no interruption point got past step 19, so the selected-token half proves nothing"
    );
}

// ---------------------------------------------------------------------------
// The six stop reasons of chapter 21.1
// ---------------------------------------------------------------------------

/// The variant names an enum declares, read out of the module's own source.
fn enum_variants(source: &str, header: &str) -> Vec<String> {
    let body = source
        .split_once(header)
        .map(|(_, rest)| rest)
        .unwrap_or_else(|| panic!("{header} is not in this source"));
    let body = body
        .split_once("\n}\n")
        .map(|(body, _)| body)
        .expect("the enum has a body");
    let mut depth = 0_i32;
    let mut names = Vec::new();
    for line in body.lines().map(str::trim) {
        let closes = line.matches('}').count() as i32;
        let opens = line.matches('{').count() as i32;
        if depth == 0
            && !line.is_empty()
            && !line.starts_with("///")
            && !line.starts_with("//")
            && !line.starts_with('#')
        {
            let name = line
                .split(['(', ' ', '{', ','])
                .next()
                .unwrap_or(line)
                .to_owned();
            if !name.is_empty() {
                names.push(name);
            }
        }
        depth += opens - closes;
    }
    names
}

/// The variant name of one stop reason, taken from its own `Debug` rather than from a second table.
fn variant_of(reason: &StopReason) -> String {
    let rendered = format!("{reason:?}");
    rendered
        .split(['(', ' ', '{'])
        .next()
        .unwrap_or(&rendered)
        .to_owned()
}

fn stopped_by(mut flow: RequestFlow<InMemoryStepCommitStore, StubBackend>) -> StopReason {
    flow.run_to_stop().expect("a generation");
    flow.detokenizer()
        .stopped()
        .cloned()
        .expect("the run stopped for a reason")
}

#[test]
fn all_six_stop_reasons_of_chapter_21_1_arise_on_the_flow() {
    let mut observed: Vec<StopReason> = Vec::new();

    // 1. The end-of-sequence token: the script runs out and the backend answers with it.
    observed.push(stopped_by(opened(PipelineTransforms::neutral())));

    // 2. A stop string, across a token boundary: `\n\nUs` then `er:` spell `\n\nUser:`.
    observed.push(stopped_by(opened_scripted(
        &[0, 1, 7, 8, 9],
        PROMPT,
        parameters(),
        PipelineTransforms::neutral(),
    )));

    // 3. A configured stop token that is not the end-of-sequence token.
    let mut with_stop_token = parameters();
    with_stop_token.stop_tokens = vec![2];
    observed.push(stopped_by(opened_with(
        PROMPT,
        with_stop_token,
        PipelineTransforms::neutral(),
    )));

    // 4. The token budget.
    let mut budgeted = parameters();
    budgeted.max_tokens = 3;
    observed.push(stopped_by(opened_with(
        PROMPT,
        budgeted,
        PipelineTransforms::neutral(),
    )));

    // 5. The wall-clock budget. The flow reads no clock of its own; the driver reports the current
    //    provisioned time, and the step that finds the budget spent is the last one.
    let mut timed = parameters();
    timed.max_time_seconds = Some(5);
    let mut flow = opened_with(PROMPT, timed, PipelineTransforms::neutral());
    flow.decode_step().expect("a decode step inside the budget");
    flow.observe(ProvisionedClock::at(SecureTimestamp::from_seconds(1_006)))
        .expect("a later reading");
    flow.decode_step().expect("the step that runs out of time");
    observed.push(
        flow.detokenizer()
            .stopped()
            .cloned()
            .expect("the run stopped for a reason"),
    );

    // 6. Cancellation.
    let mut cancelled = opened(PipelineTransforms::neutral());
    cancelled.decode_step().expect("a decode step");
    cancelled.cancel().expect("a cancellation");
    observed.push(
        cancelled
            .detokenizer()
            .stopped()
            .cloned()
            .expect("a cancelled run stopped for a reason"),
    );

    // Each one is the reason it is supposed to be, with its payload.
    assert_eq!(observed[0], StopReason::EndOfSequence);
    assert_eq!(observed[1], StopReason::StopString("\n\nUser:".to_owned()));
    assert_eq!(observed[2], StopReason::StopToken { token: 2 });
    assert_eq!(observed[3], StopReason::TokenBudget);
    assert_eq!(
        observed[4],
        StopReason::TimeBudget {
            elapsed_seconds: 6,
            budget_seconds: 5
        }
    );
    assert_eq!(observed[5], StopReason::Cancelled);

    // And between them they cover every variant the enum declares, so a reason with no path that
    // constructs it would fail here rather than sitting in the type as a name.
    let source = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/detokenize.rs"))
        .expect("the detokenizer source is readable");
    let declared = enum_variants(&source, "pub enum StopReason {");
    assert_eq!(declared.len(), 6, "declared: {declared:?}");
    let reached: Vec<String> = observed.iter().map(variant_of).collect();
    for variant in &declared {
        assert!(
            reached.contains(variant),
            "`StopReason::{variant}` is declared and no path on the flow constructs it"
        );
    }
}

#[test]
fn a_time_budget_that_is_not_spent_does_not_stop_the_run() {
    let mut timed = parameters();
    timed.max_time_seconds = Some(600);
    let mut flow = opened_with(PROMPT, timed, PipelineTransforms::neutral());
    flow.observe(ProvisionedClock::at(SecureTimestamp::from_seconds(1_500)))
        .expect("a later reading");
    flow.run_to_stop().expect("a generation");
    assert_eq!(flow.generated(), BASELINE_TOKENS);
    assert_eq!(
        flow.detokenizer().stopped(),
        Some(&StopReason::EndOfSequence)
    );
}

#[test]
fn a_clock_that_goes_backwards_is_refused() {
    let mut flow = opened(PipelineTransforms::neutral());
    let refusal = flow
        .observe(ProvisionedClock::at(SecureTimestamp::from_seconds(999)))
        .expect_err("time that went backwards is refused");
    assert_eq!(
        refusal,
        StepCommitRefusal::SecureClockWentBackwards {
            from: 1_000,
            to: 999
        }
    );
}

#[test]
fn a_zero_time_budget_is_refused_rather_than_treated_as_none() {
    let mut zero = parameters();
    zero.max_time_seconds = Some(0);
    assert!(zero.validated().is_err());
    let mut repeated = parameters();
    repeated.stop_tokens = vec![4, 4];
    assert!(repeated.validated().is_err());
}

#[test]
fn the_fixture_vocabulary_is_the_size_the_transforms_are_built_over() {
    let vocabulary = StubVocabulary::fixture().expect("a vocabulary");
    assert_eq!(vocabulary.len() as u32, VOCABULARY);
    assert_eq!(vocabulary.end_of_sequence(), END_OF_SEQUENCE);
}
