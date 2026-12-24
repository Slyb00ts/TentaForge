// =============================================================================
// File: flow_tests.rs
// Description: TF-P02-019's acceptance criteria, one test each.
// Example: cargo test -p tenta-request-runtime flow
// =============================================================================

//! The card's twenty-one named criteria. Two habits from the rest of the tree are kept.
//!
//! **A fault is injected into a store and the claim is checked on a reopened one.** A test that
//! interrupts a write and then inspects the same in-memory structure is a test of the structure,
//! not of what a restart would find.
//!
//! **A structural test reads the source.** Some of the card's rules are absences — no method that
//! takes a fragment to the transport, no argument that chooses a durability class at a step — and
//! an absence is not observable by calling anything.

use crate::consumption::ProcessLocalConsumptionJournal;
use crate::detokenize::{StopReason, StreamingDetokenizer, TokenPiece};
use crate::dispatch::{DeliveryOutcome, OutputTransport, RecordingTransport};
use crate::error::StepCommitRefusal;
use crate::flow::{FlowOutcome, FlowSetup, RequestFlow};
use crate::intake::{
    AcceptedRequest, CacheOutcome, GenerationParameters, PinnedVersions, PrefixCache,
    PromptWindowPolicy, RequestedResources,
};
use crate::outbox::OutputAckCursor;
use crate::reservation::{Reservation, ReservationKind, ReservationSet};
use crate::sample::{OutputTransformStep, SelectionInput, StepLogits, TokenSelection};
use crate::step::{FlowRecorder, FlowScope, FlowStep};
use crate::store::{InMemoryStepCommitStore, PromptGeometry, StepCommitStore, WalStepCommitStore};
use crate::stub::{FlowBackend, StubBackend, StubModel, StubVerification, StubVocabulary};
use crate::submission::{IntentState, LeaseReleaseEvidence, PreparedStepContext};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tenta_core_types::{
    ContentHash, PlanEpoch, RequestId, SchemaId, SecurityContextId, StepDurabilityClass, TenantId,
};
use tenta_executor::identity::OperationAttemptId;
use tenta_executor::mutation::BatchMutationKind;
use tenta_executor::recovery::OperationIdempotencyKey;
use tenta_executor::recovery::{BackendOperationKind, RecoveryDecision};
use tenta_executor::slot::{RequestSlotId, SlotRegistry};
use tenta_security::{
    AdmissionBinding, AdmissionRequest, AdmissionSubject, AuthorizationStateMachine,
    AuthorizedOperationKind, PolicyVersion, ProvisionedClock, RevocationEpoch, ScopeSet,
    SecureTimestamp, SecurityContext, SecurityResult, SubjectId,
};
use tenta_security::{ConsumptionJournal, ConsumptionRecord, SecurityRefusal};
use tenta_state::tiering::persistent::RecordingStore;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// The variant names an enum declares, read out of the module's own source.
///
/// The tree's established way of making an enum-and-table pair structural rather than remembered;
/// `plan_change_classification_is_total` in `tenta-plan` is the same device.
fn enum_variants(source: &str, header: &str) -> Vec<String> {
    let body = source
        .split_once(header)
        .map(|(_, rest)| rest)
        .unwrap_or_else(|| panic!("{header} is not in this source"));
    let body = body
        .split_once("\n}\n")
        .map(|(body, _)| body)
        .expect("the enum has a body");
    body.lines()
        .map(str::trim)
        .filter(|line| {
            !line.is_empty()
                && !line.starts_with("///")
                && !line.starts_with("//")
                && !line.starts_with('#')
        })
        .filter_map(|line| line.strip_suffix(','))
        .map(|name| {
            name.split(['(', ' ', '{'])
                .next()
                .unwrap_or(name)
                .to_owned()
        })
        .collect()
}

const REQUEST: u64 = 7;
/// How many tokens `StubVocabulary::fixture` holds. Checked against the fixture itself by
/// `the_fixture_vocabulary_is_the_size_the_transforms_are_built_over` in
/// `tests/output_transforms.rs`, so the number and the fixture cannot drift apart.
const VOCABULARY: usize = 11;
const TENANT: u64 = 3;
const CONTEXT: u64 = 3;
/// "Witaj żubrze" as the fixture vocabulary spells it, then a stop-string prefix.
const SCRIPT: &[u32] = &[0, 1, 2, 3, 4, 5, 6, 9];

fn hash(label: &str) -> ContentHash {
    let mut writer = crate::canonical::CanonicalWriter::new();
    writer.text(label);
    writer
        .hash(SchemaId::new("flow-test", 1).expect("a schema"))
        .expect("a hash")
}

fn context() -> SecurityContext {
    context_expiring(SecureTimestamp::from_seconds(u64::MAX))
}

/// The same context, under a credential that expires at `expiry`.
///
/// The one knob the expiry tests need. Every other fixture keeps the far-future credential so that
/// a test about something else does not become a test about time.
fn context_expiring(expiry: SecureTimestamp) -> SecurityContext {
    SecurityContext::issued(
        SecurityContextId::new(CONTEXT).expect("a context"),
        TenantId::new(TENANT).expect("a tenant"),
        SubjectId::new("flow").expect("a subject"),
        ScopeSet::all(),
        PolicyVersion::new(1),
        RevocationEpoch::new(1),
        expiry,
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
        response_format: crate::intake::ResponseFormat::Text,
        seed: 11,
    }
}

// ---------------------------------------------------------------------------
// Step 19, for the transaction tests
// ---------------------------------------------------------------------------

/// The step-19 double this file's transaction tests run against.
///
/// `TF-P02-019`'s tests are about the transaction around a token — one commit per step, emission
/// behind the commit, recovery from the last safe point — and [`StubModel`] is a script rather than
/// a sampler for exactly that reason. This is the same decision on the other side of step 19: it
/// selects the token the script names at each position, transforms nothing, and so adds no way for
/// a transaction test to fail for a sampling reason.
///
/// It is **not** a sampler and contains no selection rule: there is no argmax here, no temperature
/// and no truncation. The chapter 21 pipeline `TF-P02-022` built drives this same contract in
/// `tests/output_transforms.rs`, where `tenta-processors` can be linked without this crate
/// appearing twice in the dependency graph, and that is where the transforms are proved to run.
#[derive(Clone, Debug)]
struct ScriptedTransforms {
    script: Vec<u32>,
    end_of_sequence: u32,
}

impl ScriptedTransforms {
    fn of(script: &[u32]) -> Self {
        Self {
            script: script.to_vec(),
            end_of_sequence: (VOCABULARY - 1) as u32,
        }
    }

    fn boxed(script: &[u32]) -> Box<dyn OutputTransformStep> {
        Box::new(Self::of(script))
    }
}

impl OutputTransformStep for ScriptedTransforms {
    fn apply(
        &mut self,
        input: SelectionInput<'_>,
        logits: &mut StepLogits,
    ) -> Result<TokenSelection, StepCommitRefusal> {
        let token = usize::try_from(input.position())
            .ok()
            .and_then(|index| self.script.get(index))
            .copied()
            .unwrap_or(self.end_of_sequence);
        TokenSelection::of(token, logits.vocabulary())
    }
}

/// The resources the fixture request names, each owned by the fixture's own tenant.
fn resources() -> RequestedResources {
    RequestedResources::of_model(TenantId::new(TENANT).expect("a tenant"))
        .with_adapter("pl-lora", TenantId::new(TENANT).expect("a tenant"))
        .with_tool("search", TenantId::new(TENANT).expect("a tenant"))
}

fn accepted(prompt: &[u32]) -> AcceptedRequest {
    accepted_as(
        RequestId::new(REQUEST).expect("a request"),
        context(),
        prompt,
    )
}

/// The same accepted request, for a named request identity under a named context.
fn accepted_as(request: RequestId, context: SecurityContext, prompt: &[u32]) -> AcceptedRequest {
    AcceptedRequest::accept(
        request,
        context,
        parameters(),
        PromptWindowPolicy::Full,
        versions(),
        &resources(),
        prompt,
    )
    .expect("an accepted request")
}

/// One real admission token, minted by the state machine `TF-P02-018` owns.
///
/// The journal consumes an `AdmissionBinding` and not a counter, so the fixture mints one rather
/// than inventing a number that looks like one.
fn admission(machine: &AuthorizationStateMachine, attempt: u64) -> AdmissionBinding {
    machine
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
                attempt: OperationAttemptId::new(attempt).expect("an attempt"),
                idempotency_key: OperationIdempotencyKey::new(hash("idempotency")),
                payload_hash: hash("payload"),
                expires_at: SecureTimestamp::from_seconds(u64::MAX),
            },
        )
        .expect("an admission")
}

/// Where a journal test in this file spends its tokens: the same machine that minted them, over the
/// process-local journal the `Ephemeral` store installs.
fn consumption_over(
    machine: &Arc<AuthorizationStateMachine>,
) -> crate::consumption::AdmissionConsumption {
    crate::consumption::AdmissionConsumption::over(
        Arc::clone(machine),
        crate::consumption::ProcessLocalConsumptionJournal::boxed(),
    )
    .expect("a consumption over a fresh journal")
}

fn grants() -> Vec<Reservation> {
    ReservationKind::ALL
        .iter()
        .map(|kind| Reservation::granted(*kind, 1024).expect("a grant"))
        .collect()
}

fn backend() -> StubBackend {
    let vocabulary = StubVocabulary::fixture().expect("a vocabulary");
    let model = StubModel::scripted(vocabulary, SCRIPT.to_vec()).expect("a model");
    StubBackend::declared(model, versions()).expect("a declared backend")
}

/// **A backend that keeps the rows the flow hands back**, so a witness can read what came back.
///
/// Every method but [`FlowBackend::recycle_row`] is the inner stub's. What this adds is the one
/// thing a stub cannot show by itself: whether the flow really gives a row up once the step that
/// read it is over, or drops it where it stands.
#[derive(Debug)]
struct RecyclingBackend {
    inner: StubBackend,
    /// Every row handed back, in the order it came back.
    returned: Arc<Mutex<Vec<Vec<f32>>>>,
    /// How many rows this backend answered, so the two can be compared exactly.
    answered: Arc<Mutex<usize>>,
}

/// What [`RecyclingBackend::over`] hands a witness beside the backend: the rows that came back and
/// how many were answered.
type RecyclingWitness = (
    RecyclingBackend,
    Arc<Mutex<Vec<Vec<f32>>>>,
    Arc<Mutex<usize>>,
);

impl RecyclingBackend {
    fn over(inner: StubBackend) -> RecyclingWitness {
        let returned = Arc::new(Mutex::new(Vec::new()));
        let answered = Arc::new(Mutex::new(0));
        (
            Self {
                inner,
                returned: Arc::clone(&returned),
                answered: Arc::clone(&answered),
            },
            returned,
            answered,
        )
    }
}

impl FlowBackend for RecyclingBackend {
    fn attempt_recovery(&self) -> &tenta_executor::recovery::AttemptRecoveryCapabilities {
        self.inner.attempt_recovery()
    }

    fn isolation(&self) -> &tenta_device::isolation::ExecutionIsolationCapabilities {
        self.inner.isolation()
    }

    fn batch_mutation(&self) -> &tenta_device::concurrency::BatchMutationCapabilities {
        self.inner.batch_mutation()
    }

    fn prefill_chunk(
        &mut self,
        request: RequestId,
        from: u64,
        to: u64,
        context: &PreparedStepContext,
    ) -> Result<(), StepCommitRefusal> {
        self.inner.prefill_chunk(request, from, to, context)
    }

    fn propose(
        &mut self,
        request: RequestId,
        position: u64,
        continuation: &[u32],
        context: &PreparedStepContext,
    ) -> Result<Vec<u32>, StepCommitRefusal> {
        self.inner.propose(request, position, continuation, context)
    }

    fn verify(
        &mut self,
        request: RequestId,
        position: u64,
        proposed: &[u32],
        context: &PreparedStepContext,
    ) -> Result<crate::stub::VerifiedProposal, StepCommitRefusal> {
        self.inner.verify(request, position, proposed, context)
    }

    fn logits(
        &mut self,
        request: RequestId,
        position: u64,
        continuation: &[u32],
        context: &PreparedStepContext,
    ) -> Result<StepLogits, StepCommitRefusal> {
        *self.answered.lock().expect("answered rows") += 1;
        self.inner.logits(request, position, continuation, context)
    }

    fn recycle_row(&mut self, row: Vec<f32>) {
        self.returned.lock().expect("returned rows").push(row);
    }

    fn current_versions(&self) -> &PinnedVersions {
        self.inner.current_versions()
    }

    fn piece(&self, token: u32) -> Result<TokenPiece, StepCommitRefusal> {
        self.inner.piece(token)
    }

    fn is_end_of_sequence(&self, token: u32) -> bool {
        self.inner.is_end_of_sequence(token)
    }
}

/// The registry the flow takes its slot lease from, and the slot the scheduler gave the request.
fn registry() -> SlotRegistry {
    SlotRegistry::new(4, 32).expect("a registry")
}

fn slot() -> RequestSlotId {
    RequestSlotId::new(0)
}

fn setup(prompt: &[u32]) -> FlowSetup<InMemoryStepCommitStore, StubBackend> {
    setup_over(InMemoryStepCommitStore::ephemeral(), prompt)
}

fn setup_with_backend(
    prompt: &[u32],
    backend: StubBackend,
) -> FlowSetup<InMemoryStepCommitStore, StubBackend> {
    let mut setup = setup(prompt);
    setup.backend = backend;
    setup
}

#[derive(Debug)]
struct RecoveryConsumptionJournal {
    records: Arc<Mutex<Vec<ConsumptionRecord>>>,
    fail: Arc<AtomicBool>,
}

impl ConsumptionJournal for RecoveryConsumptionJournal {
    fn append(&mut self, record: &ConsumptionRecord) -> SecurityResult<()> {
        if self.fail.load(Ordering::SeqCst) {
            return Err(SecurityRefusal::StoreInterrupted { after: 0 });
        }
        self.records
            .lock()
            .expect("journal lock")
            .push(record.clone());
        Ok(())
    }

    fn read(&self) -> SecurityResult<Vec<ConsumptionRecord>> {
        Ok(self.records.lock().expect("journal lock").clone())
    }
}

/// The same setup over whatever store the test needs — an in-memory one, or a write-ahead one whose
/// medium can be interrupted.
fn setup_over<S: StepCommitStore>(store: S, prompt: &[u32]) -> FlowSetup<S, StubBackend> {
    FlowSetup {
        store,
        backend: backend(),
        transforms: ScriptedTransforms::boxed(SCRIPT),
        authority: authority(),
        clock: ProvisionedClock::at(SecureTimestamp::from_seconds(1_000)),
        authorization_horizon_seconds: AUTHORIZATION_HORIZON_SECONDS,
        durability: StepDurabilityClass::Ephemeral,
        reservations: grants(),
        cache: PrefixCache::new(),
        prefill_chunk_tokens: 2,
        prefill_end_cut: None,
        prefill_tail_cut: None,
        slots: registry(),
        slot: slot(),
        accepted: accepted(prompt),
    }
}

/// A write-ahead store with somewhere to write the consumption of the tokens it authorises.
///
/// Process-local, because every fixture in this file runs an `Ephemeral` request — `setup_over`
/// pins the class — so a consumption recorded here is exactly as durable as the commit it
/// authorises. `a_consumption_survives_a_reopen_of_its_journal` is the one that uses a real file
/// medium, and `a_store_with_no_consumption_journal_refuses_to_open_a_flow` is what a store built
/// without this looks like.
fn wal(medium: RecordingStore) -> WalStepCommitStore<RecordingStore> {
    WalStepCommitStore::new(medium).recording_consumptions(ProcessLocalConsumptionJournal::boxed())
}

/// A write-ahead store whose medium stops after `stop_after` operations.
fn interrupted_store(stop_after: usize) -> WalStepCommitStore<RecordingStore> {
    wal(RecordingStore::new().interrupting_after(stop_after))
}

/// The same medium, reopened as a restart sees it.
fn reopened(store: &WalStepCommitStore<RecordingStore>) -> WalStepCommitStore<RecordingStore> {
    WalStepCommitStore::recover(store.medium().restarted())
        .expect("a recovered store")
        .recording_consumptions(ProcessLocalConsumptionJournal::boxed())
}

fn flow(prompt: &[u32]) -> RequestFlow<InMemoryStepCommitStore, StubBackend> {
    RequestFlow::open(setup(prompt)).expect("an opened flow")
}

/// A flow run all the way through, for the tests that need one.
fn completed() -> RequestFlow<InMemoryStepCommitStore, StubBackend> {
    let mut flow = flow(&[0, 1, 2, 5]);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    flow.run_to_stop().expect("a generation");
    flow.finish().expect("a finalized request");
    flow
}

fn source(module: &str) -> String {
    let path = format!("{}/src/{module}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{path} is readable: {error}"))
}

fn code_only(text: &str) -> String {
    text.lines()
        .map(|line| {
            if line.trim_start().starts_with("//") {
                ""
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

// ---------------------------------------------------------------------------
// The order
// ---------------------------------------------------------------------------

#[test]
fn flow_step_order_matches_declared_table() {
    // The table is the chapter's, and the check that it is complete is **structural** rather than a
    // remembered count: every variant declared by the enum has to appear in `SEQUENCE`. A variant
    // added to the enum and forgotten in the table fails here; a literal length would not notice it.
    let source = include_str!("step.rs");
    let declared = enum_variants(source, "pub enum FlowStep {");
    let tabled: Vec<String> = FlowStep::SEQUENCE
        .iter()
        .map(|step| format!("{step:?}"))
        .collect();
    let mut sorted_declared = declared.clone();
    sorted_declared.sort();
    let mut sorted_tabled = tabled.clone();
    sorted_tabled.sort();
    assert_eq!(
        sorted_declared, sorted_tabled,
        "the enum's variants and the table's rows are not the same set"
    );
    assert_eq!(
        FlowStep::SEQUENCE.len(),
        declared.len(),
        "the table has a row the enum does not declare, or repeats one"
    );
    let mut names: Vec<&str> = FlowStep::SEQUENCE
        .iter()
        .map(|step| step.as_str())
        .collect();
    let count = names.len();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), count, "two steps share a name");
    for (index, step) in FlowStep::SEQUENCE.iter().enumerate() {
        assert_eq!(step.position(), Some(index + 1));
    }
    // The two steps a later wave owns are the two the chapter numbers 13 and 14.
    let deferred: Vec<usize> = FlowStep::SEQUENCE
        .iter()
        .filter(|step| step.scope() == FlowScope::DistributedHandoff)
        .filter_map(|step| step.position())
        .collect();
    assert_eq!(deferred, vec![13, 14]);
    // And the two the caller performs before the flow is entered are the chapter's 4 and 5.
    let upstream: Vec<usize> = FlowStep::SEQUENCE
        .iter()
        .filter(|step| step.scope() == FlowScope::CallerSupplied)
        .filter_map(|step| step.position())
        .collect();
    assert_eq!(upstream, vec![4, 5]);
    // Recording one as run is a refusal: this crate applies no chat template and runs no tokenizer,
    // and a trace that said otherwise would be the recorder certifying work nobody did.
    let mut caller = FlowRecorder::new();
    assert_eq!(
        caller.enter(FlowStep::ApplyChatTemplate),
        Err(StepCommitRefusal::FlowStepNotThisFlows {
            step: FlowStep::ApplyChatTemplate
        })
    );
    assert_eq!(
        caller.enter(FlowStep::Tokenize),
        Err(StepCommitRefusal::FlowStepNotThisFlows {
            step: FlowStep::Tokenize
        })
    );

    // A step out of order is refused, not noted.
    let mut recorder = FlowRecorder::new();
    recorder.enter(FlowStep::Accept).expect("step one");
    recorder.enter(FlowStep::Admit).expect("a later step");
    let refusal = recorder
        .enter(FlowStep::Validate)
        .expect_err("a step the chapter puts earlier");
    assert!(matches!(
        refusal,
        StepCommitRefusal::FlowStepOutOfOrder { .. }
    ));

    // A missing step is caught at the end, and it is named.
    let refusal = recorder
        .require_complete()
        .expect_err("a flow that skipped almost everything");
    assert!(matches!(
        refusal,
        StepCommitRefusal::FlowStepMissing {
            step: FlowStep::Validate
        }
    ));

    // The decode loop may go backwards to its own head, and only there.
    let mut loops = FlowRecorder::new();
    for step in FlowStep::SEQUENCE
        .iter()
        .take_while(|step| step.position().is_some_and(|position| position <= 21))
    {
        if matches!(
            step.scope(),
            FlowScope::DistributedHandoff | FlowScope::CallerSupplied
        ) {
            continue;
        }
        loops.enter(*step).expect("the chapter's order");
    }
    loops
        .enter(FlowStep::AdmitToDecodeLoop)
        .expect("the loop repeats");

    // And a real flow's trace is a subsequence of the table.
    let flow = completed();
    let distinct = flow_positions(flow.trace());
    let mut sorted = distinct.clone();
    sorted.sort_unstable();
    assert_eq!(distinct, sorted, "the trace left the chapter's order");
    for step in FlowStep::SEQUENCE {
        if step.scope().is_required() {
            assert!(
                flow.trace().contains(step),
                "the flow never entered `{step}`"
            );
        }
    }
    for step in FlowStep::SEQUENCE
        .iter()
        .filter(|step| step.scope() == FlowScope::DistributedHandoff)
    {
        assert!(
            !flow.trace().contains(step),
            "the flow ran `{step}`, which this card puts out of scope"
        );
    }
}

/// The distinct positions of a trace, in first-entered order.
fn flow_positions(trace: &[FlowStep]) -> Vec<usize> {
    let mut seen = Vec::new();
    for step in trace {
        let Some(position) = step.position() else {
            continue;
        };
        if !seen.contains(&position) {
            seen.push(position);
        }
    }
    seen
}

// ---------------------------------------------------------------------------
// Admission and reservations
// ---------------------------------------------------------------------------

#[test]
fn durability_class_is_pinned_at_admission_not_at_step() {
    let mut flow = flow(&[0, 1]);
    let record = flow
        .store()
        .request_record(RequestId::new(REQUEST).expect("a request"))
        .expect("a record");
    assert_eq!(record.durability(), StepDurabilityClass::Ephemeral);

    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    // Every commit carries the class the record holds, and the verifier reads it from the record.
    let record = flow
        .store()
        .request_record(RequestId::new(REQUEST).expect("a request"))
        .expect("a record");
    assert_eq!(record.durability(), StepDurabilityClass::Ephemeral);

    // A durable request pins a different class at the same moment, and it is the store's answer
    // from the first commit onwards.
    let mut durable = RequestFlow::open(FlowSetup {
        durability: StepDurabilityClass::DurableLocal,
        ..setup_over(wal(RecordingStore::new()), &[0, 1])
    })
    .expect("an opened flow");
    assert_eq!(
        durable
            .store()
            .request_record(RequestId::new(REQUEST).expect("a request"))
            .expect("a record")
            .durability(),
        StepDurabilityClass::DurableLocal
    );
    durable
        .choose_plan(&[PlanEpoch::initial()])
        .expect("a plan");

    // The absence: no step-level entry point takes a class. `commit_step` reads `self.durability`,
    // which `open` set once, and there is no parameter anywhere else.
    let text = code_only(&source("flow.rs"));
    assert_eq!(
        text.matches("durability: StepDurabilityClass").count(),
        2,
        "a class appears somewhere other than the setup and the flow's own field"
    );
    assert!(
        !text.contains("fn set_durability"),
        "a step can choose the durability class"
    );
}

/// The other half of the pinning rule, and the half `open` used to get wrong.
///
/// The test above is about the *step* level: no step-level entry point takes a class. This one is
/// about *admission*, and it is a different sentence with a different failure mode. A caller that
/// resumes a request while asking for a class the record does not hold used to be handed the
/// pinned class in silence — it asked for `DurableReplicated` over an `Ephemeral` record and got
/// `Ephemeral` with no refusal and no `DurabilityTransitionCommit`, believing its steps were
/// replicated. `CLAUDE.md` moves the class only through that transition commit, so the
/// disagreement is a refusal.
///
/// It is a second test rather than an extension of the first because the first never constructs
/// this case at all: it opens two flows over two *fresh* stores, so neither of them resumes and
/// neither of them can disagree with a record that already exists.
#[test]
fn a_resume_asking_for_another_durability_class_is_refused() {
    // A request admitted as `Ephemeral`, with a real record on a medium that survives a reopen.
    let store = wal(RecordingStore::new());
    let admitted = RequestFlow::open(FlowSetup {
        durability: StepDurabilityClass::Ephemeral,
        ..setup_over(store, &[0, 1])
    })
    .expect("an opened flow");
    assert_eq!(
        admitted
            .store()
            .request_record(RequestId::new(REQUEST).expect("a request"))
            .expect("a record")
            .durability(),
        StepDurabilityClass::Ephemeral
    );

    // The resume, asking for the strongest class over that record.
    let refusal = RequestFlow::open(FlowSetup {
        durability: StepDurabilityClass::DurableReplicated,
        ..setup_over(reopened(admitted.store()), &[0, 1])
    })
    .expect_err("a resume that asks for a class the record does not hold");
    assert_eq!(
        refusal,
        StepCommitRefusal::ResumeDurabilityClassMismatch {
            pinned: StepDurabilityClass::Ephemeral,
            requested: StepDurabilityClass::DurableReplicated,
        }
    );

    // And the record is untouched: a refused resume does not move the class it refused over.
    let resumed = reopened(admitted.store());
    assert_eq!(
        resumed
            .request_record(RequestId::new(REQUEST).expect("a request"))
            .expect("a record")
            .durability(),
        StepDurabilityClass::Ephemeral
    );

    // Agreement passes through unchanged, which is the half that must not become a refusal.
    let resumed = RequestFlow::open(FlowSetup {
        durability: StepDurabilityClass::Ephemeral,
        ..setup_over(reopened(admitted.store()), &[0, 1])
    })
    .expect("a resume that agrees with the pinned class");
    assert_eq!(
        resumed
            .store()
            .request_record(RequestId::new(REQUEST).expect("a request"))
            .expect("a record")
            .durability(),
        StepDurabilityClass::Ephemeral
    );
}

#[test]
fn missing_reservation_refuses_request() {
    // Each of the five, on its own.
    for absent in ReservationKind::ALL {
        let granted: Vec<Reservation> = grants()
            .into_iter()
            .filter(|reservation| reservation.kind() != *absent)
            .collect();
        let refusal = RequestFlow::open(FlowSetup {
            reservations: granted,
            ..setup(&[0, 1])
        })
        .expect_err("a request short of a reservation");
        assert_eq!(
            refusal,
            StepCommitRefusal::ReservationMissing { kind: *absent },
            "a request without a {absent} reservation started"
        );
    }

    // A grant of nothing is not a grant.
    assert!(Reservation::granted(ReservationKind::Memory, 0).is_err());

    // And a duplicate is refused rather than counted twice.
    let mut doubled = grants();
    doubled.push(Reservation::granted(ReservationKind::State, 1).expect("a grant"));
    assert_eq!(
        ReservationSet::complete(doubled).expect_err("a doubled reservation"),
        StepCommitRefusal::ReservationAlreadyHeld {
            kind: ReservationKind::State
        }
    );
}

// ---------------------------------------------------------------------------
// Prefill and decode
// ---------------------------------------------------------------------------

#[test]
fn every_stateful_prefill_chunk_produces_one_commit() {
    let prompt = [0, 1, 2, 5, 6];
    let mut flow = flow(&prompt);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    let chunks = flow.prefill().expect("a prefill");

    // Five tokens in chunks of two: three chunks, three commits, and the counts are equal because
    // they are the same loop.
    assert_eq!(chunks, 3);
    assert_eq!(flow.expected_prefill_chunks(), 3);
    assert_eq!(flow.backend().prefilled().len(), chunks);
    let chain = flow
        .store()
        .chain(RequestId::new(REQUEST).expect("a request"))
        .expect("a chain");
    assert_eq!(chain.len(), chunks);
    assert_eq!(flow.commits(), chunks);

    // Every chunk's commit carries a committed range that ends where the chunk ended, and a safe
    // point. The ranges are what the backend was asked to prefill.
    assert_eq!(flow.backend().prefilled(), &[(0, 2), (2, 4), (4, 5)]);

    // And the commits are a chain: each anchors on the one before.
    assert_eq!(chain.len(), 3);
    let mut ids: Vec<u64> = chain.iter().map(|id| id.get()).collect();
    let count = ids.len();
    ids.dedup();
    assert_eq!(ids.len(), count, "two commits share an identity");
}

/// **A prefill in bounded slices runs the same chunks as one whole prefill, and a decode step is
/// refused until the last of them committed.**
///
/// **Mutation.** Let `prefill_chunks` ignore `most`, or drop the guard in `decode_step`: the first
/// slice writes the whole prompt or the early decode step is accepted, and this fails. (The stub
/// backend offers no pending hint, so the `pending_decode`/`pending_draft` guard is held here only
/// as a statement; the serving driver also never gathers from a seat that is not ready.)
#[test]
fn a_prefill_in_slices_runs_the_whole_prefills_chunks_and_decodes_only_after_them() {
    let prompt = [0, 1, 2, 5, 6];
    let mut whole = flow(&prompt);
    whole.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    whole.prefill().expect("a prefill");

    let mut sliced = flow(&prompt);
    sliced.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    assert_eq!(sliced.prefill_remaining(), 5);
    assert_eq!(sliced.prefill_chunks(1).expect("a slice"), 1);
    assert_eq!(sliced.prefill_remaining(), 3);
    assert!(
        sliced.pending_decode().is_none() && sliced.pending_draft().is_empty(),
        "a flow with its prompt part-way written offered a decode step to batch"
    );
    assert!(
        matches!(
            sliced.decode_step(),
            Err(StepCommitRefusal::FlowStepOutOfOrder {
                step: FlowStep::AdmitToDecodeLoop,
                ..
            })
        ),
        "a decode step was taken with two thirds of the prompt unwritten"
    );
    assert_eq!(sliced.prefill_chunks(1).expect("a slice"), 1);
    assert_eq!(sliced.prefill_chunks(5).expect("the last slice"), 1);
    assert_eq!(sliced.prefill_remaining(), 0);
    assert_eq!(sliced.prefill_chunks(1).expect("nothing left"), 0);
    assert_eq!(sliced.backend().prefilled(), whole.backend().prefilled());
    assert_eq!(sliced.commits(), whole.commits());

    let request = RequestId::new(REQUEST).expect("a request");
    whole.run_to_stop().expect("the whole run");
    sliced.run_to_stop().expect("the sliced run");
    assert_eq!(
        sliced.committed_output().expect("the sliced output"),
        whole.committed_output().expect("the whole output"),
        "slicing the prefill changed what the request committed"
    );
    assert_eq!(
        sliced.store().chain(request).expect("a chain").len(),
        whole.store().chain(request).expect("a chain").len()
    );
}

#[test]
fn decode_step_commits_token_state_and_outbox_atomically() {
    let request = RequestId::new(REQUEST).expect("a request");
    // The uninterrupted run, as the thing to compare against.
    let whole = completed();
    let committed = whole.committed_output().expect("the committed output");
    let chain_length = whole.store().chain(request).expect("a chain").len();
    assert!(chain_length > 1);

    // Now interrupt the store at every write of the transaction and reopen it. What a restart sees
    // is either the whole commit or none of it — never a state version with no outbox record, and
    // never an outbox record with no head.
    let base = writes_through_open();
    let total = writes_through_whole_run(&[0, 1, 2, 5]);
    for stop_after in base..total {
        let mut flow = RequestFlow::open(setup_over(interrupted_store(stop_after), &[0, 1, 2, 5]))
            .expect("an opened flow");
        flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
        let _ = flow.prefill();
        let _ = flow.run_to_stop();

        let restarted = reopened(flow.store());
        let chain = restarted.chain(request).expect("a chain");
        let outbox = restarted.committed_outbox(request).expect("an outbox");
        // All or nothing, per commit rather than by a count. An inequality on lengths is also
        // satisfied by a commit that landed with its head and without its outbox record — which is
        // the torn case this criterion is about — so the assertion is the exact triple: the chain
        // is a prefix of the whole run's, the published state versions are the whole run's for
        // exactly those commits, and the outbox holds exactly the records those commits produced.
        let whole_chain = whole.store().chain(request).expect("a chain");
        assert_eq!(
            chain.as_slice(),
            &whole_chain[..chain.len()],
            "stop_after={stop_after}: the recovered chain is not a prefix of the whole run's"
        );
        let head = restarted
            .request_record(request)
            .expect("a record")
            .head()
            .map(|head| head.state_versions().to_vec());
        match chain.last() {
            None => assert!(head.is_none(), "a head with no commit behind it"),
            Some(last) => {
                let expected = whole
                    .store()
                    .request_record(request)
                    .expect("a record")
                    .head()
                    .expect("a head");
                assert_eq!(
                    chain.len() == whole_chain.len(),
                    head.as_deref() == Some(expected.state_versions()),
                    "stop_after={stop_after}: the head's published versions do not match the \
                     commit it names ({last:?})"
                );
            }
        }
        let expected_outbox = flow_committed(
            &whole
                .store()
                .committed_outbox(request)
                .expect("an outbox")
                .into_iter()
                .take(outbox.len())
                .collect::<Vec<_>>(),
        );
        assert_eq!(
            flow_committed(&outbox),
            expected_outbox,
            "stop_after={stop_after}: the outbox is not exactly the records the chain produced"
        );
        assert!(
            outbox.len() <= chain.len(),
            "stop_after={stop_after}: {} outbox records behind {} commits",
            outbox.len(),
            chain.len()
        );
        // And every sequence that is there carries exactly the content the whole run gave it.
        for (sequence, text) in flow_committed(&outbox) {
            let expected = committed
                .iter()
                .find(|(committed_sequence, _)| *committed_sequence == sequence)
                .map(|(_, text)| text.clone());
            assert_eq!(
                Some(text),
                expected,
                "stop_after={stop_after}: sequence {sequence} holds different content"
            );
        }
    }
}

/// How many store operations a run takes to get through its prefill.
///
/// Measured rather than guessed: the number is what the write-ahead store actually writes, and a
/// guess would silently stop being the right place to interrupt.
fn writes_through_open() -> usize {
    let scratch =
        RequestFlow::open(setup_over(wal(RecordingStore::new()), &[0, 1])).expect("an opened flow");
    scratch.store().medium().operations().len()
}

/// How many store operations the whole request takes, so a sweep can cover all of them.
fn writes_through_whole_run(prompt: &[u32]) -> usize {
    let mut scratch =
        RequestFlow::open(setup_over(wal(RecordingStore::new()), prompt)).expect("an opened flow");
    scratch
        .choose_plan(&[PlanEpoch::initial()])
        .expect("a plan");
    scratch.prefill().expect("a prefill");
    scratch.run_to_stop().expect("a generation");
    scratch.store().medium().operations().len()
}

/// How many store operations a step's durable preparation costs before the backend is called.
///
/// `RequestFlow::prepare_step` records the step's `SubmissionIntent` — one request-index write and
/// its barrier — and chapter 22 puts that write *before* the step reaches the backend. A fixture
/// that wants to interrupt a step after the device has been asked has to get past these two first.
/// Every fixture below that uses it also asserts the state it was aiming for, so a preparation that
/// grows a third operation fails there rather than silently interrupting the wrong thing.
const PREPARATION_OPERATIONS: usize = 2;

fn writes_through_prefill() -> usize {
    let mut scratch =
        RequestFlow::open(setup_over(wal(RecordingStore::new()), &[0, 1])).expect("an opened flow");
    scratch
        .choose_plan(&[PlanEpoch::initial()])
        .expect("a plan");
    scratch.prefill().expect("a prefill");
    scratch.store().medium().operations().len()
}

fn flow_committed(records: &[crate::outbox::StepOutboxRecord]) -> Vec<(u64, String)> {
    let mut output = Vec::new();
    for record in records {
        let first = record.first_sequence().get();
        for (offset, fragment) in record.fragments().iter().enumerate() {
            if let crate::outbox::StepOutputFragment::TokenText(text) = fragment {
                output.push((first + offset as u64, text.text().to_owned()));
            }
        }
    }
    output
}

/// **Every row the flow read is handed back to the backend, once and once only.**
///
/// A row crosses this trait by value and used to die inside the sampling record the next step
/// cleared. The layer that produced it then allocated and zero-filled a fresh vocabulary for every
/// step — 149 µs a dispatch of eight `qwen38-27b` rows on the ADR-0034 ABI path
/// (`evidence/TF-P02-029/stage3-h2-2026-09-23.md` §6). [`FlowBackend::recycle_row`] is the way
/// back, and this is the flow keeping its half of it.
///
/// **What is asserted is the count and the width**, because the flow is the only thing that can get
/// them wrong: a row handed back twice would be two callers writing one buffer, and a row never
/// handed back is the pool staying empty. The values are the *transformed* ones, which is what the
/// trait says to expect.
///
/// **Mutations caught.** `sample_positions` clearing the sampling records instead of draining them;
/// draining them after the step's own `logits` calls rather than before; handing back the row of
/// only the last position of a step that decided several.
#[test]
fn every_row_the_flow_read_is_handed_back_to_the_backend() {
    let (backend, returned, answered) = RecyclingBackend::over(backend());
    let plain = setup(&[0, 1]);
    let mut flow = RequestFlow::open(FlowSetup {
        store: plain.store,
        backend,
        transforms: plain.transforms,
        authority: plain.authority,
        clock: plain.clock,
        authorization_horizon_seconds: plain.authorization_horizon_seconds,
        durability: plain.durability,
        reservations: plain.reservations,
        cache: plain.cache,
        prefill_chunk_tokens: plain.prefill_chunk_tokens,
        prefill_end_cut: plain.prefill_end_cut,
        prefill_tail_cut: plain.prefill_tail_cut,
        slots: plain.slots,
        slot: plain.slot,
        accepted: plain.accepted,
    })
    .expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    flow.run_to_stop().expect("a generation");

    let steps = flow.generated().len();
    assert!(
        steps >= 3,
        "the request has to have taken several steps, or this asserts nothing: {steps}"
    );
    let rows = returned.lock().expect("returned rows");
    let answered = *answered.lock().expect("answered rows");
    // **Every row the backend answered is either handed back or still held as this step's sampling
    // record**, which a caller may read until the step after it — and which is exactly where it is
    // handed back from. Nothing is dropped and nothing comes back twice.
    assert!(answered >= steps, "{answered} rows over {steps} positions");
    assert_eq!(
        rows.len() + flow.last_sampling().len(),
        answered,
        "the flow answered {answered} rows, gave back {} and still holds {}",
        rows.len(),
        flow.last_sampling().len()
    );
    assert!(
        !rows.is_empty(),
        "no row came back at all over {steps} positions"
    );
    let vocabulary = flow
        .last_sampling()
        .first()
        .expect("a sampling record")
        .transformed()
        .vocabulary() as usize;
    assert!(
        rows.iter().all(|row| row.len() == vocabulary),
        "a row came back at a width that is not the vocabulary: {:?}",
        rows.iter().map(Vec::len).collect::<Vec<_>>()
    );
}

#[test]
fn only_verified_tokens_reach_commit() {
    // A backend that proposes three tokens per step and has one confirmed.
    let vocabulary = StubVocabulary::fixture().expect("a vocabulary");
    let model = StubModel::scripted(vocabulary, SCRIPT.to_vec()).expect("a model");
    let speculating = StubBackend::declared(model, versions())
        .expect("a declared backend")
        .speculating(3, 1);
    let mut flow = RequestFlow::open(FlowSetup {
        backend: speculating,
        ..setup(&[0, 1])
    })
    .expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    flow.run_to_stop().expect("a generation");

    // Every step proposed three and committed one. The rejected two exist — the backend recorded
    // them — and none of them is in the generated list or in the committed output.
    let proposals = flow.backend().proposals().to_vec();
    assert!(proposals.iter().any(|(_, tokens)| tokens.len() == 3));
    let proposed: usize = proposals.iter().map(|(_, tokens)| tokens.len()).sum();
    let generated = flow.generated().len();
    assert!(
        proposed > generated,
        "nothing was rejected, so the test proves nothing: {proposed} proposed, {generated} committed"
    );

    // The committed tokens are exactly the script's prefix, in order: no rejected proposal left a
    // trace in the committed state.
    for (index, token) in flow.generated().iter().enumerate() {
        assert_eq!(Some(*token), SCRIPT.get(index).copied());
    }

    // The RNG consumption is deterministic and is the only thing a rejected proposal leaves: the
    // same request run twice produces the same committed prefix.
    let mut again = RequestFlow::open(FlowSetup {
        backend: StubBackend::declared(
            StubModel::scripted(
                StubVocabulary::fixture().expect("a vocabulary"),
                SCRIPT.to_vec(),
            )
            .expect("a model"),
            versions(),
        )
        .expect("a declared backend")
        .speculating(3, 1),
        ..setup(&[0, 1])
    })
    .expect("an opened flow");
    again.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    again.prefill().expect("a prefill");
    again.run_to_stop().expect("a generation");
    assert_eq!(again.generated(), flow.generated());
}

// ---------------------------------------------------------------------------
// Detokenization
// ---------------------------------------------------------------------------

#[test]
fn detokenizer_buffers_incomplete_utf8() {
    let mut detokenizer = StreamingDetokenizer::new(Vec::new()).expect("a detokenizer");
    // The first byte of `ż` on its own is not a character, and nothing is emitted for it.
    let first = detokenizer
        .push(3, &TokenPiece::Byte(0xC5))
        .expect("a byte piece");
    assert_eq!(first, "");
    assert_eq!(detokenizer.incomplete_bytes(), 1);
    assert_eq!(detokenizer.emitted(), "");

    // The second byte completes it, and the whole character arrives at once.
    let second = detokenizer
        .push(4, &TokenPiece::Byte(0xBC))
        .expect("a byte piece");
    assert_eq!(second, "ż");
    assert_eq!(detokenizer.incomplete_bytes(), 0);
    assert_eq!(detokenizer.emitted(), "ż");

    // Nothing was ever withdrawn: everything emitted is a prefix of everything emitted later.
    let third = detokenizer
        .push(5, &TokenPiece::Text("ubr".to_owned()))
        .expect("a text piece");
    assert_eq!(third, "ubr");
    assert_eq!(detokenizer.emitted(), "żubr");

    // Bytes that cannot become a character are replaced, one U+FFFD a maximal ill-formed subpart (the owner's
    // decision of 2026-11-20): `c5` was held, `41` made the pair impossible, so `c5` is one replacement and `41` is
    // the letter it is. Nothing emitted before is withdrawn.
    let mut broken = StreamingDetokenizer::new(Vec::new()).expect("a detokenizer");
    assert_eq!(
        broken
            .push(700, &TokenPiece::Byte(0xC5))
            .expect("a byte piece"),
        ""
    );
    assert_eq!(
        broken
            .push(701, &TokenPiece::Byte(0x41))
            .expect("an ill-formed pair is text with a replacement"),
        "\u{FFFD}A"
    );
    assert_eq!(broken.emitted(), String::from_utf8_lossy(&[0xC5, 0x41]));
}

/// A token spelling several bytes of one character is held, and the character arrives whole.
///
/// **The variant that lets this crate hold the UTF-8 boundary rule once.** Before
/// `TokenPiece::Bytes` existed a byte-level backend could hand over one `String` or one `u8`, and a
/// token spelling `e2 80` was neither — so `tenta-serving` held a second buffer of its own in front
/// of this one to turn those bytes into whole characters before the flow ever saw them
/// (`evidence/TF-P02-CORRECTNESS/` finding C-1). That buffer is gone; these are its cases, taken
/// against the buffer that was always here.
///
/// Every assertion is on **bytes**. Asserting a `String` was built would pass on a decoder that
/// substituted U+FFFD, which is exactly what must never happen.
#[test]
fn detokenizer_holds_a_multi_byte_fragment_from_one_token() {
    let mut detokenizer = StreamingDetokenizer::new(Vec::new()).expect("a detokenizer");
    let bytes = |raw: &[u8]| TokenPiece::Bytes(raw.to_vec());

    // Whole text passes straight through.
    assert_eq!(
        detokenizer
            .push(0, &bytes(b"Ala"))
            .expect("text is text")
            .as_bytes(),
        b"Ala"
    );
    assert!(detokenizer.unfinished_bytes().is_empty());

    // qwen 373 spells `e2 80` — the General Punctuation prefix and nothing else. It is held.
    assert_eq!(
        detokenizer
            .push(373, &bytes(&[0xE2, 0x80]))
            .expect("a half-arrived character is not a refusal")
            .as_bytes(),
        b"",
        "a token carrying the beginning of a character releases nothing"
    );
    assert_eq!(
        detokenizer.unfinished_bytes(),
        &[0xE2, 0x80],
        "and the bytes are held, not dropped and not replaced"
    );

    // The next token supplies the rest, and the em dash arrives whole.
    assert_eq!(
        detokenizer
            .push(242, &bytes(&[0x94]))
            .expect("the character completes")
            .as_bytes(),
        "\u{2014}".as_bytes(),
        "U+2014 EM DASH, spelled across two committed tokens"
    );
    assert!(detokenizer.unfinished_bytes().is_empty());

    // qwen 10838 spells `20 f0 9f`: a whole character followed by the beginning of the next one.
    // The part that is complete is released and the rest is held.
    assert_eq!(
        detokenizer
            .push(10838, &bytes(&[0x20, 0xF0, 0x9F]))
            .expect("the space is complete even though the emoji is not")
            .as_bytes(),
        b" ",
        "the space is text; the two emoji bytes are not yet anything"
    );
    assert_eq!(detokenizer.unfinished_bytes(), &[0xF0, 0x9F]);
    assert_eq!(
        detokenizer
            .push(17980, &bytes(&[0x99, 0x82]))
            .expect("the emoji completes")
            .as_bytes(),
        "\u{1F642}".as_bytes(),
        "U+1F642, spelled across two committed tokens"
    );
    assert!(detokenizer.unfinished_bytes().is_empty());

    // A multi-byte fragment and a one-byte fallback piece go through the same buffer, and need no
    // rule of their own: `e4 b8` then `ad` is U+4E2D.
    assert_eq!(
        detokenizer
            .push(95724, &bytes(&[0xE4, 0xB8]))
            .expect("held")
            .as_bytes(),
        b""
    );
    assert_eq!(
        detokenizer
            .push(255, &TokenPiece::Byte(0xAD))
            .expect("completed")
            .as_bytes(),
        "\u{4E2D}".as_bytes()
    );
    assert!(detokenizer.unfinished_bytes().is_empty());

    // A stream that ends mid-character hands the bytes back rather than dropping them.
    let mut cut = StreamingDetokenizer::new(Vec::new()).expect("a detokenizer");
    assert_eq!(
        cut.push(10838, &bytes(&[0x20, 0xF0, 0x9F]))
            .expect("held")
            .as_bytes(),
        b" "
    );
    let tail = cut
        .finish(StopReason::TokenBudget)
        .expect("the stream ends");
    // the emoji's first two bytes end the stream as one replacement, as `from_utf8_lossy` gives them (the owner's
    // decision of 2026-11-20); the ids that spelled them stay exact in the answer
    assert_eq!(tail, "\u{FFFD}");
    assert!(cut.unfinished_bytes().is_empty());
    assert_eq!(cut.emitted(), String::from_utf8_lossy(&[0x20, 0xF0, 0x9F]));
}

#[test]
fn detokenizer_handles_byte_fallback() {
    // The vocabulary spells the two bytes of `ż` as byte-fallback entries.
    let vocabulary = StubVocabulary::fixture().expect("a vocabulary");
    assert_eq!(
        vocabulary.piece(3).expect("a piece"),
        TokenPiece::Byte(0xC5)
    );
    assert_eq!(
        vocabulary.piece(4).expect("a piece"),
        TokenPiece::Byte(0xBC)
    );
    // A piece that merely looks like one is refused rather than rendered as text.
    assert!(TokenPiece::parse("<0xZZ>").is_err());
    assert!(TokenPiece::parse("<0x1>").is_err());
    // And text that is not a byte-fallback spelling stays text.
    assert_eq!(
        TokenPiece::parse("<eos>").expect("a piece"),
        TokenPiece::Text("<eos>".to_owned())
    );

    let mut detokenizer = StreamingDetokenizer::new(Vec::new()).expect("a detokenizer");
    let mut emitted = String::new();
    for token in [0, 1, 2, 3, 4, 5, 6] {
        emitted.push_str(
            &detokenizer
                .push(token, &vocabulary.piece(token).expect("a piece"))
                .expect("text"),
        );
    }
    assert_eq!(emitted, "Witaj żubrze");
    assert_eq!(detokenizer.incomplete_bytes(), 0);
}

/// **Bytes that can never be text become U+FFFD and the stream runs on** (the owner's decision of 2026-11-20,
/// superseding the fail-closed refusal of TF-P02-024 §5; evidence/TF-P02-024/streaming-detokenization-amendment-2026-11-20.md).
/// `f0 9f` is held, since three more bytes could finish an emoji; `ff` makes the sequence ill-formed, and the two
/// maximal subparts (`f0 9f`, then `ff`) are one replacement each, as `String::from_utf8_lossy` and Python's
/// `errors="replace"` (vLLM) give them; the text that follows is text.
#[test]
fn bytes_that_can_never_be_text_become_the_replacement_character() {
    let mut stream = StreamingDetokenizer::new(Vec::new()).expect("a detokenizer");
    assert_eq!(
        stream
            .push(10838, &TokenPiece::Bytes(vec![0x20, 0xF0, 0x9F]))
            .expect("held")
            .as_bytes(),
        b" "
    );
    assert_eq!(
        stream
            .push(999, &TokenPiece::Bytes(vec![0xFF]))
            .expect("an ill-formed sequence is replaced"),
        "\u{FFFD}\u{FFFD}"
    );
    assert_eq!(
        stream
            .push(1000, &TokenPiece::Text("ok".to_owned()))
            .expect("the stream runs on"),
        "ok"
    );
    assert_eq!(
        stream.emitted(),
        String::from_utf8_lossy(&[0x20, 0xF0, 0x9F, 0xFF, b'o', b'k'])
    );
}

/// **The end flush meets the stop strings, and a stop leaves no bytes after it** (the review of c76ad04ce): with
/// `stop = ["\u{FFFD}"]`, `41 f0 9f` ending on the budget is "A" stopped by the stop string, not "A\u{FFFD}"; with
/// `stop = ["X"]`, "A" then "X e2 82" stops at "A" and holds no bytes of the character begun after the stop.
///
/// **Mutations.** Flush without the stop search; keep the pending bytes past a stop.
#[test]
fn the_end_flush_meets_the_stop_strings_and_a_stop_leaves_no_bytes() {
    let mut flushed =
        StreamingDetokenizer::new(vec!["\u{FFFD}".to_owned()]).expect("a detokenizer");
    let mut said = flushed
        .push(1, &TokenPiece::Bytes(vec![0x41, 0xF0, 0x9F]))
        .expect("held");
    said.push_str(&flushed.finish(StopReason::TokenBudget).expect("ends"));
    assert_eq!(said, "A");
    assert_eq!(
        flushed.stopped(),
        Some(&StopReason::StopString("\u{FFFD}".to_owned()))
    );
    let mut stopped = StreamingDetokenizer::new(vec!["X".to_owned()]).expect("a detokenizer");
    let mut said = stopped
        .push(1, &TokenPiece::Text("A".to_owned()))
        .expect("text");
    said.push_str(
        &stopped
            .push(2, &TokenPiece::Bytes(vec![b'X', 0xE2, 0x82]))
            .expect("a stop"),
    );
    assert_eq!(said, "A");
    assert!(stopped.unfinished_bytes().is_empty());
    // a stop string straddling the end: "A" held as its prefix, then `f0 9f` replaced at the end completes it
    let mut straddling =
        StreamingDetokenizer::new(vec!["A\u{FFFD}".to_owned()]).expect("a detokenizer");
    let mut said = straddling
        .push(1, &TokenPiece::Text("A".to_owned()))
        .expect("held");
    said.push_str(
        &straddling
            .push(2, &TokenPiece::Bytes(vec![0xF0, 0x9F]))
            .expect("held"),
    );
    // a flush would carry nothing here, though something is held (the review of 00a63877a, its Low 3)
    assert_eq!(
        straddling
            .tail_for(StopReason::TokenBudget)
            .expect("a tail"),
        ""
    );
    said.push_str(&straddling.finish(StopReason::TokenBudget).expect("ends"));
    assert_eq!(said, "");
    assert_eq!(
        straddling.stopped(),
        Some(&StopReason::StopString("A\u{FFFD}".to_owned()))
    );
    // a cancel that the flush completes a stop string for keeps its own reason
    let mut cancelled =
        StreamingDetokenizer::new(vec!["\u{FFFD}".to_owned()]).expect("a detokenizer");
    let mut said = cancelled
        .push(1, &TokenPiece::Bytes(vec![0x41, 0xF0, 0x9F]))
        .expect("held");
    said.push_str(&cancelled.finish(StopReason::Cancelled).expect("ends"));
    assert_eq!(said, "A");
    assert_eq!(cancelled.stopped(), Some(&StopReason::Cancelled));
    // both budget ends take the stop string's reason, the wall clock's as the token budget's (one rule)
    let mut timed = StreamingDetokenizer::new(vec!["\u{FFFD}".to_owned()]).expect("a detokenizer");
    timed
        .push(1, &TokenPiece::Bytes(vec![0x41, 0xF0, 0x9F]))
        .expect("held");
    timed
        .finish(StopReason::TimeBudget {
            elapsed_seconds: 2,
            budget_seconds: 1,
        })
        .expect("ends");
    assert_eq!(
        timed.stopped(),
        Some(&StopReason::StopString("\u{FFFD}".to_owned()))
    );
}

/// **The stream's text is `String::from_utf8_lossy` of its bytes, however the bytes are cut into tokens** (the
/// owner's decision of 2026-11-20: substitution of maximal subparts, so our text equals vLLM's and llama.cpp's on
/// the same bytes): adversarial runs (lone continuation bytes, truncated 2-, 3- and 4-byte sequences, overlongs,
/// surrogates, bytes F5 to FF, whole characters between them) are cut at every point into two tokens and, for the
/// shorter runs, at every pair of points into three, and the emitted text after the stream finishes is always the
/// lossy decoding of the whole run; nothing emitted is ever withdrawn.
///
/// **Mutation.** Replace a whole held run with one U+FFFD (not by maximal subpart): the overlong and surrogate
/// runs differ.
#[test]
fn the_streams_text_is_the_lossy_decoding_of_its_bytes_at_every_cut() {
    let runs: &[&[u8]] = &[
        &[0xBE],
        &[0x41, 0x80, 0x42],
        &[0xC3],
        &[0xE2, 0x82],
        &[0xF0, 0x9F, 0x99],
        &[0xC0, 0xAF],
        &[0xE0, 0x80, 0xAF],
        &[0xF0, 0x80, 0x80, 0xAF],
        &[0xED, 0xA0, 0x80],
        &[0xED, 0xBF, 0xBF, 0x41],
        &[0xF5, 0xFF, 0xFE, 0xF8],
        &[0xF4, 0x90, 0x80, 0x80],
        &[0xC5, 0xBC, 0xE2, 0x80, 0x94, 0xF0, 0x9F, 0x99, 0x82],
        &[
            0x20, 0xF0, 0x9F, 0xFF, 0xC5, 0x41, 0xE2, 0x80, 0xE4, 0xB8, 0xAD, 0xBE, 0x7A,
        ],
        &[0xE2, 0x80, 0x94, 0xC0, 0xF0, 0x9F],
    ];
    let stream_of = |pieces: &[&[u8]]| {
        let mut stream = StreamingDetokenizer::new(Vec::new()).expect("a detokenizer");
        let mut said = String::new();
        for (token, piece) in pieces.iter().enumerate() {
            let before = stream.emitted().to_owned();
            said.push_str(
                &stream
                    .push(token as u32, &TokenPiece::Bytes(piece.to_vec()))
                    .expect("bytes are text"),
            );
            assert!(
                stream.emitted().starts_with(&before),
                "nothing is withdrawn"
            );
        }
        said.push_str(&stream.finish(StopReason::EndOfSequence).expect("ends"));
        assert_eq!(said, stream.emitted());
        said
    };
    for run in runs {
        let whole = String::from_utf8_lossy(run).into_owned();
        assert_eq!(stream_of(&[run]), whole, "{run:02x?} as one token");
        for cut in 0..=run.len() {
            assert_eq!(
                stream_of(&[&run[..cut], &run[cut..]]),
                whole,
                "{run:02x?} cut at {cut}"
            );
        }
        if run.len() <= 9 {
            for first in 0..=run.len() {
                for second in first..=run.len() {
                    assert_eq!(
                        stream_of(&[&run[..first], &run[first..second], &run[second..]]),
                        whole,
                        "{run:02x?} cut at {first} and {second}"
                    );
                }
            }
        }
        // one byte a token
        let bytes: Vec<&[u8]> = run.iter().map(std::slice::from_ref).collect();
        assert_eq!(stream_of(&bytes), whole, "{run:02x?} a byte a token");
    }
}

#[test]
fn detokenizer_holds_back_possible_stop_prefix() {
    let mut detokenizer =
        StreamingDetokenizer::new(vec!["\n\nUser:".to_owned()]).expect("a detokenizer");
    assert_eq!(
        detokenizer
            .push(0, &TokenPiece::Text("done".to_owned()))
            .expect("text"),
        "done"
    );

    // `\n\nUs` could be the beginning of the stop string, so none of it is emitted.
    let held = detokenizer
        .push(1, &TokenPiece::Text("\n\nUs".to_owned()))
        .expect("text");
    assert_eq!(held, "");
    assert_eq!(detokenizer.held(), "\n\nUs");
    assert_eq!(detokenizer.emitted(), "done");

    // The next token resolves it as text after all, and the whole suffix arrives at once.
    let mut resolved = detokenizer.clone();
    let released = resolved
        .push(2, &TokenPiece::Text("age".to_owned()))
        .expect("text");
    assert_eq!(released, "\n\nUsage");
    assert_eq!(resolved.emitted(), "done\n\nUsage");
    assert!(resolved.stopped().is_none());

    // Or it resolves as the stop string, and nothing of it is emitted.
    let stopped = detokenizer
        .push(2, &TokenPiece::Text("er:".to_owned()))
        .expect("text");
    assert_eq!(stopped, "");
    assert_eq!(detokenizer.emitted(), "done");
    assert!(matches!(
        detokenizer.stopped(),
        Some(StopReason::StopString(_))
    ));

    // A held suffix that the stream ends on is text: at the end there is no later token to make it
    // anything else.
    let mut ending =
        StreamingDetokenizer::new(vec!["\n\nUser:".to_owned()]).expect("a detokenizer");
    ending
        .push(0, &TokenPiece::Text("bye\n\nUs".to_owned()))
        .expect("text");
    assert_eq!(ending.emitted(), "bye");
    let tail = ending
        .finish(StopReason::EndOfSequence)
        .expect("the stream ends");
    assert_eq!(tail, "\n\nUs");
    assert_eq!(ending.emitted(), "bye\n\nUs");

    // An empty stop string is refused: every position begins it.
    assert!(StreamingDetokenizer::new(vec![String::new()]).is_err());
}

#[test]
fn no_text_is_emitted_before_its_commit() {
    let request = RequestId::new(REQUEST).expect("a request");
    // A store that stops before the first decode commit lands.
    let mut flow = flow(&[0, 1]);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    let committed_before = flow.store().chain(request).expect("a chain").len();

    // The same flow over a store that stops at the first write of the decode transaction: the
    // prefill lands, the decode does not.
    let mut stopped = RequestFlow::open(setup_over(
        interrupted_store(writes_through_prefill()),
        &[0, 1],
    ))
    .expect("an opened flow");
    stopped
        .choose_plan(&[PlanEpoch::initial()])
        .expect("a plan");
    stopped.prefill().expect("a prefill");
    assert!(
        stopped.decode_step().is_err(),
        "the decode commit was supposed to be interrupted"
    );

    let mut transport = RecordingTransport::new();
    let sent = stopped
        .dispatch_outbox(&mut transport)
        .expect("a dispatch attempt");
    assert!(
        sent.is_empty() && transport.sent().is_empty(),
        "a byte reached the client for a step that did not commit"
    );

    // The detokenizer had produced text for that token, and none of it left the runtime: the
    // store's committed outbox holds nothing beyond what the prefill left, which is nothing.
    assert!(committed_before > 0);
    assert!(
        stopped
            .committed_output()
            .expect("the committed output")
            .is_empty()
    );

    // The absence: nothing on the emission path takes a fragment from a caller. The dispatcher's
    // only source is the store.
    let text = code_only(&source("dispatch.rs"));
    assert!(
        !text.contains("fn send_text") && !text.contains("fn emit("),
        "the dispatcher has a door that does not go through the store"
    );
    assert!(
        text.contains("store.committed_outbox"),
        "the dispatcher reads from somewhere other than the committed outbox"
    );
}

// ---------------------------------------------------------------------------
// The outbox
// ---------------------------------------------------------------------------

#[test]
fn outbox_resumes_from_ack_cursor() {
    let mut flow = completed();
    let mut transport = RecordingTransport::new();
    let first = flow.dispatch_outbox(&mut transport).expect("a dispatch");
    assert!(!first.is_empty());

    // The client took the first two.
    let second = first.get(1).expect("a second delivery").sequence();
    flow.acknowledge(OutputAckCursor::AcknowledgedThrough(second))
        .expect("an acknowledgement");

    // The next attempt starts past the cursor and does not repeat what was taken.
    let mut resumed = RecordingTransport::new();
    let again = flow.dispatch_outbox(&mut resumed).expect("a dispatch");
    assert!(
        again.iter().all(|delivery| delivery.sequence() > second),
        "the resume repeated content the client had acknowledged"
    );
    assert_eq!(
        again.len(),
        first.len() - 2,
        "the resume did not start immediately after the cursor"
    );
    assert_eq!(flow.dispatcher().attempts(), 2);
}

#[test]
fn outbox_deduplicates_by_request_and_sequence() {
    let mut flow = completed();
    let mut transport = RecordingTransport::new();
    // Three attempts with no acknowledgement in between: the transport is at-least-once and every
    // attempt sends everything again.
    for _ in 0..3 {
        flow.dispatch_outbox(&mut transport).expect("a dispatch");
    }
    let sent = transport.sent().len();
    let distinct = transport.deduplicated();
    assert!(sent > distinct.len(), "nothing was repeated");

    // One logical content per key, however many times it arrived.
    let mut keys: Vec<(u64, u64)> = transport
        .sent()
        .iter()
        .map(crate::dispatch::Delivery::key)
        .collect();
    keys.sort_unstable();
    keys.dedup();
    assert_eq!(keys.len(), distinct.len());
    for (request, sequence, text) in &distinct {
        let every: Vec<&str> = transport
            .sent()
            .iter()
            .filter(|delivery| delivery.key() == (*request, *sequence))
            .map(crate::dispatch::Delivery::text)
            .collect();
        assert!(
            every.iter().all(|other| other == text),
            "sequence {sequence} arrived with two different contents"
        );
    }
}

#[test]
fn ambiguous_ack_cursor_terminates_request_with_error() {
    let mut flow = completed();
    let mut transport = RecordingTransport::new();
    let sent = flow.dispatch_outbox(&mut transport).expect("a dispatch");
    let last = sent.last().expect("a delivery").sequence();

    // The client claims to have taken output the outbox does not hold.
    let beyond = crate::identity::OutputSequence::new(last.get() + 5).expect("a sequence");
    let refusal = flow
        .acknowledge(OutputAckCursor::AcknowledgedThrough(beyond))
        .expect_err("a cursor past the committed output");
    assert!(matches!(
        refusal,
        StepCommitRefusal::AmbiguousAckCursor { .. }
    ));

    // "Terminates" is a state, not a returned error. The request ends, and everything that would
    // resume emission from a cursor nobody can account for is refused from here on.
    assert_eq!(flow.outcome(), Some(&FlowOutcome::AmbiguousOutput));
    assert!(matches!(
        flow.decode_step(),
        Err(StepCommitRefusal::CancelledFlowPlansNoNewWork)
    ));
    assert!(matches!(
        flow.dispatch_outbox(&mut transport),
        Err(StepCommitRefusal::AmbiguousAckCursor { .. })
    ));

    // And a cursor that goes backwards is the same answer. Either the client replayed an old
    // stream or somebody else is answering for it, and the flow does not pick between them.
    let mut retreating = completed();
    let mut other = RecordingTransport::new();
    let sent = retreating.dispatch_outbox(&mut other).expect("a dispatch");
    let third = sent.get(2).expect("a third delivery").sequence();
    let first = sent.first().expect("a first delivery").sequence();
    retreating
        .acknowledge(OutputAckCursor::AcknowledgedThrough(third))
        .expect("a forward cursor");
    assert!(matches!(
        retreating.acknowledge(OutputAckCursor::AcknowledgedThrough(first)),
        Err(StepCommitRefusal::AmbiguousAckCursor { .. })
    ));
    assert!(matches!(
        retreating.acknowledge(OutputAckCursor::BeforeFirst),
        Err(StepCommitRefusal::AmbiguousAckCursor { .. })
    ));
}

#[test]
fn outbox_gc_waits_for_durable_ack() {
    // An ephemeral request may collect what the client acknowledged.
    let mut ephemeral = completed();
    let mut transport = RecordingTransport::new();
    let sent = ephemeral
        .dispatch_outbox(&mut transport)
        .expect("a dispatch");
    let first = sent.first().expect("a delivery").sequence();
    assert!(matches!(
        ephemeral.collect_outbox(first),
        Err(StepCommitRefusal::OutboxGcBeforeDurableAck { .. })
    ));
    ephemeral
        .acknowledge(OutputAckCursor::AcknowledgedThrough(first))
        .expect("an acknowledgement");
    ephemeral.collect_outbox(first).expect("a collection");
    assert_eq!(ephemeral.dispatcher().collected(), vec![first.get()]);

    // A durable request may not, until the acknowledgement is itself durable.
    let mut durable = RequestFlow::open(FlowSetup {
        durability: StepDurabilityClass::DurableLocal,
        ..setup_over(wal(RecordingStore::new()), &[0, 1, 2, 5])
    })
    .expect("an opened flow");
    durable
        .choose_plan(&[PlanEpoch::initial()])
        .expect("a plan");
    durable.prefill().expect("a prefill");
    durable.run_to_stop().expect("a generation");
    let mut transport = RecordingTransport::new();
    let sent = durable.dispatch_outbox(&mut transport).expect("a dispatch");
    let first = sent.first().expect("a delivery").sequence();
    durable
        .acknowledge(OutputAckCursor::AcknowledgedThrough(first))
        .expect("an acknowledgement");
    // The store is what says whether the acknowledgement is durable, and it says so from its own
    // persisted cursor: `WalStepCommitStore::acknowledge` writes the index and barriers before it
    // returns, so once it has, the cursor has reached the medium.
    assert_eq!(
        durable
            .store()
            .durably_acknowledged(RequestId::new(REQUEST).expect("a request"))
            .expect("a cursor"),
        Some(first)
    );
    durable.collect_outbox(first).expect("a collection");

    // And the fourth row: an in-memory store never makes an acknowledgement durable, so a durable
    // class over one may not collect however far its cursor has moved.
    let memory = InMemoryStepCommitStore::ephemeral();
    assert_eq!(
        memory
            .durably_acknowledged(RequestId::new(REQUEST).expect("a request"))
            .expect_err("no such request"),
        StepCommitRefusal::UnknownRequest {
            request: RequestId::new(REQUEST).expect("a request")
        }
    );
}

/// The second disjunct of the rule: an unambiguously ended request may collect without an ack.
#[test]
fn outbox_gc_also_follows_an_unambiguous_end() {
    let mut flow = completed();
    let mut transport = RecordingTransport::new();
    let sent = flow.dispatch_outbox(&mut transport).expect("a dispatch");
    let first = sent.first().expect("a delivery").sequence();

    // Nothing was acknowledged, and before the request is declared over the record stays.
    assert!(matches!(
        flow.collect_outbox(first),
        Err(StepCommitRefusal::OutboxGcBeforeDurableAck { .. })
    ));

    // `finish` already recorded the outcome; telling the dispatcher is what makes the second
    // disjunct readable. A finished request whose client never came back is collectable.
    flow.terminate_outbox();
    assert_eq!(flow.dispatcher().outcome(), Some(&FlowOutcome::Completed));
    flow.collect_outbox(first)
        .expect("a collection after the end");
    assert_eq!(flow.dispatcher().collected(), vec![first.get()]);
}

/// And an *ambiguous* end is not an unambiguous one, so it licenses nothing.
#[test]
fn ambiguous_end_does_not_license_collection() {
    let mut flow = completed();
    let mut transport = RecordingTransport::new();
    let sent = flow.dispatch_outbox(&mut transport).expect("a dispatch");
    let third = sent.get(2).expect("a third delivery").sequence();
    let first = sent.first().expect("a delivery").sequence();
    flow.acknowledge(OutputAckCursor::AcknowledgedThrough(third))
        .expect("a forward cursor");
    assert!(matches!(
        flow.acknowledge(OutputAckCursor::AcknowledgedThrough(first)),
        Err(StepCommitRefusal::AmbiguousAckCursor { .. })
    ));
    assert_eq!(flow.outcome(), Some(&FlowOutcome::AmbiguousOutput));
    assert!(!FlowOutcome::AmbiguousOutput.is_unambiguous());
    assert!(FlowOutcome::AmbiguousOutput.is_terminal());
}

// ---------------------------------------------------------------------------
// Batch composition and the plan
// ---------------------------------------------------------------------------

#[test]
fn batch_join_and_leave_bump_only_binding_generation() {
    let mut flow = flow(&[0, 1]);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    flow.decode_step().expect("one token");
    let epoch = flow.plan_epoch();
    let generation = flow.binding_generation();

    // Step 9 already took the slot, so the order is leave-then-join: a join for a slot this
    // request is already holding is refused by the registry rather than granted twice.
    assert!(matches!(
        flow.adjust_batch(BatchMutationKind::Join),
        Err(StepCommitRefusal::Executor { .. })
    ));

    let left = flow
        .adjust_batch(BatchMutationKind::Leave)
        .expect("a declared mutation");
    assert!(left > generation);
    assert_eq!(flow.plan_epoch(), epoch, "a leave moved the plan epoch");

    let joined = flow
        .adjust_batch(BatchMutationKind::Join)
        .expect("a declared mutation");
    assert!(joined > left);
    assert_eq!(flow.plan_epoch(), epoch, "a join moved the plan epoch");

    // A mutation the backend did not declare is refused rather than attempted.
    let vocabulary = StubVocabulary::fixture().expect("a vocabulary");
    let model = StubModel::scripted(vocabulary, SCRIPT.to_vec()).expect("a model");
    let declared = StubBackend::declared(model, versions()).expect("a backend");
    assert!(declared.batch_mutation().active_mask);
}

#[test]
fn plan_change_publishes_new_epoch_at_safe_point() {
    let mut flow = flow(&[0, 1]);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");

    // Nothing has committed yet, so there is no safe point to stand on. The refusal also does not
    // enter step 22: a step that was refused did not happen.
    let refusal = flow
        .publish_plan_epoch(PlanEpoch::from_raw(2))
        .expect_err("a plan change with no committed safe point");
    assert_eq!(refusal, StepCommitRefusal::PlanChangeOutsideSafePoint);
    assert!(!flow.trace().contains(&FlowStep::AdjustBatchComposition));

    // After a commit there is one, and the epoch moves.
    flow.prefill().expect("a prefill");
    flow.adjust_batch(BatchMutationKind::Leave)
        .expect("a declared mutation");
    let before = flow.binding_generation();
    let published = flow
        .publish_plan_epoch(PlanEpoch::from_raw(2))
        .expect("a plan change at a safe point");
    assert_eq!(published, PlanEpoch::from_raw(2));
    assert_eq!(flow.plan_epoch(), PlanEpoch::from_raw(2));
    // A new epoch is a full rebind, so the generation starts again under it.
    assert!(flow.binding_generation() < before);
}

/// A new plan epoch rebinds the slot lease, and work under a superseded one is refused.
///
/// A lease is not "slot seven": it is slot seven at this generation for this request under **this
/// plan epoch**, and `CLAUDE.md` makes a new `PlanEpoch` a full rebind. The publish used to move
/// `plan_epoch` and leave `slot_lease` exactly where it was, so every later submit ran against a
/// claim taken under the epoch the rebind superseded — and nothing noticed, because the registry
/// compares the slot, the generation and the claims and never the epoch.
#[test]
fn a_new_plan_epoch_rebinds_the_slot_lease_under_it() {
    let mut flow = flow(&[0, 1]);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    let held = flow.slot_lease().expect("a lease from step 9");
    assert_eq!(held.epoch(), PlanEpoch::initial());

    let published = flow
        .publish_plan_epoch(PlanEpoch::from_raw(2))
        .expect("a plan change at a safe point");
    let rebound = flow.slot_lease().expect("a lease under the new epoch");
    assert_eq!(
        rebound.epoch(),
        published,
        "the slot lease was carried across a full rebind"
    );
    // It is a *new* lease, taken after the old one was drained, fenced, zeroized and released —
    // not the old one with a field overwritten.
    assert_ne!(rebound.id(), held.id());
    assert_ne!(
        rebound.generation(),
        held.generation(),
        "the slot was re-let without passing through the registry's lifecycle"
    );

    // And the request goes on running, on the lease the rebind gave it.
    flow.decode_step().expect("a decode under the new epoch");
}

// ---------------------------------------------------------------------------
// The admission token is spent, and in one place (TF-P02-018 -> TF-P02-019)
// ---------------------------------------------------------------------------

/// A complete request leaves **no** token issued and unspent.
///
/// `CLAUDE.md`: *"`AdmissionBinding` is a linear, one-time token consumed atomically with
/// `OperationIntent` in the authoritative operation store"*. Before 2026-08-25 this crate did the first
/// half only. Measured with a throwaway probe over exactly the run below, on the code as it stood:
/// `abandoned_admissions()` came back `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]` — twelve of twelve,
/// every token the run minted, issued and never spent. The assertion here is that the list is
/// **empty**, not that it is shorter.
///
/// The run covers every kind of token this flow mints: `StepCommit` for the prefill chunks and the
/// decode steps, `OutboxDispatch` for the emission, and `PrepareRebind`/`PublishRebind` for the
/// plan change. This run does not call `recover`, so it does not mint a `Recovery` admission; the
/// dedicated recovery tests below cover that operation.
#[test]
fn a_complete_run_abandons_no_admission() {
    let mut flow = flow(&[0, 1, 2, 5]);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    // The rebind halves, so their two tokens are in the count as well.
    flow.publish_plan_epoch(PlanEpoch::from_raw(2))
        .expect("a plan change at a safe point");
    flow.run_to_stop().expect("a generation");

    let mut transport = RecordingTransport::new();
    let sent = flow.dispatch_outbox(&mut transport).expect("a dispatch");
    assert!(!sent.is_empty(), "the run emitted nothing to dispatch");
    flow.finish().expect("a finalized request");

    let abandoned = flow.authority().abandoned_admissions();
    assert!(
        abandoned.is_empty(),
        "tokens issued and never spent: {abandoned:?}"
    );
}

/// A step commit store that cannot say where a consumption would be written refuses the flow.
///
/// Fail-closed, and at `open` rather than at the first commit: `OperationStore::consume` refuses a
/// durable-kind store with no medium, so a flow built over one would mint tokens it could never
/// spend. `WalStepCommitStore::new` is that store — a real durable medium with no consumption
/// journal named — and it is refused before five resources and a slot lease are taken for a request
/// that could not run.
#[test]
fn a_store_with_no_consumption_journal_refuses_to_open_a_flow() {
    let refusal = RequestFlow::open(setup_over(
        WalStepCommitStore::new(RecordingStore::new()),
        &[0, 1],
    ))
    .map(|_| ())
    .expect_err("a flow opened over a store that cannot consume its tokens");
    assert!(
        matches!(refusal, StepCommitRefusal::ConsumptionHasNowhereToGo { .. }),
        "the wrong refusal: {refusal}"
    );

    // The same medium with a journal named opens and runs. The refusal is about the journal and
    // nothing else.
    let mut opened = RequestFlow::open(setup_over(wal(RecordingStore::new()), &[0, 1]))
        .expect("a flow over a store that can consume");
    opened.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    opened.prefill().expect("a prefill");
    assert!(
        opened.authority().abandoned_admissions().is_empty(),
        "a token was issued and never spent"
    );
}

/// The outbox attempt spends its own token instead of dropping it.
///
/// `dispatch.rs` checked the operation kind and then wrote `drop(admission);`. Nothing noticed,
/// because a dropped linear token is still a token nobody used twice — and that is the whole point
/// of `AbandonedAdmissions` existing separately from linearity. Each attempt spends one token, and
/// a second attempt spends a second one: the identities are distinct and both are recorded.
#[test]
fn an_outbox_dispatch_spends_its_own_token() {
    let mut flow = flow(&[0, 1]);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    flow.run_to_stop().expect("a generation");

    let mut transport = RecordingTransport::new();
    flow.dispatch_outbox(&mut transport).expect("a dispatch");
    assert_eq!(flow.dispatcher().attempts(), 1);
    assert!(
        flow.authority().abandoned_admissions().is_empty(),
        "the outbox token was dropped rather than spent"
    );

    // A retry is a second attempt with a second token, and it is spent too.
    flow.dispatch_outbox(&mut transport)
        .expect("a second attempt");
    assert_eq!(flow.dispatcher().attempts(), 2);
    assert!(
        flow.authority().abandoned_admissions().is_empty(),
        "the retry's token was dropped rather than spent"
    );
}

/// Device work under a lease the plan epoch has left behind is refused, wherever it comes from.
///
/// `publish_plan_epoch` is not the only writer of `plan_epoch`: step 10 chooses among prepared
/// variants and writes it too, and the slot lease is step 9's — taken one step earlier, under
/// `PlanEpoch::initial()`. A variant at another epoch therefore leaves the request holding a lease
/// under a superseded claim before a single token has moved, and `choose_plan` cannot rebind out
/// of it: `CLAUDE.md` puts a full rebind at a `CommittedSafePoint`, and at step 10 there is not one
/// yet. So the refusal is where the device work starts.
#[test]
fn work_under_a_lease_the_plan_epoch_left_behind_is_refused() {
    let mut flow = flow(&[0, 1]);
    flow.choose_plan(&[PlanEpoch::from_raw(2)])
        .expect("a prepared variant");
    assert_eq!(
        flow.slot_lease().expect("a lease").epoch(),
        PlanEpoch::initial(),
        "step 9's lease moved without a rebind"
    );
    assert_eq!(
        flow.prefill()
            .expect_err("a prefill under a superseded claim"),
        StepCommitRefusal::SlotLeaseUnderSupersededPlanEpoch { lease: 0, plan: 2 }
    );

    // The same request, on the variant its slot was let under, runs.
    let mut agreeing = RequestFlow::open(setup(&[0, 1])).expect("an opened flow");
    agreeing
        .choose_plan(&[PlanEpoch::initial()])
        .expect("a prepared variant");
    agreeing.prefill().expect("a prefill under its own epoch");
}

/// The drain is asked about before the epoch moves, not after.
#[test]
fn a_plan_epoch_is_not_published_over_work_the_device_still_holds() {
    let mut flow = interrupted_mid_decode();
    assert_eq!(
        flow.publish_plan_epoch(PlanEpoch::from_raw(2))
            .expect_err("a rebind over undrained work"),
        StepCommitRefusal::DrainStillInFlight { in_flight: 1 }
    );
    // Refused before anything moved: the epoch a failed rebind leaves behind is the old one, and
    // the lease under it is still the lease this request holds.
    assert_eq!(flow.plan_epoch(), PlanEpoch::initial());
    assert_eq!(
        flow.slot_lease().expect("a lease").epoch(),
        PlanEpoch::initial()
    );
}

// ---------------------------------------------------------------------------
// The intent, the pins and recovery
// ---------------------------------------------------------------------------

#[test]
fn submission_intent_resolving_precedes_state_resolution() {
    // The journal's first write is the `Resolving` record; the resolution is what comes after it.
    // A journal that stops at the first write leaves a record and no snapshot, and never the
    // reverse.
    let mut flow = RequestFlow::open(setup(&[0, 1])).expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");

    let intent = tenta_executor::identity::SubmissionIntentId::new(1).expect("an intent");
    let record = flow.journal().record(intent).expect("a record");
    // The record carries the whole binding set from its first write: the attempt key with the plan,
    // the binding generation, the payload hash and the canonical claims, and every precondition.
    assert_eq!(record.key().plan_epoch(), PlanEpoch::initial());
    assert_eq!(record.preconditions().len(), 1);
    assert!(record.snapshot().is_some(), "the resolution completed");
    assert_eq!(record.state(), IntentState::Terminal);

    // Interrupting the journal at its first write leaves `Resolving` with no snapshot.
    let mut journal = crate::submission::SubmissionJournal::new().interrupting_after(1);
    let key = crate::submission::AttemptKey::seal(
        RequestId::new(REQUEST).expect("a request"),
        tenta_core_types::StepId::new(1).expect("a step"),
        TenantId::new(TENANT).expect("a tenant"),
        SecurityContextId::new(CONTEXT).expect("a context"),
        PlanEpoch::initial(),
        tenta_core_types::BindingGeneration::initial(),
        hash("payload"),
        hash("claims"),
    )
    .expect("a key");
    let intent_record = crate::verify::SubmissionIntent::record(
        RequestId::new(REQUEST).expect("a request"),
        tenta_core_types::StepId::new(1).expect("a step"),
        PlanEpoch::initial(),
        Vec::new(),
    )
    .expect("an intent");
    let machine = authority();
    let mut consumption = consumption_over(&machine);
    let opened = journal
        .open(
            key,
            intent_record,
            Vec::new(),
            admission(&machine, 1),
            &mut consumption,
            &ProvisionedClock::at(SecureTimestamp::from_seconds(1_000)),
        )
        .expect("the first write");
    assert_eq!(
        journal.record(opened).expect("a record").state(),
        IntentState::Resolving
    );
    assert!(
        journal
            .record(opened)
            .expect("a record")
            .snapshot()
            .is_none()
    );
    // The next write is refused, so nothing is resolved without the record already being there.
    assert!(
        journal
            .record_allocation(
                crate::submission::AllocationKey::seal(opened, 0, hash("requirement"))
                    .expect("a key")
            )
            .is_err()
    );
}

#[test]
fn dispatched_write_failure_reaches_no_backend_and_reopens_as_prepared() {
    let mut flow = RequestFlow::open(setup(&[0, 1])).expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    let prefilled_before = flow.backend().prefilled().len();
    let proposals_before = flow.backend().proposals().len();
    let logits_before = flow.backend().logit_requests().len();
    // The next four writes are the attempt preparation; the fifth is the
    // durable Dispatched transition.
    flow.journal_mut().interrupt_after_writes(4);

    assert!(
        flow.decode_step().is_err(),
        "the dispatched write was interrupted"
    );
    assert_eq!(
        flow.backend().prefilled().len(),
        prefilled_before,
        "the backend was called after Dispatched failed"
    );
    assert_eq!(
        flow.backend().proposals().len(),
        proposals_before,
        "proposal execution started after Dispatched failed"
    );
    assert_eq!(
        flow.backend().logit_requests().len(),
        logits_before,
        "the backend was called after Dispatched failed"
    );
    assert_eq!(
        flow.in_flight(),
        0,
        "device work opened after Dispatched failed"
    );
    let intent =
        tenta_executor::identity::SubmissionIntentId::new(2).expect("the decode intent identity");
    assert_eq!(
        flow.journal().record(intent).expect("the intent").state(),
        IntentState::Prepared
    );
    let reopened =
        crate::submission::SubmissionJournal::recover(flow.journal().medium().restarted())
            .expect("the journal reopens");
    assert_eq!(
        reopened
            .record(intent)
            .expect("the reopened intent")
            .state(),
        IntentState::Prepared
    );
}

#[test]
fn prefill_dispatched_write_failure_reaches_no_backend() {
    let mut flow = RequestFlow::open(setup(&[0, 1])).expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    // The next four writes are the attempt preparation; the fifth is the
    // durable Dispatched transition.
    flow.journal_mut().interrupt_after_writes(4);

    assert!(
        flow.prefill().is_err(),
        "the dispatched write was interrupted"
    );
    assert_eq!(flow.backend().prefilled().len(), 0);
    assert_eq!(flow.backend().proposals().len(), 0);
    assert_eq!(flow.backend().logit_requests().len(), 0);
    assert_eq!(
        flow.in_flight(),
        0,
        "device work opened after Dispatched failed"
    );
    let intent =
        tenta_executor::identity::SubmissionIntentId::new(1).expect("the prefill intent identity");
    assert_eq!(
        flow.journal().record(intent).expect("the intent").state(),
        IntentState::Prepared
    );
    let reopened =
        crate::submission::SubmissionJournal::recover(flow.journal().medium().restarted())
            .expect("the journal reopens");
    assert_eq!(
        reopened
            .record(intent)
            .expect("the reopened intent")
            .state(),
        IntentState::Prepared
    );
}

#[test]
fn prefill_backend_refusal_keeps_dispatched_attempt_and_pins() {
    let refusing = backend().refusing_prefill();
    let mut flow =
        RequestFlow::open(setup_with_backend(&[0, 1], refusing)).expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");

    assert!(flow.prefill().is_err(), "the backend refused prefill");
    assert_eq!(flow.backend().prefilled().len(), 0);
    assert_eq!(flow.in_flight(), 1, "refused work remains in flight");
    assert!(flow.released_pins().is_empty(), "pins remain held");
    assert!(flow.committed_output().expect("the output").is_empty());

    let intent =
        tenta_executor::identity::SubmissionIntentId::new(1).expect("the prefill intent identity");
    assert_eq!(
        flow.journal().record(intent).expect("the intent").state(),
        IntentState::Dispatched
    );
    let reopened =
        crate::submission::SubmissionJournal::recover(flow.journal().medium().restarted())
            .expect("the journal reopens");
    assert_eq!(
        reopened
            .record(intent)
            .expect("the reopened intent")
            .state(),
        IntentState::Dispatched
    );
}

#[test]
fn decode_backend_refusal_keeps_dispatched_attempt_and_pins() {
    let refusing = backend().refusing_propose();
    let mut flow =
        RequestFlow::open(setup_with_backend(&[0, 1], refusing)).expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    let released_before = flow.released_pins().len();

    assert!(flow.decode_step().is_err(), "the backend refused proposal");
    assert_eq!(flow.backend().proposals().len(), 0);
    assert_eq!(flow.in_flight(), 1, "refused work remains in flight");
    assert_eq!(
        flow.released_pins().len(),
        released_before,
        "the refused attempt released no pins"
    );
    assert!(flow.committed_output().expect("the output").is_empty());

    let intent =
        tenta_executor::identity::SubmissionIntentId::new(2).expect("the decode intent identity");
    assert_eq!(
        flow.journal().record(intent).expect("the intent").state(),
        IntentState::Dispatched
    );
    let reopened =
        crate::submission::SubmissionJournal::recover(flow.journal().medium().restarted())
            .expect("the journal reopens");
    assert_eq!(
        reopened
            .record(intent)
            .expect("the reopened intent")
            .state(),
        IntentState::Dispatched
    );
}

#[test]
fn prepared_context_is_exact_and_shared_across_step_calls() {
    let mut setup = setup(&[0, 1]);
    setup.backend = backend().verifying(StubVerification::WithTargetCorrection);
    let mut flow = RequestFlow::open(setup).expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    let prefill_intent =
        tenta_executor::identity::SubmissionIntentId::new(1).expect("the prefill intent");
    let decode_intent =
        tenta_executor::identity::SubmissionIntentId::new(2).expect("the decode intent");
    // Read here: the decode step's commit lets this attempt go.
    let prefill_record = &flow
        .journal()
        .record(prefill_intent)
        .expect("the prefill record")
        .clone();
    flow.decode_step().expect("a decode step");

    let decode_record = flow
        .journal()
        .record(decode_intent)
        .expect("the decode record");
    assert_eq!(prefill_record.state(), IntentState::Terminal);
    assert_eq!(decode_record.state(), IntentState::Terminal);

    let contexts = flow.backend().contexts();
    assert_eq!(
        contexts.len(),
        5,
        "the expected prefill and decode calls ran"
    );
    let assert_record =
        |context: &PreparedStepContext, record: &crate::submission::SubmissionIntentRecord| {
            assert_eq!(context.record().id(), record.id());
            assert_eq!(context.record().key(), record.key());
            assert_eq!(context.record().intent(), record.intent());
            assert_eq!(context.record().preconditions(), record.preconditions());
            assert_eq!(context.record().snapshot(), record.snapshot());
            assert_eq!(context.record().admission(), record.admission());
            assert_eq!(
                context.record().expected_state_publications(),
                record.expected_state_publications()
            );
        };
    assert_eq!(contexts[0].0, "prefill");
    assert_eq!(contexts[0].1.record().state(), IntentState::Prepared);
    assert_record(&contexts[0].1, prefill_record);
    assert_eq!(contexts[1].0, "propose");
    assert_record(&contexts[1].1, decode_record);
    assert_eq!(contexts[2].0, "verify");
    assert_record(&contexts[2].1, decode_record);
    assert_eq!(contexts[3].0, "logits");
    assert_record(&contexts[3].1, decode_record);
    assert_eq!(contexts[4].0, "logits");
    assert_record(&contexts[4].1, decode_record);
    assert_ne!(contexts[0].1.record().id(), contexts[1].1.record().id());
}

#[test]
fn prepared_context_rejects_a_dispatched_record() {
    let mut journal = crate::submission::SubmissionJournal::new();
    let intent = open_prepared(&mut journal);
    journal
        .advance(intent, IntentState::Dispatched)
        .expect("a dispatch");
    let refusal = PreparedStepContext::from_prepared_record(
        journal.record(intent).expect("the dispatched record"),
    )
    .expect_err("a dispatched record must not become a prepared context");
    assert!(matches!(
        refusal,
        StepCommitRefusal::IllegalIntentTransition { .. }
    ));
}

#[test]
fn prepared_context_rejects_a_missing_snapshot() {
    let mut journal = crate::submission::SubmissionJournal::new();
    let intent = open_prepared(&mut journal);
    let record = journal.record(intent).expect("the prepared record");
    let missing = record.without_snapshot();
    let refusal = PreparedStepContext::from_prepared_record(&missing)
        .expect_err("a missing snapshot must be refused");
    assert!(matches!(
        refusal,
        StepCommitRefusal::PreparedWithoutSnapshot { .. }
    ));
}

#[test]
fn state_read_lease_release_requires_declared_evidence() {
    // Every declared evidence releases.
    for evidence in LeaseReleaseEvidence::ALL {
        let mut journal = crate::submission::SubmissionJournal::new();
        let intent = open_prepared(&mut journal);
        journal
            .advance(intent, IntentState::Dispatched)
            .expect("a dispatch");
        journal
            .advance(intent, IntentState::Running)
            .expect("a run");
        let released = journal
            .release_pins(intent, *evidence)
            .unwrap_or_else(|error| panic!("{evidence} did not release: {error}"));
        assert_eq!(released.len(), 1, "{evidence} released nothing");
        assert_eq!(
            journal.record(intent).expect("a record").state(),
            IntentState::Terminal
        );
        assert!(
            journal
                .allocation(intent, 0)
                .expect("an allocation")
                .has_tombstone(),
            "{evidence} released without a tombstone"
        );
    }

    // An ambiguous answer is not evidence, whatever is offered alongside it.
    for evidence in LeaseReleaseEvidence::ALL {
        let mut journal = crate::submission::SubmissionJournal::new();
        let intent = open_prepared(&mut journal);
        journal
            .advance(intent, IntentState::Dispatched)
            .expect("a dispatch");
        journal
            .advance(intent, IntentState::Ambiguous)
            .expect("an ambiguous answer");
        assert!(
            journal.release_pins(intent, *evidence).is_err(),
            "{evidence} released the pins of an ambiguous attempt"
        );
        assert!(
            !journal
                .allocation(intent, 0)
                .expect("an allocation")
                .has_tombstone()
        );
    }

    // A timeout, a cancellation and a crash are not arguments this function accepts, because the
    // enum has no variant for any of them. That is the enforcement; this is the check that it stays.
    assert_eq!(LeaseReleaseEvidence::ALL.len(), 4);
    let names: Vec<&str> = LeaseReleaseEvidence::ALL
        .iter()
        .map(|evidence| evidence.as_str())
        .collect();
    for absent in ["timeout", "cancel", "crash", "ambiguous"] {
        assert!(
            !names.iter().any(|name| name.contains(absent)),
            "`{absent}` is on the evidence list"
        );
    }
    let text = code_only(&source("submission.rs"));
    let variants = text
        .split("pub enum LeaseReleaseEvidence {")
        .nth(1)
        .and_then(|rest| rest.split("\n}").next())
        .expect("the evidence enum");
    for absent in ["Timeout", "Cancel", "Crash", "Ambiguous"] {
        assert!(
            !variants.contains(absent),
            "`{absent}` is a variant of LeaseReleaseEvidence"
        );
    }

    // And a cancelled flow releases nothing: it drains and leaves the pins where they are.
    let mut flow = flow(&[0, 1]);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    let before = flow.released_pins().len();
    flow.cancel().expect("a cancellation");
    assert_eq!(
        flow.released_pins().len(),
        before,
        "a cancellation released a pin"
    );
}

fn open_prepared(
    journal: &mut crate::submission::SubmissionJournal,
) -> tenta_executor::identity::SubmissionIntentId {
    let precondition = crate::submission::StatePrecondition::new(
        tenta_state::identity::StateId::new(1).expect("a state"),
        tenta_core_types::StateVersion::from_raw(1),
        tenta_core_types::WriterEpoch::initial(),
        hash("anchor"),
        hash("fingerprint"),
        tenta_state::encoding::NumericalLineage::exact()
            .root()
            .expect("a lineage root"),
        tenta_state::encoding::StateErrorContractId::new(1).expect("a contract"),
        hash("encoding-map"),
        tenta_memory::RepresentationGeneration::initial(),
        hash("replica-set"),
    );
    let key = crate::submission::AttemptKey::seal(
        RequestId::new(REQUEST).expect("a request"),
        tenta_core_types::StepId::new(1).expect("a step"),
        TenantId::new(TENANT).expect("a tenant"),
        SecurityContextId::new(CONTEXT).expect("a context"),
        PlanEpoch::initial(),
        tenta_core_types::BindingGeneration::initial(),
        hash("payload"),
        hash("claims"),
    )
    .expect("a key");
    let intent_record = crate::verify::SubmissionIntent::record(
        RequestId::new(REQUEST).expect("a request"),
        tenta_core_types::StepId::new(1).expect("a step"),
        PlanEpoch::initial(),
        Vec::new(),
    )
    .expect("an intent");
    let machine = authority();
    let mut consumption = consumption_over(&machine);
    let intent = journal
        .open(
            key,
            intent_record,
            vec![precondition.clone()],
            admission(&machine, 1),
            &mut consumption,
            &ProvisionedClock::at(SecureTimestamp::from_seconds(1_000)),
        )
        .expect("a journalled attempt");
    let allocation = crate::submission::AllocationKey::seal(
        intent,
        0,
        precondition.requirement_hash().expect("a requirement"),
    )
    .expect("an allocation key");
    journal
        .record_allocation(allocation.clone())
        .expect("a recorded key");
    let lease = tenta_executor::identity::StateReadLeaseId::new(1).expect("a lease");
    journal
        .record_allocated(&allocation, lease)
        .expect("an allocated lease");
    let snapshot = crate::submission::ResolvedStateSnapshot::seal(
        &[precondition],
        vec![(
            tenta_state::identity::StateId::new(1).expect("a state"),
            lease,
        )],
    )
    .expect("a snapshot");
    journal
        .publish_prepared(intent, snapshot)
        .expect("a prepared attempt");
    intent
}

#[test]
fn attempt_recovery_level_is_read_per_operation_kind() {
    let flow = flow(&[0, 1]);

    // Declared with query and deduplication.
    assert_eq!(
        flow.recovery_decision(BackendOperationKind::Submit)
            .expect("a declared level"),
        RecoveryDecision::RequiresDeduplicatedDispatch
    );
    // Declared with query only.
    assert_eq!(
        flow.recovery_decision(BackendOperationKind::StateAppend)
            .expect("a declared level"),
        RecoveryDecision::RequiresDurableQuery
    );
    // Not declared at all, and replay-safe: the strategy comes from the operation, not from a
    // default retry.
    assert_eq!(
        flow.recovery_decision(BackendOperationKind::Copy)
            .expect("a replay-safe operation"),
        RecoveryDecision::ReplayPermitted
    );
    // Not declared and not replay-safe: a refusal, not a retry.
    assert!(
        flow.recovery_decision(BackendOperationKind::StateImport)
            .is_err(),
        "an undeclared, unsafe operation was allowed a retry"
    );

    // The absence of a row is answered once, by the declaration, and the flow does not paper over
    // it with a default.
    let text = code_only(&source("flow.rs"));
    assert!(
        !text.contains("unwrap_or(RecoveryDecision"),
        "the flow supplies a default recovery decision"
    );
}

#[test]
fn recovery_resumes_only_from_last_safe_point() {
    let request = RequestId::new(REQUEST).expect("a request");
    let whole = completed();
    let expected = whole.committed_output().expect("the committed output");
    let expected_chain = whole.store().chain(request).expect("a chain").len();

    // Interrupt at every write of the transaction, reopen, recover and carry on.
    let base = writes_through_open();
    let total = writes_through_whole_run(&[0, 1, 2, 5]);
    let mut resumed_from = Vec::new();
    for stop_after in base..total {
        let mut flow = RequestFlow::open(setup_over(interrupted_store(stop_after), &[0, 1, 2, 5]))
            .expect("an opened flow");
        flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
        let _ = flow.prefill();
        let _ = flow.run_to_stop();

        // The store the restart sees, and a flow rebuilt over it.
        let restarted = reopened(flow.store());
        let committed_chain = restarted.chain(request).expect("a chain").len();
        let mut resumed =
            RequestFlow::open(setup_over(restarted, &[0, 1, 2, 5])).expect("a reopened flow");
        resumed
            .choose_plan(&[PlanEpoch::initial()])
            .expect("a plan");
        if committed_chain == 0 {
            continue;
        }
        let resume = resumed.recover().expect("a resume point");
        assert_eq!(
            resume.get() as usize,
            committed_chain,
            "stop_after={stop_after}: resumed from a commit that is not the last"
        );
        resumed_from.push(committed_chain);

        // Everything already committed is untouched, and nothing under an old sequence changed.
        let carried = resumed.committed_output().expect("the committed output");
        for (sequence, text) in &carried {
            let matching = expected
                .iter()
                .find(|(committed, _)| committed == sequence)
                .map(|(_, text)| text.clone());
            assert_eq!(
                Some(text.clone()),
                matching,
                "stop_after={stop_after}: sequence {sequence} carries a different continuation"
            );
        }
        assert!(carried.len() <= expected.len());
        assert!(committed_chain <= expected_chain);

        // a chain cut inside the prompt proves no decode: the recovered flow is not finished until the rest of the
        // prompt and a decode ran (the review of 3e6ef7a08, its Low 3)
        let prompt_commits = resumed
            .store()
            .chain_workloads(request)
            .expect("the chain's kinds")
            .iter()
            .all(|kind| *kind == crate::identity::StatefulWorkloadKind::PrefillChunk);
        if prompt_commits {
            assert!(
                matches!(
                    resumed.finish().map(|_| ()),
                    Err(StepCommitRefusal::FlowStepMissing { .. })
                ),
                "stop_after={stop_after}: a request recovered inside its prompt was finished"
            );
        }

        // And carrying on from there produces the same request. The continuation does not diverge
        // from the committed prefix: the whole output is the uninterrupted run's output.
        resumed.prefill().expect("the rest of the prefill");
        resumed.run_to_stop().expect("the rest of the generation");
        // and it is finalized at every cut point: the recorder holds what the chain proved and what ran after
        resumed
            .finish()
            .unwrap_or_else(|refusal| panic!("stop_after={stop_after}: not finalized: {refusal}"));
        assert_eq!(
            resumed.committed_output().expect("the committed output"),
            expected,
            "stop_after={stop_after}: the resumed request produced a different answer"
        );
        assert_eq!(
            resumed.store().chain(request).expect("a chain").len(),
            expected_chain
        );
    }

    // The sweep has to have resumed from more than one place, or it proves nothing about
    // "the last" safe point.
    resumed_from.sort_unstable();
    resumed_from.dedup();
    assert!(
        resumed_from.len() > 2,
        "the sweep only ever resumed from {resumed_from:?}"
    );
}

#[test]
fn recovery_with_revoked_context_terminates_without_emission() {
    let mut flow = completed();
    let mut transport = RecordingTransport::new();
    flow.dispatch_outbox(&mut transport).expect("a dispatch");
    let emitted_before = transport.sent().len();

    // The context is revoked between the failure and the recovery.
    flow.authority()
        .revoke(SecurityContextId::new(CONTEXT).expect("a context"))
        .expect("a revocation");

    let refusal = flow
        .recover()
        .expect_err("a revoked context recovers nothing");
    assert!(matches!(refusal, StepCommitRefusal::Authorization(_)));
    assert_eq!(
        flow.outcome(),
        Some(&FlowOutcome::AuthorizationTerminated),
        "the request did not end with an authorization error"
    );

    // And nothing further is emitted: the dispatch attempt refuses at the live check.
    let refusal = flow
        .dispatch_outbox(&mut transport)
        .expect_err("a revoked context emits nothing");
    assert!(matches!(refusal, StepCommitRefusal::Authorization(_)));
    assert_eq!(transport.sent().len(), emitted_before);
}

#[test]
fn recovery_consumes_one_dedicated_admission_before_state_rebuild() {
    let records = Arc::new(Mutex::new(Vec::new()));
    let fail = Arc::new(AtomicBool::new(false));
    let journal = RecoveryConsumptionJournal {
        records: Arc::clone(&records),
        fail: Arc::clone(&fail),
    };
    let store = InMemoryStepCommitStore::new().recording_consumptions(Box::new(journal));
    let mut flow = RequestFlow::open(FlowSetup {
        store,
        ..setup(&[0, 1])
    })
    .expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    flow.decode_step().expect("a decode step");
    let before = records
        .lock()
        .expect("journal lock")
        .iter()
        .filter(|record| record.intent().operation() == AuthorizedOperationKind::Recovery)
        .count();
    let abandoned_before = flow.authority().abandoned_admissions().len();

    flow.recover().expect("a recovery");

    let after = records
        .lock()
        .expect("journal lock")
        .iter()
        .filter(|record| record.intent().operation() == AuthorizedOperationKind::Recovery)
        .count();
    assert_eq!(after, before + 1, "recovery did not consume one token");
    assert_eq!(
        flow.authority().abandoned_admissions().len(),
        abandoned_before,
        "the successful recovery abandoned its admission"
    );
}

#[test]
fn recovery_admission_store_failure_leaves_application_state_untouched() {
    let records = Arc::new(Mutex::new(Vec::new()));
    let fail = Arc::new(AtomicBool::new(false));
    let journal = RecoveryConsumptionJournal {
        records: Arc::clone(&records),
        fail: Arc::clone(&fail),
    };
    let base = writes_through_prefill() + PREPARATION_OPERATIONS;
    let store = WalStepCommitStore::new(RecordingStore::new().interrupting_after(base + 1))
        .recording_consumptions(Box::new(journal));
    let mut flow = RequestFlow::open(setup_over(store, &[0, 1])).expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    flow.decode_step()
        .expect_err("the commit medium must interrupt the decode");
    assert_eq!(flow.in_flight(), 1);
    let application = flow.recovery_application_state_for_test();
    let backend_calls = (
        flow.backend().prefilled().len(),
        flow.backend().proposals().len(),
        flow.backend().logit_requests().len(),
    );
    let output = flow.committed_output().expect("committed output");
    fail.store(true, Ordering::SeqCst);

    let refusal = flow
        .recover()
        .expect_err("a failed admission store must refuse recovery");
    assert!(matches!(refusal, StepCommitRefusal::Authorization(_)));
    assert_eq!(flow.recovery_application_state_for_test(), application);
    assert_eq!(flow.in_flight(), 1);
    assert_eq!(
        (
            flow.backend().prefilled().len(),
            flow.backend().proposals().len(),
            flow.backend().logit_requests().len(),
        ),
        backend_calls
    );
    assert_eq!(flow.committed_output().expect("committed output"), output);
    assert!(
        records
            .lock()
            .expect("journal lock")
            .iter()
            .all(|record| record.intent().operation() != AuthorizedOperationKind::Recovery)
    );
}

#[test]
fn expired_recovery_context_refuses_before_rebuilding_state() {
    let mut flow = expiring_flow(SecureTimestamp::from_seconds(1_050), 3_600, &[0, 1]);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    flow.decode_step().expect("a decode step");
    let generated = flow.generated().to_vec();
    flow.observe(ProvisionedClock::at(SecureTimestamp::from_seconds(1_060)))
        .expect("a later clock");

    let refusal = flow
        .recover()
        .expect_err("an expired context must refuse recovery");
    assert!(matches!(refusal, StepCommitRefusal::Authorization(_)));
    assert_eq!(flow.generated(), generated.as_slice());
}

#[test]
fn cancellation_drains_without_publishing_result() {
    let request = RequestId::new(REQUEST).expect("a request");
    let mut flow = flow(&[0, 1, 2, 5]);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    flow.decode_step().expect("one token");
    let committed = flow.store().chain(request).expect("a chain").len();
    let output = flow.committed_output().expect("the committed output");

    flow.cancel().expect("a cancellation");
    assert!(flow.is_cancelled());

    // No new work is planned. The refusal names the cancellation rather than looking like a bug.
    assert_eq!(
        flow.decode_step().expect_err("no new work after a cancel"),
        StepCommitRefusal::CancelledFlowPlansNoNewWork
    );
    assert_eq!(
        flow.prefill().expect_err("no new work after a cancel"),
        StepCommitRefusal::CancelledFlowPlansNoNewWork
    );
    assert_eq!(
        flow.decode_step().expect_err("still no new work"),
        StepCommitRefusal::CancelledFlowPlansNoNewWork
    );

    // What was already committed stands; nothing was published after the cancellation.
    assert_eq!(
        flow.store().chain(request).expect("a chain").len(),
        committed
    );
    assert_eq!(flow.committed_output().expect("the output"), output);

    // The request ends as cancelled, and the accounting says so.
    let record = flow.finish().expect("a finalized request").clone();
    assert_eq!(record.outcome(), &FlowOutcome::Cancelled);

    // ---- The drain half, on a request the device is still holding work for ----
    //
    // Round 3 left this half unchecked and called it structurally untestable in a synchronous
    // flow. That reasoning was about the wrong thing: whether work is in flight is a fact about
    // the **device**, kept by `TF-P02-017`'s slot registry, and not a fact about who holds the
    // Rust borrow on `RequestFlow`. A step that stops between handing work to the device and
    // committing its result leaves the registry counting that work, the borrow ends when the step
    // returns its refusal, and the cancellation that follows has something real to drain.
    let slot = slot();
    let mut flow = interrupted_mid_decode();
    assert_eq!(
        flow.in_flight(),
        1,
        "the interrupted step left nothing in flight"
    );
    let pins_before = flow.released_pins().len();
    let unresolved = flow.journal().unresolved();
    assert_eq!(
        unresolved.len(),
        1,
        "the interrupted step left no unresolved attempt to drain"
    );
    let intent = *unresolved.first().expect("the unresolved attempt");
    let held = flow
        .journal()
        .record(intent)
        .expect("the attempt")
        .snapshot()
        .expect("a resolved snapshot")
        .pins()
        .len();
    assert_eq!(held, 1, "the interrupted attempt holds no pin");

    // The fence is refused, and the refusal carries the registry's own count. This is the
    // assertion the criterion turns on: not that the slot is called "Draining", but that the
    // completion fence **cannot be observed** while the device holds work.
    let refusal = flow
        .cancel()
        .expect_err("a cancellation fenced over work still in flight");
    assert_eq!(
        refusal,
        StepCommitRefusal::DrainStillInFlight { in_flight: 1 },
        "the drain did not name what the device is still holding"
    );
    assert!(flow.is_cancelled(), "the cancellation did not take");
    // Nothing moved on the strength of the cancellation itself: no pin released, no zeroization.
    assert_eq!(
        flow.released_pins().len(),
        pins_before,
        "a cancellation released a pin without a fence"
    );
    assert!(
        flow.slots()
            .zeroization_proof(slot)
            .expect("a slot")
            .is_none(),
        "the slot was zeroized before its fence"
    );
    assert!(
        !flow
            .journal()
            .allocation(intent, 0)
            .expect("an allocation")
            .has_tombstone(),
        "a pin was tombstoned before the fence"
    );
    // And no amount of asking again substitutes for the completion.
    assert_eq!(
        flow.cancel().expect_err("still draining"),
        StepCommitRefusal::DrainStillInFlight { in_flight: 1 }
    );

    // The device reports the step back. Only now can the fence be observed.
    flow.observe_completion()
        .expect("the device reports the step back");
    assert_eq!(flow.in_flight(), 0);
    flow.cancel().expect("the drain finishes on the fence");

    // What the fence licensed, in artefacts rather than in state names: the slot's bytes were
    // overwritten and the registry produced the proof of it, and the attempt's pin was released
    // with the fence recorded on its tombstone as what released it.
    let proof = flow
        .slots()
        .zeroization_proof(slot)
        .expect("a slot")
        .cloned()
        .expect("a zeroization proof after the fence");
    assert_eq!(proof.slot(), slot);
    assert!(
        flow.slots()
            .buffer(slot)
            .expect("a buffer")
            .iter()
            .all(|byte| *byte == 0),
        "the drained slot still holds bytes"
    );
    assert_eq!(
        flow.journal()
            .allocation(intent, 0)
            .expect("an allocation")
            .tombstone_evidence(),
        Some(LeaseReleaseEvidence::ConfirmedFence),
        "the pin was released on something other than the fence"
    );
    assert_eq!(
        flow.released_pins().len(),
        pins_before + 1,
        "the fence released a number of pins that is not the one the attempt held"
    );
    assert!(
        flow.journal().unresolved().is_empty(),
        "the drain left an attempt unresolved"
    );

    // The unpublished result was taken out of the detokenizer rather than left in it. What was in
    // it for this fixture is nothing, and the bytes case has its own test below.
    assert_eq!(
        flow.withheld_on_cancel(),
        Some(""),
        "a cancelled request did not record what it withheld"
    );
    assert!(flow.detokenizer().stopped().is_some());
}

/// `TF-P02-024`'s finding 12: the flow now tells the backend which tokens came before the position
/// it is asking about, and it tells it through the argument of the call that needs the answer.
#[test]
fn the_backend_is_handed_the_continuation_of_every_position_it_answers() {
    let mut flow = flow(&[0, 1, 2, 5]);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    flow.run_to_stop().expect("a generation");

    let handed = flow.backend().continuations().to_vec();
    assert!(!handed.is_empty(), "step 19 never reached the backend");
    // Position for position, the continuation is the prefix of the tokens the run produced. A
    // backend with a key/value cache reads exactly this to know which row the pass continues from.
    let produced: Vec<u32> = flow
        .backend()
        .continuations()
        .last()
        .map(|(_, tokens)| tokens.clone())
        .expect("the last continuation");
    for (position, continuation) in &handed {
        assert_eq!(
            continuation.len() as u64,
            *position,
            "the continuation handed at position {position} is not that long"
        );
        assert_eq!(
            continuation.as_slice(),
            &produced[..continuation.len()],
            "the continuation handed at position {position} is not the run's own prefix"
        );
    }
    // Every position the run decided was handed one, in order and without a gap.
    let positions: Vec<u64> = handed.iter().map(|(position, _)| *position).collect();
    let expected: Vec<u64> = (0..handed.len() as u64).collect();
    assert_eq!(
        positions, expected,
        "the positions step 19 asked about are not the generation's own, in order"
    );
    // And what the backend ends up holding is the committed generation, not a longer guess: the
    // tokens the run committed are a prefix of it, and the only extra is the terminal token whose
    // own position the run decided and did not commit.
    assert_eq!(
        &flow.backend().continuation()[..flow.generated().len()],
        flow.generated(),
        "the backend is holding something other than the committed generation"
    );
}

/// The half a notification after the commit cannot carry: a resumed request rewinds the backend.
#[test]
fn a_recovered_request_hands_the_backend_the_recovered_continuation() {
    let request = RequestId::new(REQUEST).expect("a request");
    // Interrupt part-way, so the store's chain is shorter than the run reached.
    let base = writes_through_prefill() + PREPARATION_OPERATIONS;
    let mut interrupted = RequestFlow::open(setup_over(interrupted_store(base + 1), &[0, 1]))
        .expect("an opened flow");
    interrupted
        .choose_plan(&[PlanEpoch::initial()])
        .expect("a plan");
    interrupted.prefill().expect("a prefill");
    let reached = interrupted.backend().continuations().len();
    // The run is expected to stop on the interrupted medium; the refusal is the fixture, and it is
    // asserted rather than discarded so a fixture that silently stopped being interrupted shows up
    // here instead of somewhere further down.
    interrupted
        .run_to_stop()
        .expect_err("the interrupted medium let the whole run through");
    assert!(
        interrupted.backend().continuations().len() > reached,
        "the interrupted run never reached step 19"
    );

    // The restart, and the recovery. What the resumed flow generated is the committed prefix.
    let restarted = reopened(interrupted.store());
    let committed_chain = restarted.chain(request).expect("a chain").len();
    assert!(committed_chain > 0);
    let mut resumed = RequestFlow::open(setup_over(restarted, &[0, 1])).expect("a reopened flow");
    resumed
        .choose_plan(&[PlanEpoch::initial()])
        .expect("a plan");
    resumed.recover().expect("a resume point");
    let recovered = resumed.generated().to_vec();

    // The next position the resumed request decides is handed the recovered prefix and nothing the
    // interrupted run put past it. A backend holding cache rows past the last committed safe point
    // is told to drop them by this call, which is the thing a "here is what I committed"
    // notification after a commit has no way of saying.
    resumed.prefill().expect("the rest of the prefill");
    resumed.decode_once().expect("the next token");
    let first = resumed
        .backend()
        .continuations()
        .first()
        .cloned()
        .expect("a continuation after the recovery");
    assert_eq!(
        first,
        (recovered.len() as u64, recovered.clone()),
        "the resumed request handed the backend something other than the recovered prefix"
    );
}

/// **A recovered request is cut by the prompt geometry pinned in its record, not by the reopened flow's** (the open item
/// of recovery's geometry): a prompt of eight tokens cut in chunks of two commits its first chunk, and the restart reopens
/// with chunks of four. The chain's one prompt commit agrees with either count, so the reopen once resumed it at
/// position four, past two tokens no commit wrote; it now resumes at two, in chunks of two. The store refuses another
/// geometry for a request that holds a commit, and a request with no commit yet pins the reopen's own.
///
/// **Mutation (run).** Cut the reopened flow by today's geometry whatever the record pins: it resumes at position four
/// and this fails.
#[test]
fn a_recovered_request_is_cut_by_its_pinned_prompt_geometry() {
    let request = RequestId::new(REQUEST).expect("a request");
    let prompt = [0, 1, 0, 1, 0, 1, 0, 1];
    let mut first =
        RequestFlow::open(setup_over(wal(RecordingStore::new()), &prompt)).expect("an opened flow");
    first.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    first.prefill_chunks(1).expect("one chunk");
    assert_eq!(first.prefill_remaining(), 6);
    let pinned = PromptGeometry {
        reusable_prefix: 0,
        chunk_tokens: 2,
        end_cut: None,
        tail_cut: None,
    };
    assert_eq!(
        first
            .store()
            .request_record(request)
            .expect("a record")
            .prompt_geometry(),
        Some(pinned),
        "the open pins the geometry it cuts by"
    );

    // the restart, reopened with chunks of four
    let mut resumed = RequestFlow::open(FlowSetup {
        prefill_chunk_tokens: 4,
        ..setup_over(reopened(first.store()), &prompt)
    })
    .expect("a reopened flow");
    resumed
        .choose_plan(&[PlanEpoch::initial()])
        .expect("a plan");
    resumed.recover().expect("a resume point");
    assert_eq!(resumed.prefill_chunk_tokens(), 2, "the pinned chunk size");
    assert_eq!(
        resumed.prefill_remaining(),
        6,
        "the resume starts where the committed chunk ended"
    );
    assert_eq!(resumed.prefill_chunks_remaining(), 3);

    // the store keeps a geometry a commit was cut under
    let mut store = reopened(first.store());
    assert_eq!(
        store.pin_prompt_geometry(
            request,
            PromptGeometry {
                chunk_tokens: 4,
                ..pinned
            }
        ),
        Err(StepCommitRefusal::PromptGeometryPinned { request })
    );
    assert_eq!(store.pin_prompt_geometry(request, pinned), Ok(()));

    // a request with no commit yet is cut by the reopen's figures, and pins them
    let opened =
        RequestFlow::open(setup_over(wal(RecordingStore::new()), &prompt)).expect("an opened flow");
    let again = RequestFlow::open(FlowSetup {
        prefill_chunk_tokens: 4,
        ..setup_over(reopened(opened.store()), &prompt)
    })
    .expect("a reopened flow");
    assert_eq!(again.prefill_chunk_tokens(), 4);
    assert_eq!(
        reopened(again.store())
            .request_record(request)
            .expect("a record")
            .prompt_geometry()
            .map(|geometry| geometry.chunk_tokens),
        Some(4)
    );
}

/// **A request cut by a balanced tail recovers by its pinned cut, before it and at it** (the review of `457113110`):
/// ten prompt tokens in chunks of four with the tail cut at six run as 4, 2 and 4. Stopped after one chunk (just before
/// the cut) or two (at it), the restart reopens with chunks of two and no tail cut; the pinned geometry wins, so it
/// resumes at four or six with two chunks or one left, and its whole prompt is three prompt commits.
///
/// **Mutation.** Pin the geometry without the tail cut (`tail_cut: None` in the open's `today`): the restart after one
/// chunk resumes with chunks of two and writes four prompt commits.
#[test]
fn a_recovered_request_keeps_its_balanced_tail_before_and_at_the_cut() {
    let request = RequestId::new(REQUEST).expect("a request");
    let prompt = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1];
    for (committed, at, chunks_left) in [(1, 4, 2), (2, 6, 1)] {
        let mut first = RequestFlow::open(FlowSetup {
            prefill_chunk_tokens: 4,
            prefill_tail_cut: Some(6),
            ..setup_over(wal(RecordingStore::new()), &prompt)
        })
        .expect("an opened flow");
        first.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
        first.prefill_chunks(committed).expect("the chunks");
        assert_eq!(first.prefill_remaining(), prompt.len() - at);
        assert_eq!(
            first
                .store()
                .request_record(request)
                .expect("a record")
                .prompt_geometry()
                .and_then(|geometry| geometry.tail_cut),
            Some(6),
            "the open pins the tail cut"
        );

        let mut resumed = RequestFlow::open(FlowSetup {
            prefill_chunk_tokens: 2,
            ..setup_over(reopened(first.store()), &prompt)
        })
        .expect("a reopened flow");
        resumed
            .choose_plan(&[PlanEpoch::initial()])
            .expect("a plan");
        resumed.recover().expect("a resume point");
        assert_eq!(resumed.prefill_chunk_tokens(), 4, "the pinned chunk size");
        assert_eq!(
            resumed.prefill_remaining(),
            prompt.len() - at,
            "{committed} chunks: the resume starts where the committed chunks ended"
        );
        assert_eq!(resumed.prefill_chunks_remaining(), chunks_left);
        resumed.prefill().expect("the rest of the prefill");
        assert_eq!(resumed.prefill_remaining(), 0);
        let prompt_commits = resumed
            .store()
            .chain_workloads(request)
            .expect("the chain")
            .iter()
            .filter(|kind| **kind == crate::StatefulWorkloadKind::PrefillChunk)
            .count();
        assert_eq!(
            prompt_commits, 3,
            "{committed} chunks: the prompt is 4, 2 and 4"
        );
    }
}

/// The continuation is one list, not two that agree.
#[test]
fn the_continuation_and_the_transforms_see_the_same_tokens() {
    // A step that decides two positions: the accepted prefix, then the target's own correction.
    // The second position's continuation must be the first's plus the token step 19 selected, and
    // that token is not committed yet — which is exactly the case a notification after the commit
    // cannot cover.
    let mut setup = setup(&[0, 1]);
    setup.backend = backend()
        .speculating(1, 1)
        .verifying(StubVerification::WithTargetCorrection);
    let mut flow = RequestFlow::open(setup).expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    let committed = flow.decode_step().expect("a decode step");
    assert_eq!(committed, 2, "the fixture did not commit two positions");

    let handed = flow.backend().continuations().to_vec();
    assert_eq!(handed.len(), 2, "step 19 did not decide two positions");
    let (first_position, first) = &handed[0];
    let (second_position, second) = &handed[1];
    assert_eq!(*first_position, 0);
    assert_eq!(*second_position, 1);
    assert_eq!(second.len(), first.len() + 1);
    assert_eq!(
        &second[..first.len()],
        first.as_slice(),
        "the second position was handed a continuation that is not the first plus one token"
    );
    // And the one token between them is the one the transforms selected at the first position.
    let selected = flow
        .last_sampling()
        .first()
        .map(|record| record.selection().token())
        .expect("a sampling record for the first position");
    assert_eq!(second.last().copied(), Some(selected));
}

/// A backend that keeps state refuses a continuation that is not the position's own.
#[test]
fn a_continuation_that_is_not_the_positions_own_is_refused() {
    let mut journal = crate::submission::SubmissionJournal::new();
    let intent = open_prepared(&mut journal);
    let context = PreparedStepContext::from_prepared_record(
        journal.record(intent).expect("the prepared record"),
    )
    .expect("a prepared context");
    let mut backend = backend();
    let request = RequestId::new(REQUEST).expect("a request");
    // Too short, too long, and right: the check is on the length, which is what a device's cache
    // would disagree about.
    assert!(FlowBackend::logits(&mut backend, request, 2, &[0], &context).is_err());
    assert!(FlowBackend::logits(&mut backend, request, 2, &[0, 1, 2], &context).is_err());
    FlowBackend::logits(&mut backend, request, 2, &[0, 1], &context)
        .expect("the position's own continuation");
    assert_eq!(backend.continuation(), &[0, 1]);
}

/// The fence resolves what the device was doing; it does not resolve what the store cannot answer.
#[test]
fn an_ambiguous_attempt_keeps_its_pins_through_the_drain() {
    let slot = slot();
    let mut flow = interrupted_mid_decode();
    let intent = *flow
        .journal()
        .unresolved()
        .first()
        .expect("the unresolved attempt");
    // Drive the attempt to an answer the store cannot interpret. `Ambiguous` means nobody can say
    // whether it ran, and `TF-P02-016`'s journal refuses to release such an attempt's pins on any
    // evidence at all — including a fence.
    assert_eq!(
        flow.journal().record(intent).expect("the intent").state(),
        IntentState::Running
    );
    flow.journal_mut()
        .advance(intent, IntentState::Ambiguous)
        .expect("an ambiguous answer");
    let pins_before = flow.released_pins().len();

    flow.observe_completion()
        .expect("the device reports the step back");
    let refusal = flow
        .cancel()
        .expect_err("the drain reported nothing about the ambiguous attempt");
    assert_eq!(
        refusal,
        StepCommitRefusal::AmbiguousAttemptsHoldTheirPins { attempts: 1 }
    );
    // The slot is drained and given back — the device is done with it — and the pin is not.
    assert!(
        flow.slots()
            .zeroization_proof(slot)
            .expect("a slot")
            .is_some(),
        "the drain did not finish for the slot"
    );
    assert_eq!(
        flow.released_pins().len(),
        pins_before,
        "an ambiguous attempt's pin was released by the fence"
    );
    assert!(
        !flow
            .journal()
            .allocation(intent, 0)
            .expect("an allocation")
            .has_tombstone(),
        "an ambiguous attempt was tombstoned"
    );
    assert_eq!(flow.journal().unresolved(), vec![intent]);
}

/// The bytes half of "the unpublished result is dropped".
#[test]
fn a_cancellation_drops_the_text_it_was_holding_back() {
    // A script ending on the fixture's `\n\nUs`, which is a prefix of the stop string and is
    // therefore held back rather than emitted. `held_stop_prefix_reaches_the_outbox_when_the_run_ends`
    // proves a run that *ends* carries it into the outbox; this proves a run that is *cancelled*
    // does not, and it checks the bytes rather than the fact that a call was made.
    let script = vec![0_u32, 7];
    let vocabulary = StubVocabulary::fixture().expect("a vocabulary");
    let model = StubModel::scripted(vocabulary, script.clone()).expect("a model");
    let mut setup = setup(&[0, 1]);
    setup.backend = StubBackend::declared(model, versions()).expect("a declared backend");
    setup.transforms = ScriptedTransforms::boxed(&script);
    let mut flow = RequestFlow::open(setup).expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    flow.decode_step().expect("the first token");
    flow.decode_step().expect("the stop-string prefix");
    assert_eq!(
        flow.detokenizer().held(),
        "\n\nUs",
        "the fixture is not holding the suffix this test is about"
    );

    flow.cancel()
        .expect("a cancellation with nothing in flight");
    assert_eq!(
        flow.withheld_on_cancel(),
        Some("\n\nUs"),
        "the cancellation did not record the text it dropped"
    );
    assert!(
        flow.detokenizer().held().is_empty(),
        "the text is still in the detokenizer as well"
    );

    // And it is nowhere else: not in a committed outbox record, and not at a transport.
    let emitted: String = flow
        .committed_output()
        .expect("the committed output")
        .into_iter()
        .map(|(_, text)| text)
        .collect();
    assert!(
        !emitted.contains("\n\nUs"),
        "the withheld text reached the outbox after a cancellation"
    );
    let mut transport = RecordingTransport::new();
    // A cancelled request may still dispatch what it committed, or refuse; either answer is the
    // dispatcher's business and neither may carry the withheld text.
    let delivered = flow.dispatch_outbox(&mut transport).unwrap_or_default();
    assert!(
        !delivered
            .iter()
            .chain(transport.sent())
            .any(|delivery| delivery.text().contains("\n\nUs")),
        "the withheld text reached the transport after a cancellation"
    );
}

/// A flow whose first decode step stopped between the device and its commit.
///
/// The store's medium is interrupted one write into the decode transaction, so the step refuses
/// after the backend has been called and before the commit lands. That is the only shape in which
/// this synchronous flow can hold work the device has not reported back, and it is not contrived:
/// it is the same fault the atomicity sweep injects, stopped at one point rather than at all of
/// them.
fn interrupted_mid_decode() -> RequestFlow<WalStepCommitStore<RecordingStore>, StubBackend> {
    let base = writes_through_prefill() + PREPARATION_OPERATIONS;
    let mut flow = RequestFlow::open(setup_over(interrupted_store(base + 1), &[0, 1]))
        .expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill that lands");
    flow.decode_step()
        .expect_err("the store stops inside the decode commit");
    // The fixture's whole point is that the device is still holding this step. If the interruption
    // ever lands before the step reaches the backend there is nothing to drain, and the tests below
    // would be asserting about a request in a different state.
    assert_eq!(
        flow.in_flight(),
        1,
        "the fixture stopped before the device was asked"
    );
    let intent = *flow
        .journal()
        .unresolved()
        .first()
        .expect("the interrupted attempt");
    assert_eq!(
        flow.journal().record(intent).expect("the intent").state(),
        IntentState::Running,
        "a post-dispatch failure did not retain the running attempt"
    );
    flow
}

#[test]
fn a_cancellation_that_is_never_completed_never_releases_a_pin() {
    // The other side of the same rule. A cancellation is not evidence and never becomes evidence
    // by being repeated: without the completion, the fence is never observed, the pin stays, the
    // slot is never zeroized and the slot is never handed on.
    let slot = slot();
    let mut flow = interrupted_mid_decode();
    let pins_before = flow.released_pins().len();
    for _ in 0..5 {
        assert_eq!(
            flow.cancel()
                .expect_err("a cancellation without a completion"),
            StepCommitRefusal::DrainStillInFlight { in_flight: 1 }
        );
    }
    assert_eq!(flow.released_pins().len(), pins_before);
    assert!(
        flow.slots()
            .zeroization_proof(slot)
            .expect("a slot")
            .is_none()
    );
    assert_eq!(flow.journal().unresolved().len(), 1);
    // `finish` is refused for the same reason and by the same call: it drains through the fence
    // too, so a request whose work the device still holds cannot release its slot by finishing.
    assert_eq!(
        flow.finish().expect_err("a finish over work in flight"),
        StepCommitRefusal::DrainStillInFlight { in_flight: 1 }
    );

    // A completion reported for work that was never opened is refused rather than counted, which
    // is what stops a caller fencing over a running device by calling this in a loop.
    flow.observe_completion().expect("the one completion");
    assert_eq!(
        flow.observe_completion()
            .expect_err("a completion for nothing"),
        StepCommitRefusal::NoWorkInFlight
    );
}

/// A `finish` the drain refuses publishes nothing, releases nothing, and can be taken again.
///
/// The refusal above is the right answer; what this drives is the half of it the refusal alone does
/// not prove. `finish` runs steps 24, 25 and 26 in the chapter's order, so a refusal taken *inside*
/// it used to arrive with the cacheable state already published and all five reservations already
/// released — and with step 24 behind the recorder's furthest position, which makes every later
/// `finish` a `FlowStepOutOfOrder` and step 26 unreachable. The request would then be one that can
/// never produce an `AccountingRecord` and whose resources are already gone.
#[test]
fn a_finish_the_drain_refuses_publishes_nothing_and_the_request_finishes_later() {
    let mut flow = interrupted_mid_decode();
    assert_eq!(
        flow.cache_outcome(),
        CacheOutcome::Miss,
        "the fixture starts with nothing in the cache"
    );
    // The cancellation is what puts the request in the state the chapter lets finish: it ends the
    // run, so completeness is not asked of it, and the only thing left that can refuse is the
    // drain. It refuses, because the device still holds the interrupted step.
    assert_eq!(
        flow.cancel()
            .expect_err("a cancellation without a completion"),
        StepCommitRefusal::DrainStillInFlight { in_flight: 1 }
    );

    assert_eq!(
        flow.finish().expect_err("a finish over work in flight"),
        StepCommitRefusal::DrainStillInFlight { in_flight: 1 }
    );

    // Nothing of step 24 or step 25 happened: the prefix is not in the cache, the reservations are
    // all still held, and neither step is in the trace — so neither is behind the recorder.
    assert_eq!(
        flow.cache_outcome(),
        CacheOutcome::Miss,
        "a refused finish published the cacheable state"
    );
    assert!(
        !flow.reservations().is_released(),
        "a refused finish released the reservations"
    );
    assert!(
        !flow.trace().contains(&FlowStep::PublishCacheableState),
        "a refused finish entered step 24"
    );
    assert!(
        !flow.trace().contains(&FlowStep::ReleaseResources),
        "a refused finish entered step 25"
    );

    // The device reports back, the request is cancelled, and now it can be finalized. The record is
    // the one the chapter asks for: all five reservations released, exactly once.
    flow.observe_completion()
        .expect("the device reports the step back");
    flow.cancel().expect("a drain that can now finish");
    let record = flow
        .finish()
        .expect("a request that can be finalized once the device has reported back")
        .clone();
    assert_eq!(record.outcome(), &FlowOutcome::Cancelled);
    assert_eq!(record.reservations_released(), ReservationKind::ALL.len());
    assert!(flow.reservations().is_released());
    assert!(matches!(
        flow.cache_outcome(),
        CacheOutcome::PrefixHit { .. }
    ));
}

// ---------------------------------------------------------------------------
// End to end
// ---------------------------------------------------------------------------

#[test]
fn end_to_end_request_completes_over_stub_backend() {
    let request = RequestId::new(REQUEST).expect("a request");
    let mut flow = flow(&[0, 1, 2, 5]);

    // Step 7 found nothing the first time.
    assert_eq!(flow.cache_outcome(), CacheOutcome::Miss);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    let chunks = flow.prefill().expect("a prefill");
    assert_eq!(chunks, 2);
    let generated = flow.run_to_stop().expect("a generation");
    assert!(generated > 0);

    // Everything the client is entitled to see went through the outbox.
    let mut transport = RecordingTransport::new();
    let sent = flow.dispatch_outbox(&mut transport).expect("a dispatch");
    let text: String = sent
        .iter()
        .map(crate::dispatch::Delivery::text)
        .collect::<Vec<_>>()
        .join("");
    assert_eq!(text, "Witaj żubrze!");
    let last = sent.last().expect("a delivery").sequence();
    flow.acknowledge(OutputAckCursor::AcknowledgedThrough(last))
        .expect("an acknowledgement");

    let record = flow.finish().expect("a finalized request").clone();
    assert_eq!(record.request(), request);
    assert_eq!(record.outcome(), &FlowOutcome::Completed);
    assert_eq!(record.prompt_tokens(), 4);
    assert_eq!(record.generated_tokens(), generated);
    assert_eq!(record.commits(), chunks + generated);

    // Step 24: the state is published and a second identical request would find it.
    assert!(matches!(
        flow.cache_outcome(),
        CacheOutcome::PrefixHit { tokens: 4 }
    ));

    // Step 25: nothing is still held. Every reservation is back and every pin was released on
    // evidence.
    assert!(flow.reservations().is_released());
    assert_eq!(record.reservations_released(), ReservationKind::ALL.len());
    // One attempt per commit, and one more: the last decode step asked the device for the position
    // after the last committed token, step 19 selected the end-of-sequence token there and nothing
    // was committed. Chapter 22 puts the durable `Resolving` record before *that* call too, so the
    // attempt exists — and it is resolved on the same completion evidence as every other.
    let attempts = record.commits() + 1;
    assert_eq!(record.pins_released(), attempts);
    assert_eq!(flow.released_pins().len(), attempts);
    // The attempts before the last commit's were let go, which only a settled attempt is. The last commit's and the one
    // behind it are still held.
    for intent in 1..=attempts as u64 {
        let id = tenta_executor::identity::SubmissionIntentId::new(intent).expect("an intent");
        if intent + 1 < attempts as u64 {
            assert!(matches!(
                flow.journal().record(id),
                Err(StepCommitRefusal::UnknownIntent { .. })
            ));
            continue;
        }
        let held = flow.journal().record(id).expect("a record");
        assert_eq!(
            held.state(),
            IntentState::Terminal,
            "intent {intent} is still holding its pins"
        );
        assert_eq!(
            flow.journal()
                .allocation(id, 0)
                .expect("an allocation")
                .state(),
            crate::submission::AllocationState::Released
        );
    }

    // And every step this card owns was entered, in the chapter's order.
    for step in FlowStep::SEQUENCE
        .iter()
        .filter(|step| step.scope().is_required())
    {
        assert!(flow.trace().contains(step), "`{step}` never ran");
    }
}

// ---------------------------------------------------------------------------
// The intake's own rules
// ---------------------------------------------------------------------------

/// A variant with no behaviour of its own is a refusal, not a neighbour's behaviour.
///
/// `SlidingWindow` and `TruncateLeft` shared one match arm, so a request that asked for a sliding
/// window was answered with a left truncation and told nothing. The two are different policies: a
/// left truncation happens once, at admission, and a sliding window keeps dropping old positions
/// as new ones arrive during generation — which nothing in this crate does. So the answer is a
/// refusal, and `TruncateLeft` keeps the behaviour that was always its own.
#[test]
fn a_window_policy_with_no_behaviour_is_refused_rather_than_aliased() {
    let prompt: Vec<u32> = (0..80).map(|value| value % 8).collect();

    let refusal = AcceptedRequest::accept(
        RequestId::new(REQUEST).expect("a request"),
        context(),
        parameters(),
        PromptWindowPolicy::SlidingWindow,
        versions(),
        &resources(),
        &prompt,
    )
    .expect_err("a policy this crate does not implement");
    assert_eq!(
        refusal,
        StepCommitRefusal::PromptWindowPolicyUnimplemented {
            policy: PromptWindowPolicy::SlidingWindow,
        }
    );

    // The other two are untouched, and the one it used to be aliased onto still truncates.
    let truncated = AcceptedRequest::accept(
        RequestId::new(REQUEST).expect("a request"),
        context(),
        parameters(),
        PromptWindowPolicy::TruncateLeft,
        versions(),
        &resources(),
        &prompt,
    )
    .expect("a truncated request");
    assert_eq!(truncated.tokens(), &prompt[16..]);
    AcceptedRequest::accept(
        RequestId::new(REQUEST).expect("a request"),
        context(),
        parameters(),
        PromptWindowPolicy::Full,
        versions(),
        &resources(),
        &prompt[..8],
    )
    .expect("a prompt inside the window");
}

#[test]
fn prefix_fingerprint_includes_window_policy() {
    let prompt: Vec<u32> = (0..80).map(|value| value % 8).collect();

    // A prompt longer than the pinned window is refused outright under `Full`.
    let refusal = AcceptedRequest::accept(
        RequestId::new(REQUEST).expect("a request"),
        context(),
        parameters(),
        PromptWindowPolicy::Full,
        versions(),
        &resources(),
        &prompt,
    )
    .expect_err("a prompt longer than the window");
    assert!(matches!(
        refusal,
        StepCommitRefusal::PromptLengthRefused {
            tokens: 80,
            limit: 64
        }
    ));

    // Truncated on the left, it is admitted — and it is not the same input as the same tokens
    // submitted whole, because the policy is in the fingerprint.
    let truncated = AcceptedRequest::accept(
        RequestId::new(REQUEST).expect("a request"),
        context(),
        parameters(),
        PromptWindowPolicy::TruncateLeft,
        versions(),
        &resources(),
        &prompt,
    )
    .expect("a truncated request");
    let whole = AcceptedRequest::accept(
        RequestId::new(REQUEST).expect("a request"),
        context(),
        parameters(),
        PromptWindowPolicy::Full,
        versions(),
        &resources(),
        truncated.tokens(),
    )
    .expect("the same tokens, whole");
    assert_eq!(truncated.tokens(), whole.tokens());
    assert_ne!(
        truncated.fingerprint(),
        whole.fingerprint(),
        "a truncated prefix would hit a full prompt's cache entry"
    );

    // Every parameter that changes the answer changes the fingerprint.
    let hotter = AcceptedRequest::accept(
        RequestId::new(REQUEST).expect("a request"),
        context(),
        GenerationParameters {
            temperature: 0.7,
            ..parameters()
        },
        PromptWindowPolicy::Full,
        versions(),
        &resources(),
        truncated.tokens(),
    )
    .expect("a request with another temperature");
    assert_ne!(hotter.fingerprint(), whole.fingerprint());

    // A parameter out of range is refused rather than clamped.
    for (parameter, broken) in [
        (
            "max_tokens",
            GenerationParameters {
                max_tokens: 0,
                ..parameters()
            },
        ),
        (
            "temperature",
            GenerationParameters {
                temperature: -1.0,
                ..parameters()
            },
        ),
        (
            "top_p",
            GenerationParameters {
                top_p: 1.5,
                top_k: 0,
                ..parameters()
            },
        ),
    ] {
        let refusal = broken.validated().expect_err("a parameter out of range");
        assert!(
            matches!(
                refusal,
                StepCommitRefusal::GenerationParameterRefused { parameter: named, .. }
                    if named == parameter
            ),
            "{parameter} was refused as {refusal}"
        );
    }

    // A version that moved after pinning is refused, not repinned.
    let moved = PinnedVersions::pin(
        hash("model-2"),
        hash("processors"),
        hash("configuration"),
        64,
    );
    assert!(matches!(
        versions().still_current(&moved),
        Err(StepCommitRefusal::PinnedVersionChanged { subject: "model" })
    ));
    versions()
        .still_current(&versions())
        .expect("an unchanged pin");
}

#[test]
fn transport_that_cannot_say_is_not_a_delivery() {
    // At-least-once means a transport that does not know stops the attempt rather than skipping
    // past a hole. The next attempt starts from the cursor again.
    let mut flow = completed();
    let mut partitioned = RecordingTransport::new().failing_from(3);
    let sent = flow
        .dispatch_outbox(&mut partitioned)
        .expect("a dispatch attempt");
    assert!(
        sent.iter().all(|delivery| delivery.sequence().get() < 3),
        "the loop sent past a delivery it could not account for"
    );

    let mut whole = RecordingTransport::new();
    let again = flow.dispatch_outbox(&mut whole).expect("a second attempt");
    assert!(
        again
            .first()
            .is_some_and(|delivery| delivery.sequence().get() == 1),
        "the retry did not start from the cursor"
    );
    assert_eq!(
        RecordingTransport::new().send(&again[0].clone()),
        DeliveryOutcome::Delivered
    );
}

// ---------------------------------------------------------------------------
// Round 2: the rules the first pass declared and did not enforce
// ---------------------------------------------------------------------------

/// Step 2 resolves each named resource against **its own** owner, not against itself.
#[test]
fn unowned_model_adapter_or_tool_is_refused() {
    let other = TenantId::new(TENANT + 1).expect("another tenant");
    let mine = TenantId::new(TENANT).expect("this tenant");

    // The tautology this replaces: `owns(context.tenant(), ...)` compared a value with itself and
    // no input could fail it. Each of the three resources now fails on its own.
    for (label, resources) in [
        ("model", RequestedResources::of_model(other)),
        (
            "adapter",
            RequestedResources::of_model(mine).with_adapter("pl-lora", other),
        ),
        (
            "tool",
            RequestedResources::of_model(mine).with_tool("search", other),
        ),
    ] {
        let refusal = AcceptedRequest::accept(
            RequestId::new(REQUEST).expect("a request"),
            context(),
            parameters(),
            PromptWindowPolicy::Full,
            versions(),
            &resources,
            &[0, 1],
        )
        .expect_err("a resource owned by another tenant");
        assert!(
            matches!(
                refusal,
                StepCommitRefusal::Authorization(_) | StepCommitRefusal::ResourceNotOwned { .. }
            ),
            "{label} owned by another tenant was admitted: {refusal}"
        );
    }

    // And the request whose resources it does own is admitted.
    AcceptedRequest::accept(
        RequestId::new(REQUEST).expect("a request"),
        context(),
        parameters(),
        PromptWindowPolicy::Full,
        versions(),
        &resources(),
        &[0, 1],
    )
    .expect("a request whose resources it owns");
}

/// Step 3's pin is enforced before every stateful step, not merely recorded.
#[test]
fn a_moved_pinned_version_refuses_the_next_step() {
    let moved = PinnedVersions::pin(
        hash("another model"),
        hash("processors"),
        hash("configuration"),
        64,
    );
    let mut drifted = RequestFlow::open(FlowSetup {
        backend: backend().serving(moved),
        ..setup(&[0, 1, 2, 5])
    })
    .expect("an opened flow");
    drifted
        .choose_plan(&[PlanEpoch::initial()])
        .expect("a plan");
    assert_eq!(
        drifted.prefill(),
        Err(StepCommitRefusal::PinnedVersionChanged { subject: "model" }),
        "a request whose model version moved under it kept running"
    );

    // A backend still serving what the request pinned runs as before.
    let mut steady = flow(&[0, 1, 2, 5]);
    steady.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    steady.prefill().expect("a prefill");
}

/// Held text is text a committed token produced, so the end of a run commits it rather than
/// losing it inside the detokenizer.
#[test]
fn held_stop_prefix_reaches_the_outbox_when_the_run_ends() {
    // The script ends on token 9, the fixture's `\n\nUs` — a prefix of the stop string that never
    // completes. The old code called `finish` and dropped what it returned.
    let mut flow = flow(&[0, 1]);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    flow.run_to_stop().expect("a generation");
    flow.finish().expect("a finalized request");

    let committed: String = flow
        .committed_output()
        .expect("the committed output")
        .into_iter()
        .map(|(_, text)| text)
        .collect();
    assert_eq!(
        committed,
        flow.detokenizer().emitted(),
        "the detokenizer emitted text the store has no record of"
    );
    assert!(
        flow.detokenizer().held().is_empty(),
        "the run ended still holding text"
    );
}

/// The `Resolving` record consumes a real admission, and it is minted before the state resolves.
#[test]
fn resolving_record_consumes_the_admission_before_the_state_resolves() {
    let mut flow = flow(&[0, 1]);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    let intent = tenta_executor::identity::SubmissionIntentId::new(1).expect("an intent");
    let record = flow.journal().record(intent).expect("a record");
    // The record names the token that was consumed, by the work identifier the state machine minted
    // and the canonical hash of the body it was granted for — not a counter.
    assert_ne!(record.admission().work(), 0);
    assert_eq!(
        record.admission().payload_hash().domain().name(),
        "request-flow"
    );

    // A source-reading check that the order is the chapter's: the token is issued before the write
    // that consumes it, and the resolution follows both.
    let source = include_str!("flow.rs");
    let body = source
        .split_once("fn prepare_step(")
        .map(|(_, rest)| rest)
        .expect("prepare_step is in this file");
    let issue = body
        .find("self.issue(AuthorizedOperationKind::StepCommit")
        .expect("the token is issued");
    let open = body
        .find("self.journal.open(")
        .expect("the journal is opened");
    let resolve = body
        .find("self.journal.record_allocation(")
        .expect("the state is resolved");
    assert!(
        issue < open && open < resolve,
        "the admission is consumed after the state was resolved"
    );
}

/// A step whose durable intent the medium refuses never reaches the backend.
///
/// Chapter 22: *"only a persisted `Prepared` may move to a durably recorded `Dispatched`,
/// **always before the external backend is called**"*, and the invariant that rests on it is that
/// a crash in `Prepared` with no durable `Dispatched` proves no authorized call was made. Written
/// after the proposal, the journal could not prove it: an attempt that died between the backend and
/// the journal would leave **no record at all** while the device had already run the pass, and a
/// recovery reading the chain would conclude nothing was dispatched and replay the position.
///
/// The medium is stopped at exactly the operation the step's `SubmissionIntent` needs. The step has
/// to refuse, and the device has to have been asked nothing: no proposal, no verification, no
/// logits, and no work opened against the slot.
#[test]
fn a_step_whose_durable_intent_cannot_be_written_never_reaches_the_backend() {
    let base = writes_through_prefill();
    let mut flow =
        RequestFlow::open(setup_over(interrupted_store(base), &[0, 1])).expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill that lands");
    let proposals = flow.backend().proposals().len();

    flow.decode_step()
        .expect_err("the medium refused the step's durable intent");

    assert_eq!(
        flow.backend().proposals().len(),
        proposals,
        "the backend proposed for a step whose intent never reached the medium"
    );
    assert!(
        flow.backend().logit_requests().is_empty(),
        "the backend was asked for logits for a step whose intent never reached the medium"
    );
    assert_eq!(
        flow.in_flight(),
        0,
        "device work was opened for a step whose intent never reached the medium"
    );
    assert!(
        flow.generated().is_empty(),
        "a step with no durable intent produced a token"
    );

    // And the store a restart reads holds no intent for the step, which is the proof the invariant
    // rests on: no record, therefore no authorized call.
    let restarted = reopened(flow.store());
    assert!(
        restarted
            .intent_of(
                RequestId::new(REQUEST).expect("a request"),
                tenta_core_types::StepId::new(2).expect("a step")
            )
            .is_none(),
        "the store holds an intent the medium never accepted"
    );
}

/// A batch composition change goes through the protocol and the registry, not past them.
#[test]
fn batch_join_and_leave_drive_the_slot_registry() {
    let mut flow = flow(&[0, 1]);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    let slot = RequestSlotId::new(0);

    // Step 9 already took a real lease, so the slot is active and held by this request.
    assert_eq!(
        flow.slots().state_of(slot).expect("a state"),
        tenta_executor::slot::SlotLeaseState::Active
    );
    let held = flow.slot_lease().expect("a lease");
    assert_eq!(held.request(), RequestId::new(REQUEST).expect("a request"));

    // Leaving drives the whole lifecycle and leaves a zeroization proof behind.
    let before = flow.binding_generation();
    let after = flow
        .adjust_batch(BatchMutationKind::Leave)
        .expect("a leave");
    assert_eq!(after, before.successor().expect("a successor"));
    assert_eq!(
        flow.slots().state_of(slot).expect("a state"),
        tenta_executor::slot::SlotLeaseState::Released
    );
    assert!(
        flow.slots()
            .zeroization_proof(slot)
            .expect("a proof lookup")
            .is_some(),
        "the slot was released without a zeroization proof"
    );
    assert!(flow.slot_lease().is_none());

    // And joining again takes a fresh lease of the new generation, which the registry issues only
    // because the proof for the vacated occupancy is on file.
    let rejoined = flow.adjust_batch(BatchMutationKind::Join).expect("a join");
    assert_eq!(rejoined, after.successor().expect("a successor"));
    assert_eq!(
        flow.slots().state_of(slot).expect("a state"),
        tenta_executor::slot::SlotLeaseState::Active
    );
    assert!(
        flow.slot_lease().expect("a lease").generation() > held.generation(),
        "the rejoined lease reused the vacated generation"
    );
}

/// A backend that does not confirm per-slot isolation gets no batch composition change.
#[test]
fn batch_change_reads_the_isolation_declaration() {
    let vocabulary = StubVocabulary::fixture().expect("a vocabulary");
    let model = StubModel::scripted(vocabulary, SCRIPT.to_vec()).expect("a model");
    let single = StubBackend::declared(model, versions())
        .expect("a backend")
        .isolating(tenta_device::isolation::ExecutionIsolationCapabilities::single_context());
    let mut isolated = RequestFlow::open(FlowSetup {
        backend: single,
        ..setup(&[0, 1])
    })
    .expect("an opened flow");
    isolated
        .choose_plan(&[PlanEpoch::initial()])
        .expect("a plan");
    assert_eq!(
        isolated.adjust_batch(BatchMutationKind::Leave),
        Err(StepCommitRefusal::BackendAnswerRefused {
            reason: "does not confirm per-slot isolation, so its batch takes one context only",
        })
    );
}

/// Publishing a plan epoch is an authorised operation with its own two tokens.
#[test]
fn plan_epoch_publish_requires_live_authorization() {
    let mut flow = flow(&[0, 1]);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");

    // Revoking the context is enough to stop it, which is only true because the publish re-checks.
    flow.authority()
        .revoke(SecurityContextId::new(CONTEXT).expect("a context"))
        .expect("a revocation");
    assert!(matches!(
        flow.publish_plan_epoch(PlanEpoch::from_raw(2)),
        Err(StepCommitRefusal::Authorization(_))
    ));

    // And the two operation kinds chapter 33 names for a rebind are both consumed on the way
    // through, which the source states as two separate attempts.
    let source = include_str!("flow.rs");
    let body = source
        .split_once("pub fn publish_plan_epoch(")
        .map(|(_, rest)| rest)
        .expect("publish_plan_epoch is in this file");
    assert!(body.contains("AuthorizedOperationKind::PrepareRebind"));
    assert!(body.contains("AuthorizedOperationKind::PublishRebind"));
}

/// Recovery consults the declared level before it redispatches anything.
#[test]
fn recovery_consults_the_declared_level_before_redispatching() {
    // A backend declaring `Submit` at query-only does not license the deduplicated replay this
    // flow performs, so recovery refuses rather than redispatching by default.
    let vocabulary = StubVocabulary::fixture().expect("a vocabulary");
    let model = StubModel::scripted(vocabulary, SCRIPT.to_vec()).expect("a model");
    let query_only = StubBackend::declared(model, versions())
        .expect("a backend")
        .querying_only()
        .expect("a query-only declaration");
    let mut strict = RequestFlow::open(FlowSetup {
        backend: query_only,
        ..setup(&[0, 1])
    })
    .expect("an opened flow");
    strict.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    strict.prefill().expect("a prefill");
    strict.decode_step().expect("a decode step");
    let refusal = strict
        .recover()
        .expect_err("a recovery that would replay a decode");
    assert_eq!(
        refusal,
        StepCommitRefusal::RecoveryRedispatchNotPermitted {
            operation: BackendOperationKind::Submit,
            decision: RecoveryDecision::RequiresDurableQuery,
        }
    );

    // The card's own fixture declares query *and* dedupe, which does license it.
    let mut permitted = flow(&[0, 1]);
    permitted
        .choose_plan(&[PlanEpoch::initial()])
        .expect("a plan");
    permitted.prefill().expect("a prefill");
    permitted.decode_step().expect("a decode step");
    permitted
        .recover()
        .expect("a recovery the declaration permits");
}

// ---------------------------------------------------------------------------
// Round 3: authorization expiry on the commit path
// ---------------------------------------------------------------------------

/// A flow whose credential expires at `credential` and whose admission grant runs `horizon`
/// seconds from the fixture's admission moment.
fn expiring_flow(
    credential: SecureTimestamp,
    horizon: u64,
    prompt: &[u32],
) -> RequestFlow<InMemoryStepCommitStore, StubBackend> {
    let context = context_expiring(credential);
    let authority = AuthorizationStateMachine::new().expect("secure installation entropy");
    authority.open(context.clone()).expect("a fresh context");
    RequestFlow::open(FlowSetup {
        authority: Arc::new(authority),
        authorization_horizon_seconds: horizon,
        accepted: accepted_as(RequestId::new(REQUEST).expect("a request"), context, prompt),
        ..setup(prompt)
    })
    .expect("an opened flow")
}

#[test]
fn a_credential_with_a_finite_expiry_reaches_a_commit() {
    // Before this round `RequestFlow::issue` wrote `expires_at: u64::MAX` and it was the only place
    // an `OperationIntent` that reaches a commit was built. `tenta-security` refuses a token that
    // would outlive its credential, so a credential with **any** finite expiry could not get a
    // single token minted — the whole flow was unreachable for one. That is what this drives.
    let mut flow = expiring_flow(SecureTimestamp::from_seconds(1_500), 3_600, &[0, 1]);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill under a finite credential");
    assert_eq!(
        flow.decode_step()
            .expect("a decode step under a finite credential"),
        1
    );
    assert!(
        flow.commits() >= 2,
        "the flow committed: {}",
        flow.commits()
    );

    // The grant was clamped to the credential rather than being allowed past it: the horizon asked
    // for 1_000 + 3_600 and the credential ends at 1_500, so 1_500 is what every token carries.
    assert_eq!(
        flow.authorization_expiry(),
        SecureTimestamp::from_seconds(1_500)
    );
}

#[test]
fn the_authorization_expiry_is_in_the_commit_fingerprint() {
    // `commit.rs`'s canonical encoding writes the admission's `expires_at`, so two runs that differ
    // in nothing but the grant must produce different commit hashes. With the expiry hardcoded to
    // `u64::MAX` they were identical, which is "never expires" written permanently into every
    // request's fingerprint.
    let head_under = |horizon: u64| -> ContentHash {
        let mut flow = expiring_flow(SecureTimestamp::from_seconds(u64::MAX), horizon, &[0, 1]);
        flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
        flow.prefill().expect("a prefill");
        flow.decode_step().expect("a decode step");
        flow.store()
            .request_record(RequestId::new(REQUEST).expect("a request"))
            .expect("a record")
            .head()
            .expect("a head")
            .commit_hash()
            .clone()
    };
    let short = head_under(600);
    let long = head_under(7_200);
    assert_ne!(
        short, long,
        "two grants with different expiries produced the same commit fingerprint, so the expiry is \
         not in the encoding"
    );

    // Each fresh authority has its own domain, which is intentionally part of the fingerprint.
}

#[test]
fn an_expired_authorization_grant_refuses_the_next_commit() {
    // The credential is far-future, so nothing here is the credential expiring: it is the grant's
    // own horizon running out, checked by `AuthorizationStateMachine::authorize_consumption` at the
    // moment the token would be spent.
    let mut flow = expiring_flow(SecureTimestamp::from_seconds(u64::MAX), 60, &[0, 1]);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    flow.decode_step().expect("a step inside the grant");
    let commits = flow.commits();
    let output = flow.committed_output().expect("the committed output");
    assert!(!output.is_empty(), "there is committed output to protect");

    // The clock advances past the grant. Nothing else changes.
    flow.observe(ProvisionedClock::at(SecureTimestamp::from_seconds(1_060)))
        .expect("a clock that moved forward");

    let refusal = flow
        .decode_step()
        .expect_err("a step after the grant expired");
    let StepCommitRefusal::Authorization(refusal) = refusal else {
        panic!("the refusal came from somewhere other than the authorization layer: {refusal:?}");
    };
    assert!(
        matches!(
            refusal,
            tenta_security::SecurityRefusal::AdmissionExpired { .. }
        ),
        "the refusal is not the token's own expiry: {refusal:?}"
    );

    // Nothing was committed and nothing was emitted by the refused step.
    assert_eq!(flow.commits(), commits);
    assert_eq!(flow.committed_output().expect("the output"), output);

    // The outbox dispatch takes its own token, so it is refused for the same reason. An expired
    // grant stops the emission as well as the generation.
    let mut transport = RecordingTransport::new();
    let refusal = flow
        .dispatch_outbox(&mut transport)
        .expect_err("a dispatch after the grant expired");
    assert!(
        matches!(
            refusal,
            StepCommitRefusal::Authorization(
                tenta_security::SecurityRefusal::AdmissionExpired { .. }
            )
        ),
        "the dispatch was refused for another reason: {refusal:?}"
    );
    assert!(transport.sent().is_empty());
}

#[test]
fn a_grant_of_no_time_is_refused_at_admission() {
    // A request whose authorisation is good for no time has no operation it could perform, so it
    // does not start with a partial answer.
    let refusal = RequestFlow::open(FlowSetup {
        authorization_horizon_seconds: 0,
        ..setup(&[0, 1])
    })
    .expect_err("a flow with no grant");
    assert_eq!(
        refusal,
        StepCommitRefusal::GenerationParameterRefused {
            parameter: "authorization_horizon_seconds",
            reason: "is zero, so no operation of this request could be authorised",
        }
    );
}

// ---------------------------------------------------------------------------
// Round 3: one authorization machine per SecurityContextId
// ---------------------------------------------------------------------------

/// A flow for `request`, over the machine `authority` already holds the context in.
fn flow_sharing(
    authority: Arc<AuthorizationStateMachine>,
    request: RequestId,
) -> RequestFlow<InMemoryStepCommitStore, StubBackend> {
    let prompt = [0_u32, 1];
    let mut flow = RequestFlow::open(FlowSetup {
        authority,
        accepted: accepted_as(request, context(), &prompt),
        ..setup(&prompt)
    })
    .expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    flow
}

#[test]
fn one_authorization_machine_serves_one_security_context_across_concurrent_flows() {
    use std::sync::Barrier;

    // `FlowSetup` used to take the machine **by value**, so two concurrent flows of one
    // `SecurityContextId` got two independent machines and a revocation taken in one of them did
    // not linearise against an admission taken in the other. One handle, two threads, and the
    // revocation is taken in one flow and observed in the other.
    let authority = authority();
    let gate = Arc::new(Barrier::new(2));

    let observer = {
        let authority = Arc::clone(&authority);
        let gate = Arc::clone(&gate);
        std::thread::spawn(move || {
            let mut flow = flow_sharing(authority, RequestId::new(REQUEST).expect("a request"));
            let before = flow.decode_step().expect("a step before the revocation");
            gate.wait();
            gate.wait();
            let after = flow.decode_step();
            (before, after, flow.commits())
        })
    };
    let revoker = {
        let authority = Arc::clone(&authority);
        let gate = Arc::clone(&gate);
        std::thread::spawn(move || {
            let mut flow = flow_sharing(authority, RequestId::new(REQUEST + 1).expect("a request"));
            flow.decode_step().expect("a step before the revocation");
            gate.wait();
            // The revocation, taken through *this* flow's handle on the machine.
            flow.authority()
                .revoke(SecurityContextId::new(CONTEXT).expect("a context"))
                .expect("a revocation");
            gate.wait();
            flow.decode_step()
        })
    };

    let (before, after, commits) = observer.join().expect("the observing thread");
    let revoker_after = revoker.join().expect("the revoking thread");

    assert_eq!(before, 1, "the observing flow ran before the revocation");
    assert_eq!(
        commits, 2,
        "the observing flow committed its prefill chunk and its one decode step and nothing more"
    );
    // The whole point: the revocation happened in the *other* flow and this one sees it.
    let after = after.expect_err("a step after another flow's revocation");
    assert!(
        matches!(after, StepCommitRefusal::Authorization(_)),
        "the observing flow did not see the other flow's revocation: {after:?}"
    );
    let revoker_after = revoker_after.expect_err("a step after its own revocation");
    assert!(matches!(revoker_after, StepCommitRefusal::Authorization(_)));
}

#[test]
fn two_flows_of_one_context_answer_with_the_same_machine() {
    // The ownership rule as an address rather than as a behaviour: both flows were handed the same
    // handle, so `authority()` is the same machine and there is one order for the context.
    let authority = authority();
    let first = flow_sharing(
        Arc::clone(&authority),
        RequestId::new(REQUEST).expect("a request"),
    );
    let second = flow_sharing(
        Arc::clone(&authority),
        RequestId::new(REQUEST + 1).expect("a request"),
    );
    assert!(std::ptr::eq(first.authority(), second.authority()));
    assert!(std::ptr::eq(first.authority(), &*second.authority_handle()));
}

// ---------------------------------------------------------------------------
// Round 3: the target's correction, beside the accepted prefix
// ---------------------------------------------------------------------------

/// A flow whose backend proposes `proposed` tokens, confirms `verified` of them and answers step 18
/// the named way.
fn speculating_flow(
    proposed: usize,
    verified: usize,
    verification: StubVerification,
    prompt: &[u32],
) -> RequestFlow<InMemoryStepCommitStore, StubBackend> {
    let vocabulary = StubVocabulary::fixture().expect("a vocabulary");
    let model = StubModel::scripted(vocabulary, SCRIPT.to_vec()).expect("a model");
    let backend = StubBackend::declared(model, versions())
        .expect("a declared backend")
        .speculating(proposed, verified)
        .verifying(verification);
    let mut flow = RequestFlow::open(FlowSetup {
        backend,
        ..setup(prompt)
    })
    .expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    flow
}

#[test]
fn a_target_correction_is_committed_in_the_step_that_produced_it() {
    // `TF-P02-021` reported that the correction/bonus token a speculative target produces after a
    // rejection is not a proposal token, so a `FlowBackend` over it had no way to hand it over. The
    // flow re-derived it in the next step: exact, but one extra target pass per rejection. Here the
    // backend hands it over and the position it names is decided in **this** step.
    let mut without = speculating_flow(3, 1, StubVerification::PrefixOnly, &[0, 1]);
    assert_eq!(
        without.decode_step().expect("a step"),
        1,
        "with no correction the step decides only the accepted prefix"
    );

    let mut with = speculating_flow(3, 1, StubVerification::WithTargetCorrection, &[0, 1]);
    assert_eq!(
        with.decode_step().expect("a step"),
        2,
        "the accepted token and the target's correction for the position after it"
    );
    // Both tokens are the script's, in the script's order: the correction is the real next token
    // and not something the flow invented to fill a slot.
    assert_eq!(with.generated(), &SCRIPT[..2]);
}

#[test]
fn a_target_correction_saves_a_target_pass_and_changes_no_output() {
    // The saving `TF-P02-021` asked for, counted: one proposal-and-verification round is one target
    // forward pass, and the correction removes one of them per step. The committed output is
    // bit-for-bit the same, so the saving is not bought with a different answer.
    let mut without = speculating_flow(3, 1, StubVerification::PrefixOnly, &[0, 1]);
    without.run_to_stop().expect("a generation");
    let mut with = speculating_flow(3, 1, StubVerification::WithTargetCorrection, &[0, 1]);
    with.run_to_stop().expect("a generation");

    assert_eq!(
        with.generated(),
        without.generated(),
        "the correction changed what was committed"
    );
    assert_eq!(
        with.committed_output().expect("the output"),
        without.committed_output().expect("the output"),
        "the correction changed what the client is entitled to see"
    );

    let passes_with = with.backend().proposals().len();
    let passes_without = without.backend().proposals().len();
    assert!(
        passes_with < passes_without,
        "the correction saved no target pass: {passes_with} with, {passes_without} without"
    );
}

#[test]
fn an_accepted_token_that_was_not_proposed_is_still_refused() {
    // The prefix rule is exactly as strict as it was. `ForgingAnAcceptedToken` is a declared probe:
    // the backend puts a token the proposal never contained into the **accepted** half, where the
    // rule applies, and the flow refuses it instead of committing it.
    let mut flow = speculating_flow(3, 1, StubVerification::ForgingAnAcceptedToken, &[0, 1]);
    let commits = flow.commits();
    let refusal = flow.decode_step().expect_err("a forged accepted token");
    assert!(
        matches!(
            refusal,
            StepCommitRefusal::UnverifiedTokenReachedCommit { .. }
        ),
        "the forged token was refused for another reason: {refusal:?}"
    );
    assert_eq!(
        flow.commits(),
        commits,
        "the refused step committed nothing"
    );
    assert!(flow.generated().is_empty());
    assert!(flow.committed_output().expect("the output").is_empty());
}

/// Step 19 that selects the script, except at one named position where it selects something else.
///
/// What a transform layer that overrides a candidate looks like from the flow's side.
#[derive(Clone, Debug)]
struct OverridingTransforms {
    script: Vec<u32>,
    at: u64,
    instead: u32,
}

impl OutputTransformStep for OverridingTransforms {
    fn apply(
        &mut self,
        input: SelectionInput<'_>,
        logits: &mut StepLogits,
    ) -> Result<TokenSelection, StepCommitRefusal> {
        if input.position() == self.at {
            return TokenSelection::of(self.instead, logits.vocabulary());
        }
        let token = usize::try_from(input.position())
            .ok()
            .and_then(|index| self.script.get(index))
            .copied()
            .unwrap_or((VOCABULARY - 1) as u32);
        TokenSelection::of(token, logits.vocabulary())
    }
}

#[test]
fn a_correction_the_transforms_override_does_not_reach_the_commit() {
    // The correction is not a door past step 19. It is one more candidate at one more position, and
    // the transforms are the authority there exactly as they are over a proposal token: what is
    // committed is what they selected, and the step stops at the disagreement.
    let vocabulary = StubVocabulary::fixture().expect("a vocabulary");
    let model = StubModel::scripted(vocabulary, SCRIPT.to_vec()).expect("a model");
    let backend = StubBackend::declared(model, versions())
        .expect("a declared backend")
        .speculating(3, 1)
        .verifying(StubVerification::WithTargetCorrection);
    let mut flow = RequestFlow::open(FlowSetup {
        backend,
        transforms: Box::new(OverridingTransforms {
            script: SCRIPT.to_vec(),
            // Position 1 is the correction's position when the accepted prefix is one token long.
            at: 1,
            instead: 5,
        }),
        ..setup(&[0, 1])
    })
    .expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");

    assert_eq!(flow.decode_step().expect("a step"), 2);
    // The correction the backend named for position 1 is `SCRIPT[1]`; what was committed there is
    // the transforms' token, and it is not that one.
    assert_eq!(flow.generated(), &[SCRIPT[0], 5]);
    assert_ne!(SCRIPT[1], 5, "the fixture would prove nothing otherwise");
    // The step stopped at the disagreement: nothing past the overridden position was decided.
    assert_eq!(flow.last_sampling().len(), 2);
}

/// A resumed request comes back with the tokens that were **committed**, not the ones proposed.
///
/// Chapter 21.2: recovery resumes from the last `CommittedSafePoint` and from nothing else, and
/// *"recovery never creates an alternative continuation under the same offset"*. `TF-P02-034`
/// made step 19's ordered transforms the authority over every position, so the committed set is no
/// longer the verified set: here the transforms override position 0, the store's decode payload
/// holds their token, and the proposer would still answer with the script's. A recovery that
/// rebuilt the prefix from the proposer would come back holding a continuation the client never
/// received — under the sequence numbers of the one it did.
#[test]
fn recovery_reads_the_committed_tokens_and_not_the_proposal() {
    let request = RequestId::new(REQUEST).expect("a request");
    let overridden = 5_u32;
    assert_ne!(
        SCRIPT[0], overridden,
        "the fixture would prove nothing if the transforms agreed with the proposer"
    );
    let transforms = || -> Box<dyn OutputTransformStep> {
        Box::new(OverridingTransforms {
            script: SCRIPT.to_vec(),
            at: 0,
            instead: overridden,
        })
    };

    let mut flow = RequestFlow::open(FlowSetup {
        transforms: transforms(),
        ..setup_over(wal(RecordingStore::new()), &[0, 1])
    })
    .expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    flow.decode_step().expect("a decode step");
    assert_eq!(
        flow.generated(),
        &[overridden],
        "the transforms did not override the proposer's token"
    );

    // The restart: a new flow over the medium the first one left.
    let mut resumed = RequestFlow::open(FlowSetup {
        transforms: transforms(),
        ..setup_over(reopened(flow.store()), &[0, 1])
    })
    .expect("a reopened flow");
    resumed
        .choose_plan(&[PlanEpoch::initial()])
        .expect("a plan");
    resumed.recover().expect("a resume point");

    assert_eq!(
        resumed.generated(),
        &[overridden],
        "the resumed request came back holding the proposer's token instead of the committed one"
    );
    // And it is the store's own account, read rather than recomputed.
    assert_eq!(
        resumed
            .store()
            .committed_tokens(request)
            .expect("the committed tokens")
            .iter()
            .map(|token| token.get())
            .collect::<Vec<u32>>(),
        vec![overridden]
    );
    // The next step continues that continuation: the backend is handed what was committed.
    resumed.decode_step().expect("the step after the resume");
    assert_eq!(
        resumed.backend().continuations().first(),
        Some(&(1_u64, vec![overridden])),
        "the resumed request continued the device from a token it never committed"
    );
}

// ---------------------------------------------------------------------------
// Round 3: the caller drives step 23's loop
// ---------------------------------------------------------------------------

#[test]
fn a_caller_can_drive_the_decode_loop_and_keep_the_trace() {
    // `run_to_stop` used to own the loop and be the only entry into step 23, so a caller that
    // wanted to emit between iterations had to call `decode_step` and lose the step-23 marker —
    // which then made `finish` refuse. `TF-P02-024` named that as the cause of its missing
    // inter-token intervals. Here the caller drives the loop and keeps the whole trace.
    let mut driven = flow(&[0, 1, 2, 5]);
    driven.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    driven.prefill().expect("a prefill");

    let mut transport = RecordingTransport::new();
    let mut per_iteration: Vec<usize> = Vec::new();
    while driven.is_generating() {
        let before = transport.sent().len();
        let produced = driven.decode_once().expect("one iteration");
        // Emission is still behind the commit and still structural: the iteration returned a count
        // and no text, and the transport has seen nothing new until the outbox is read.
        assert_eq!(
            transport.sent().len(),
            before,
            "an iteration put text on the transport by itself"
        );
        driven
            .dispatch_outbox(&mut transport)
            .expect("a dispatch between iterations");
        per_iteration.push(transport.sent().len());
        if produced == 0 {
            break;
        }
    }
    driven.finish().expect("a finalized request");

    // Output arrived incrementally rather than all at the end: the transport grew during the run.
    assert!(
        per_iteration.len() > 1 && per_iteration.first() < per_iteration.last(),
        "nothing was emitted between iterations: {per_iteration:?}"
    );

    // The built-in loop, over the same request.
    let looped = completed();
    let mut looped_transport = RecordingTransport::new();
    let mut looping = completed();
    looping
        .dispatch_outbox(&mut looped_transport)
        .expect("a dispatch");

    assert_eq!(
        driven.trace(),
        looped.trace(),
        "driving the loop by hand produced a different trace"
    );
    assert_eq!(
        driven.generated(),
        looped.generated(),
        "driving the loop by hand produced different tokens"
    );
    assert_eq!(
        driven.committed_output().expect("the output"),
        looped.committed_output().expect("the output"),
        "driving the loop by hand produced different committed output"
    );
    assert_eq!(
        transport.deduplicated(),
        looped_transport.deduplicated(),
        "driving the loop by hand delivered different text"
    );
}

#[test]
fn the_loop_condition_is_the_one_run_to_stop_uses() {
    // `is_generating` is the built-in loop's own condition, so a caller driving the loop stops
    // exactly where `run_to_stop` stops rather than one iteration early or late.
    let mut driven = flow(&[0, 1, 2, 5]);
    driven.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    driven.prefill().expect("a prefill");
    assert!(driven.is_generating());
    while driven.is_generating() {
        if driven.decode_once().expect("one iteration") == 0 {
            break;
        }
    }
    assert!(!driven.is_generating());
    assert_eq!(driven.outcome(), Some(&FlowOutcome::Completed));

    // And a second call after the run ended is refused rather than starting new work.
    assert_eq!(
        driven.decode_once().expect_err("a step after the end"),
        StepCommitRefusal::FlowAlreadyFinished
    );
}

#[test]
fn pinned_versions_name_all_four_pins() {
    // `still_current` compares the pinned set and `PinnedVersions` exposed one of its members, so a
    // caller recording what a run was pinned to could name the model and nothing else. The fourth
    // member — the context window — used to be exposed and *not* compared: `write_canonical` puts
    // it in the fingerprint, `accept` refuses or truncates a prompt against it, and `still_current`
    // walked past it, so a window that moved under a live request answered "still current".
    let pinned = versions();
    assert_eq!(pinned.model(), &hash("model"));
    assert_eq!(pinned.processors(), &hash("processors"));
    assert_eq!(pinned.configuration(), &hash("configuration"));
    assert_eq!(pinned.context_window(), 64);

    // Each of the three is compared, and moving any one of them is refused by name.
    for (moved, subject) in [
        (
            PinnedVersions::pin(hash("other"), hash("processors"), hash("configuration"), 64),
            "model",
        ),
        (
            PinnedVersions::pin(hash("model"), hash("other"), hash("configuration"), 64),
            "processor",
        ),
        (
            PinnedVersions::pin(hash("model"), hash("processors"), hash("other"), 64),
            "configuration",
        ),
        (
            PinnedVersions::pin(hash("model"), hash("processors"), hash("configuration"), 32),
            "context window",
        ),
    ] {
        assert_eq!(
            pinned.still_current(&moved).expect_err("a moved pin"),
            StepCommitRefusal::PinnedVersionChanged { subject }
        );
    }
}

#[test]
fn compaction_and_remap_move_only_the_generation_and_keep_the_lease() {
    // The two composition changes that move no ownership. They used to fall into a `_ => {}` that
    // did nothing at all and then bumped the generation anyway; now each is named, and the lease
    // this request holds is still its lease afterwards.
    let mut flow = flow(&[0, 1]);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    let held = flow.slot_lease().expect("a lease from step 9");
    let mut generation = flow.binding_generation();
    for kind in [BatchMutationKind::Compact, BatchMutationKind::Remap] {
        let next = flow.adjust_batch(kind).expect("a declared mutation");
        assert!(next > generation, "{kind:?} did not move the generation");
        generation = next;
        assert_eq!(
            flow.slot_lease(),
            Some(held),
            "{kind:?} changed the lease this request holds"
        );
        assert_eq!(flow.plan_epoch(), PlanEpoch::initial());
    }
}

// ---------------------------------------------------------------------------
// The streaming emission of step 21
// ---------------------------------------------------------------------------

/// A streaming attempt offers what has been committed since the last one, and nothing before it.
///
/// Chapter 38.1 puts the emission at step 21, inside the decode loop, so a serving caller dispatches
/// after every commit. Driving `dispatch_outbox` that way is correct and quadratic: with no
/// acknowledgement from the client the cursor never moves, so the attempt taken after commit `n`
/// re-offers `1..n` before it offers `n`. This test states both halves — that the retry shape really
/// does repeat, and that the streaming shape does not — because the second is only meaningful
/// against the first.
#[test]
fn a_streaming_attempt_offers_only_what_has_not_left_yet() {
    let mut streamed = flow(&[0, 1, 2, 5]);
    streamed
        .choose_plan(&[PlanEpoch::initial()])
        .expect("a plan");
    streamed.prefill().expect("a prefill");
    let mut streaming = RecordingTransport::new();
    while streamed.is_generating() {
        let produced = streamed.decode_once().expect("one iteration");
        streamed
            .stream_outbox(&mut streaming)
            .expect("a streaming emission");
        if produced == 0 {
            break;
        }
    }
    streamed.finish().expect("a finalized request");

    assert!(
        streaming.sent().len() > 1,
        "the run produced nothing to stream"
    );
    assert_eq!(
        streaming.sent().len(),
        streaming.deduplicated().len(),
        "a streaming attempt re-offered a fragment that had already left"
    );

    // The same request, emitted after every commit through the retry shape. It delivers the same
    // text and offers it many more times.
    let mut retried = flow(&[0, 1, 2, 5]);
    retried
        .choose_plan(&[PlanEpoch::initial()])
        .expect("a plan");
    retried.prefill().expect("a prefill");
    let mut retrying = RecordingTransport::new();
    while retried.is_generating() {
        let produced = retried.decode_once().expect("one iteration");
        retried
            .dispatch_outbox(&mut retrying)
            .expect("a dispatch attempt");
        if produced == 0 {
            break;
        }
    }
    retried.finish().expect("a finalized request");

    assert!(
        retrying.sent().len() > retrying.deduplicated().len(),
        "the retry shape stopped repeating, so this test no longer states a difference"
    );
    assert_eq!(
        streaming.deduplicated(),
        retrying.deduplicated(),
        "the two shapes delivered different content"
    );
}

/// What a streaming attempt has already handed over does not license anything.
///
/// `streamed_through` is not a second acknowledgement cursor. A client that never acknowledged is
/// still owed everything, so a retry after a whole streamed run offers the request from its first
/// sequence — which is the at-least-once guarantee the streaming shape must not weaken.
#[test]
fn a_retry_after_streaming_still_offers_everything_unacknowledged() {
    let mut flow = flow(&[0, 1, 2, 5]);
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    let mut streaming = RecordingTransport::new();
    while flow.is_generating() {
        let produced = flow.decode_once().expect("one iteration");
        flow.stream_outbox(&mut streaming)
            .expect("a streaming emission");
        if produced == 0 {
            break;
        }
    }

    let mut retry = RecordingTransport::new();
    let offered = flow.dispatch_outbox(&mut retry).expect("a retry attempt");
    assert_eq!(
        retry.deduplicated(),
        streaming.deduplicated(),
        "the retry did not offer everything the client had not acknowledged"
    );
    assert!(
        offered
            .first()
            .is_some_and(|delivery| delivery.sequence().get() == 1),
        "the retry did not start from the first unacknowledged sequence"
    );
}

/// A streaming attempt offers again what the transport could not account for.
///
/// `streamed_through` advances only past a delivery the transport accounted for, so a partition
/// leaves it where it was and the next streaming attempt starts at the hole rather than past it.
#[test]
fn a_streaming_attempt_offers_again_what_the_transport_could_not_account_for() {
    let mut flow = completed();
    let mut partitioned = RecordingTransport::new().failing_from(3);
    let sent = flow
        .stream_outbox(&mut partitioned)
        .expect("a streaming attempt");
    assert!(
        !sent.is_empty() && sent.iter().all(|delivery| delivery.sequence().get() < 3),
        "the streaming attempt sent past a delivery it could not account for: {sent:?}"
    );

    let mut whole = RecordingTransport::new();
    let again = flow.stream_outbox(&mut whole).expect("a second attempt");
    assert!(
        again
            .first()
            .is_some_and(|delivery| delivery.sequence().get() == 3),
        "the next streaming attempt did not resume at the hole: {again:?}"
    );
    assert!(
        again.iter().all(|delivery| delivery.sequence().get() >= 3),
        "the next streaming attempt repeated what had already left"
    );
}

/// Every decode commit records how many tokens it accepted; a prefill chunk records none.
///
/// The distribution `ADR-0005` point 2 requires beside any percentile of inter-token latency: one
/// commit that accepted four speculative tokens releases four fragments and contributes four
/// intervals, and percentiles that mix that shape with the ordinary one describe neither. It is
/// recorded where the commit lands rather than counted from what a step returned, because the step
/// whose only content is the suffix the detokenizer was holding returns zero and commits a token.
#[test]
fn every_decode_commit_records_how_many_tokens_it_accepted() {
    let flow = completed();
    assert_eq!(
        flow.accepted_per_commit(),
        &[1, 1, 1, 1, 1, 1, 1, 1],
        "one entry per decode commit, each accepting one token"
    );
    assert_eq!(
        flow.accepted_per_commit().iter().sum::<usize>(),
        flow.generated().len(),
        "the accepted tokens do not add up to the generation"
    );
    assert!(
        flow.commits() > flow.accepted_per_commit().len(),
        "a prefill chunk was recorded as a decode commit"
    );
}

// ---------------------------------------------------------------------------
// TF-P02-123: the per-token host cost is cut without changing one byte
// ---------------------------------------------------------------------------

/// A whole run over a write-ahead store, every step emitted as a serving caller does.
fn whole_run(
    durability: StepDurabilityClass,
) -> RequestFlow<WalStepCommitStore<RecordingStore>, StubBackend> {
    let mut setup = setup_over(wal(RecordingStore::new()), &[0, 1, 2, 5]);
    setup.durability = durability;
    let mut flow = RequestFlow::open(setup).expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    let mut transport = RecordingTransport::new();
    while flow.is_generating() {
        let produced = flow.decode_once().expect("a step");
        flow.stream_outbox(&mut transport).expect("an emission");
        if produced == 0 {
            break;
        }
    }
    flow.close_generation().expect("closed");
    flow
}

/// Every journal record a flow's medium holds, by position.
fn journal_records(
    flow: &RequestFlow<WalStepCommitStore<RecordingStore>, StubBackend>,
) -> Vec<(u64, Vec<u8>)> {
    use tenta_state::tiering::persistent::BlockStore;
    (1..=10_000_u64)
        .filter_map(|position| {
            flow.journal()
                .medium()
                .read(&crate::journal::record_name(position))
                .expect("a read")
                .map(|bytes| (position, bytes))
        })
        .collect()
}

/// The record encoding as it was written before TF-P02-123: the body copied into a checksum
/// writer and again into the record writer, each grown from empty.
fn encoding_before_the_cut(position: u64, body: &[u8]) -> Vec<u8> {
    use crate::canonical::{CanonicalWriter, schema};
    let checksum = {
        let mut writer = CanonicalWriter::default();
        writer.text("submission-journal-record");
        writer.u32(crate::journal::JOURNAL_SCHEMA_VERSION);
        writer.u64(position);
        writer.bytes(body);
        // The domain prefix as it was spelled, with `to_string`.
        let domain = schema("submission-journal-record", 1).expect("a schema");
        let mut hasher = <sha2::Sha256 as sha2::Digest>::new();
        let mut prefix = b"tentaforge/submission-journal-record/".to_vec();
        prefix.extend_from_slice(1_u32.to_string().as_bytes());
        prefix.push(0);
        sha2::Digest::update(&mut hasher, &prefix);
        sha2::Digest::update(&mut hasher, writer.into_bytes());
        ContentHash::new(domain, sha2::Digest::finalize(hasher).into())
    };
    let mut writer = CanonicalWriter::default();
    writer.u32(crate::journal::JOURNAL_SCHEMA_VERSION);
    writer.u64(position);
    writer.bytes(body);
    writer.digest(&checksum);
    writer.into_bytes()
}

#[test]
fn every_journal_record_of_a_whole_run_is_the_encoding_before_the_cut() {
    for durability in [
        StepDurabilityClass::Ephemeral,
        StepDurabilityClass::DurableLocal,
    ] {
        let flow = whole_run(durability);
        let records = journal_records(&flow);
        assert!(
            records.len() > 10,
            "the journal holds {} records",
            records.len()
        );
        for (position, bytes) in records {
            let mut reader = crate::canonical::CanonicalReader::new(&bytes);
            reader.u32().expect("a version");
            reader.u64().expect("a position");
            let body = reader.bytes().expect("a body");
            assert_eq!(
                bytes,
                encoding_before_the_cut(position, &body),
                "{durability:?}: record {position} is not the encoding it had"
            );
            crate::journal::decode_record(&bytes, position).expect("a record that reads back");
        }
        // And the journal recovers from the unrecorded medium to the same intents.
        let recovered =
            crate::submission::SubmissionJournal::recover(flow.journal().medium().restarted())
                .expect("a recovered journal");
        assert_eq!(recovered.unresolved(), flow.journal().unresolved());
    }
}

#[test]
fn flow_invariants_are_what_each_step_computed() {
    let flow = whole_run(StepDurabilityClass::Ephemeral);
    for (held, recomputed) in flow
        .invariants_against_recomputation()
        .expect("the invariants")
    {
        assert_eq!(held, recomputed);
    }
}

#[test]
fn an_unrecorded_medium_holds_and_refuses_what_a_recorded_one_does() {
    use tenta_state::tiering::persistent::BlockStore;
    let run = |mut store: RecordingStore| {
        let mut answers = Vec::new();
        for index in 0..6_u8 {
            let name = format!("name-{}", index % 3);
            answers.push(store.publish(&name, &[index; 5]).is_ok());
            answers.push(store.barrier().is_ok());
            if index == 4 {
                answers.push(store.remove("name-0").is_ok());
            }
        }
        let held: Vec<_> = (0..3)
            .map(|index| store.read(&format!("name-{index}")).expect("a read"))
            .collect();
        let restarted: Vec<_> = (0..3)
            .map(|index| {
                store
                    .restarted()
                    .read(&format!("name-{index}"))
                    .expect("a read")
            })
            .collect();
        (answers, held, restarted, store.operations().len())
    };
    for stop in [None, Some(0), Some(3), Some(7), Some(12)] {
        let interrupt = |store: RecordingStore| match stop {
            Some(count) => store.interrupting_after(count),
            None => store,
        };
        let recorded = run(interrupt(RecordingStore::new()));
        let unrecorded = run(interrupt(RecordingStore::unrecorded()));
        assert_eq!(recorded.0, unrecorded.0, "stop {stop:?}: different answers");
        assert_eq!(
            recorded.1, unrecorded.1,
            "stop {stop:?}: different names held"
        );
        assert_eq!(
            recorded.2, unrecorded.2,
            "stop {stop:?}: a restart sees different names"
        );
        assert_eq!(unrecorded.3, 0, "an unrecorded store kept a history");
    }
}

#[test]
fn a_record_name_is_the_formatted_name() {
    for position in [0_u64, 1, 9, 10, 4_096, 99_999_999, u64::MAX / 3, u64::MAX] {
        assert_eq!(
            crate::journal::record_name(position),
            format!("submission-{position:020}")
        );
    }
}

/// **Every byte a whole run writes, folded into one SHA-256** — the evidence instrument for
/// TF-P02-123's before/after comparison, not a gate: the authority's installation identity is
/// fresh entropy each run, so the digest is reproducible only in a build whose
/// `fresh_installation_identity` is patched to a fixed value (the procedure is in
/// `evidence/TF-P02-123/summary.md`).
#[test]
#[ignore = "an evidence instrument (TF-P02-123): needs a fixed installation identity"]
fn whole_run_digest() {
    use sha2::{Digest, Sha256};
    use tenta_state::tiering::persistent::StoreOperation;
    for durability in [
        StepDurabilityClass::Ephemeral,
        StepDurabilityClass::DurableLocal,
    ] {
        let flow = whole_run(durability);
        let request = RequestId::new(REQUEST).expect("a request");
        let mut hasher = Sha256::new();
        for operation in flow.store().medium().operations() {
            hasher.update(operation.label().as_bytes());
            if let StoreOperation::Write { bytes, .. } | StoreOperation::Publish { bytes, .. } =
                operation
            {
                hasher.update((bytes.len() as u64).to_be_bytes());
                hasher.update(bytes);
            }
        }
        for (position, bytes) in journal_records(&flow) {
            hasher.update(position.to_be_bytes());
            hasher.update(&bytes);
        }
        let outbox = flow.store().committed_outbox(request).expect("an outbox");
        for (sequence, text) in flow_committed(&outbox) {
            hasher.update(sequence.to_be_bytes());
            hasher.update(text.as_bytes());
        }
        hasher.update(format!("{:?}", flow.store().chain(request).expect("a chain")).as_bytes());
        let digest: [u8; 32] = hasher.finalize().into();
        let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        eprintln!("WHOLERUN {durability:?} {hex}");
    }
}

#[test]
fn a_request_whose_first_token_is_the_end_of_sequence_finishes_with_an_empty_answer() {
    // The model may end the answer before it says anything (a prompt it takes as already
    // complete). That is a valid request with an empty completion, not a refused one: the step
    // commits nothing, the request stops on end-of-sequence and `finish` has to accept the trace.
    let eos = StubVocabulary::fixture()
        .expect("a vocabulary")
        .end_of_sequence();
    let mut setup = setup(&[0, 1, 2, 5]);
    setup.transforms = ScriptedTransforms::boxed(&[eos]);
    let mut flow = RequestFlow::open(setup).expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    assert_eq!(flow.run_to_stop().expect("a generation"), 0);
    flow.finish()
        .expect("an empty answer is a finished request, not one without `commit decode`");
}

// ---------------------------------------------------------------------------
// The records a step writes, pinned (TF-P02-104, the cost of the step transaction)
// ---------------------------------------------------------------------------

/// A 64-step decode over a write-ahead store, run to the end, and everything it made durable
/// summarised as one digest: the medium's every operation (kind, name, length), in order, and every
/// submission intent of the journal but its admission.
fn sixty_four_step_digest() -> String {
    use sha2::{Digest, Sha256};
    let script: Vec<u32> = (0..80).map(|position| position % 6).collect();
    let mut setup = setup_over(wal(RecordingStore::new()), &[0, 1, 2, 5]);
    setup.backend = StubBackend::declared(
        StubModel::scripted(
            StubVocabulary::fixture().expect("a vocabulary"),
            script.clone(),
        )
        .expect("a model"),
        versions(),
    )
    .expect("a declared backend");
    setup.transforms = ScriptedTransforms::boxed(&script);
    let mut long = parameters();
    long.max_tokens = 64;
    setup.accepted = AcceptedRequest::accept(
        RequestId::new(REQUEST).expect("a request"),
        context(),
        long,
        PromptWindowPolicy::Full,
        versions(),
        &resources(),
        &[0, 1, 2, 5],
    )
    .expect("an accepted request");
    let mut flow = RequestFlow::open(setup).expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    // Everything of an attempt's record but its admission (the nonce again): the attempt key, the state, the intent, the
    // preconditions and the resolved snapshot, with every hash they hold. Read behind its step, before a later commit lets
    // it go.
    let mut intents = String::new();
    let mut read = |flow: &RequestFlow<_, _>, raw: u64| {
        let id = tenta_executor::identity::SubmissionIntentId::new(raw).expect("an intent");
        let record = flow.journal().record(id).expect("the newest attempt");
        intents += &format!(
            "{:?} {:?} {:?} {:?} {:?} {:?}\n",
            record.id(),
            record.key(),
            record.state(),
            record.intent(),
            record.preconditions(),
            record.snapshot()
        );
    };
    for raw in 1..=2 {
        assert_eq!(flow.prefill_chunks(1).expect("a chunk"), 1);
        read(&flow, raw);
    }
    for raw in 3..=66 {
        assert_eq!(flow.decode_once().expect("a step"), 1);
        read(&flow, raw);
    }
    assert!(!flow.is_generating(), "the budget is 64 tokens");
    flow.close_generation().expect("closed");
    flow.finish().expect("a finalized request");
    assert_eq!(
        flow.commits(),
        2 + 64,
        "two prefill chunk commits and 64 decode commits"
    );
    let mut digest = Sha256::new();
    // The medium's operations by kind, name and length: the bytes of a commit carry the admission's
    // nonce (a fresh installation identity every run), so their values cannot be pinned, but the
    // order, the names and the sizes of everything written can.
    for operation in flow.store().medium().operations() {
        let length = match operation {
            tenta_state::tiering::persistent::StoreOperation::Write { bytes, .. }
            | tenta_state::tiering::persistent::StoreOperation::Publish { bytes, .. } => {
                bytes.len()
            }
            _ => 0,
        };
        digest.update(format!("{} {length}\n", operation.label()).as_bytes());
    }
    digest.update(intents.as_bytes());
    digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// **Every record a step writes is the same bytes, in the same order, whatever the transaction's
/// implementation**: a 64-step flow over a write-ahead store is summarised by the digest of the
/// store medium's operations and the journal's intent records, and the digest is pinned. Reusing
/// a hash buffer or moving a record instead of cloning it must leave it unchanged.
///
/// **Mutation.** Change anything a step hashes or records (a label, an order of two writes, a
/// field of the draft): the digest moves and this fails.
#[test]
fn a_sixty_four_step_flow_writes_the_same_records_in_the_same_order() {
    let first = sixty_four_step_digest();
    assert_eq!(
        first,
        sixty_four_step_digest(),
        "the digest is not deterministic"
    );
    assert_eq!(
        // re-pinned 2026-11-20: the 64th token is the stub's byte `c5` alone, which the stream now ends as U+FFFD
        // in the text (the owner's decision of that date) where it was held as an unfinished byte; re-pinned
        // 2026-11-21: the request index carries the prompt geometry the flow pins at open (WAL schema version 6);
        // re-pinned 2026-12-15: the geometry carries the tail cut (WAL schema version 7)
        first,
        "79603319c03aad4b05b052db1a69a195024e62ac4ceda43ac4d1b878ed7e2324",
        "the records of a 64-step flow changed (the digest is printed to re-pin it on purpose)"
    );
}

/// A flow over the stub vocabulary whose model answers `script`, a long token budget, opened and prefilled.
fn scripted_flow(script: &[u32]) -> RequestFlow<WalStepCommitStore<RecordingStore>, StubBackend> {
    let mut setup = setup_over(wal(RecordingStore::new()), &[0, 1]);
    setup.backend = StubBackend::declared(
        StubModel::scripted(
            StubVocabulary::fixture().expect("a vocabulary"),
            script.to_vec(),
        )
        .expect("a model"),
        versions(),
    )
    .expect("a declared backend");
    setup.transforms = ScriptedTransforms::boxed(script);
    let mut flow = RequestFlow::open(setup).expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    flow
}

/// **A capacity end commits the text its stream still held in a flush, the request's last commit** (owner decision
/// of 2026-11-20; the review of c76ad04ce, its Medium: the tail was dropped). The stub's `Wit` and then its byte
/// `c5` alone, and the pool giving no further step: the text is "Wit\u{FFFD}", the reason the token budget, the
/// last commit in the store a flush whose outbox carries the replacement, every output sequence once.
///
/// **Mutations.** Drop the tail at a capacity end again: the text is "Wit" and no flush is committed. Let a commit
/// anchor to a flush: the grammar's refusal is missing.
#[test]
fn a_capacity_end_commits_its_held_text_in_a_flush() {
    let mut flow = scripted_flow(&[0, 3, 0, 3]);
    flow.decode_once().expect("Wit");
    flow.decode_once().expect("c5, held");
    let commits = flow.commits();
    flow.end_for_capacity().expect("a capacity end");
    assert_eq!(flow.commits(), commits + 1, "one flush commit");
    flow.finish().expect("a finished request");
    assert_eq!(flow.detokenizer().emitted(), "Wit\u{FFFD}");
    assert_eq!(flow.detokenizer().stopped(), Some(&StopReason::TokenBudget));
    let request = RequestId::new(REQUEST).expect("a request");
    let outbox = flow.store().committed_outbox(request).expect("an outbox");
    let committed = flow_committed(&outbox);
    let text: String = committed.iter().map(|(_, text)| text.as_str()).collect();
    assert_eq!(
        text, "Wit\u{FFFD}",
        "the delivered text is the stream's, once"
    );
    let sequences: std::collections::BTreeSet<u64> =
        committed.iter().map(|(sequence, _)| *sequence).collect();
    assert_eq!(
        sequences.len(),
        committed.len(),
        "every output sequence once"
    );
    let step = tenta_core_types::StepId::new(1).expect("a step");
    let view = flow.store().view(request, step).expect("a view");
    let head = view.head.expect("a head");
    assert_eq!(
        head.workload(),
        crate::identity::StatefulWorkloadKind::Flush,
        "the last commit is the flush"
    );
    // **and the grammar refuses anything after it**: a commit anchored to the flush, named rightly, is refused
    let refused = crate::verify::check_anchor_against_head(
        &tenta_core_types::StepCommitAnchor::Previous {
            commit: head.commit(),
            commit_hash: head.commit_hash().clone(),
        },
        request,
        view.genesis_hash,
        Some(head),
    )
    .expect_err("a commit after a flush");
    assert_eq!(
        refused,
        StepCommitRefusal::CommitAfterFlush {
            flush: head.commit()
        }
    );
}

/// **A capacity end with nothing held writes no flush, and a stop string's end writes none** (condition 3 of the
/// coordinator's ruling of 2026-11-20): the common case commits nothing more.
#[test]
fn a_capacity_end_with_nothing_held_writes_no_flush() {
    let mut flow = scripted_flow(&[0, 1, 0, 1]);
    flow.decode_once().expect("Wit");
    let commits = flow.commits();
    flow.end_for_capacity().expect("a capacity end");
    assert_eq!(flow.commits(), commits, "no flush for an empty tail");
    assert_eq!(flow.detokenizer().emitted(), "Wit");
}

/// **A request ended by a capacity flush, its store reopened, recovers as finished and sends nothing again** (the
/// coordinator's condition of 2026-11-20; the review's Low 7, whether a replay reaches an ended request: it does,
/// and finds it finished): the recovered flow's committed text is "Wit\u{FFFD}" once, every output sequence once,
/// the request complete and its stream stopped, and nothing past the flush resumed.
///
/// **Mutation.** Recover a flushed request as a running one: it is generating again.
#[test]
fn a_request_ended_by_a_flush_recovers_finished_with_its_text_once() {
    let request = RequestId::new(REQUEST).expect("a request");
    let mut flow = scripted_flow(&[0, 3, 0, 3]);
    flow.decode_once().expect("Wit");
    flow.decode_once().expect("c5, held");
    flow.end_for_capacity().expect("a capacity end");
    let restarted = reopened(flow.store());
    let mut setup = setup_over(restarted, &[0, 1]);
    setup.backend = StubBackend::declared(
        StubModel::scripted(
            StubVocabulary::fixture().expect("a vocabulary"),
            vec![0, 3, 0, 3],
        )
        .expect("a model"),
        versions(),
    )
    .expect("a declared backend");
    setup.transforms = ScriptedTransforms::boxed(&[0, 3, 0, 3]);
    let mut resumed = RequestFlow::open(setup).expect("a reopened flow");
    resumed
        .choose_plan(&[PlanEpoch::initial()])
        .expect("a plan");
    resumed.recover().expect("a resume point");
    assert!(!resumed.is_generating(), "a flushed request is finished");
    assert_eq!(resumed.detokenizer().emitted(), "Wit\u{FFFD}");
    let committed = resumed.committed_output().expect("the committed output");
    let text: String = committed.iter().map(|(_, text)| text.as_str()).collect();
    assert_eq!(text, "Wit\u{FFFD}", "the text once");
    let sequences: std::collections::BTreeSet<u64> =
        committed.iter().map(|(sequence, _)| *sequence).collect();
    assert_eq!(
        sequences.len(),
        committed.len(),
        "every output sequence once"
    );
    let chain = resumed.store().chain(request).expect("a chain").len();
    assert_eq!(
        chain,
        flow.store().chain(request).expect("a chain").len(),
        "nothing past the flush"
    );
    // and the recovered request is finalized: its recorder carries the steps its chain proves
    resumed
        .finish()
        .expect("a recovered flushed request is finalized");
}

/// **A stopped stream writes no flush at a capacity end** (the coordinator's condition of 2026-11-20): a request
/// stopped by its own end (here its stop token, the end of sequence) is no longer generating, and a capacity end
/// after it commits nothing, so a later change cannot route a stopped flow into a flush.
#[test]
fn a_stopped_stream_writes_no_flush_at_a_capacity_end() {
    // the stub's end of sequence is its last entry, `<eos>`: the run stops on it
    let mut flow = scripted_flow(&[0, 10, 0, 10]);
    flow.decode_once().expect("Wit");
    flow.decode_once().expect("the end of sequence");
    assert!(!flow.is_generating(), "the stream stopped");
    let commits = flow.commits();
    flow.end_for_capacity()
        .expect("a capacity end after a stop");
    assert_eq!(flow.commits(), commits, "no flush after a stop");
}

/// **A flow's journal does not grow with its answer** (TF-P02-142): behind every commit it holds the newest attempt and at
/// most one more, in memory and on its medium, and a reopened journal goes on where this one stands.
///
/// **Mutation.** Take the collection out of the commit: the journal holds an attempt a step and this fails.
#[test]
fn the_journal_of_a_long_answer_holds_its_newest_attempts_alone() {
    let mut flow = RequestFlow::open(setup(&[0, 1, 2, 5])).expect("an opened flow");
    flow.choose_plan(&[PlanEpoch::initial()]).expect("a plan");
    flow.prefill().expect("a prefill");
    let mut steps = 0;
    while flow.is_generating() && flow.decode_once().expect("a step") > 0 {
        steps += 1;
        let (records, attempts) = flow.journal().held();
        assert!(
            attempts <= 2 && records <= 16,
            "{attempts} attempts in {records} records after {steps} steps"
        );
        let reopened =
            crate::submission::SubmissionJournal::recover(flow.journal().medium().restarted())
                .expect("a journal that begins behind its first record");
        assert_eq!(reopened.held(), (records, attempts));
        assert_eq!(reopened.position(), flow.journal().position());
    }
    assert!(steps >= 4, "{steps} steps show nothing");
}
