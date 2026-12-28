// =============================================================================
// File: flow.rs
// Description: Chapter 38.1, composed: one road from acceptance to finalization, over the three
//              contracts TF-P02-016, TF-P02-017 and TF-P02-018 left.
// Example: let mut flow = RequestFlow::open(setup)?; flow.prefill(4)?; flow.run_to_stop()?;
// =============================================================================

//! Three cards built three sets of contracts and nothing joined them: the commit did not know who
//! called it, the binding did not know where its expected publication contract came from, and the
//! admission token had no flow that consumed it. This is that flow.
//!
//! It is written entirely against those cards' public API. Where a rule needed enforcing that none
//! of them enforced, the rule is here — but nothing here reaches around them, because the moment
//! this file needs a door the contract does not have, the contract is what is wrong.
//!
//! ## What the flow adds that the three contracts do not have
//!
//! **The order.** [`crate::step::FlowStep::SEQUENCE`] is chapter 38.1's list and
//! [`crate::step::FlowRecorder`] refuses a step taken out of it. A flow whose steps happen to be
//! called in the right order is a flow that will one day not be.
//!
//! **The one commit per stateful step.** Every path that changes the request's logical state goes
//! through [`RequestFlow::commit_step`], and it is the only place a draft is built. There is no
//! branch that publishes a state version without one, because there is no second place a
//! publication can come from.
//!
//! **Emission behind the commit.** [`RequestFlow::decode_step`] produces text and returns none of
//! it. Text reaches a caller through [`RequestFlow::dispatch_outbox`], which reads the committed
//! outbox out of the store. A step interrupted before its commit leaves the store with no record,
//! so there is nothing for the dispatcher to find — the ordering is structural rather than a matter
//! of which line comes first.
//!
//! **The live re-check.** Policy, expiry and revocation are checked before every commit, before
//! every dispatch attempt and before recovery. A token issued earlier is not enough, and
//! `revocation_mid_flight_stops_commit_and_outbox` in `tenta-security` is the same rule seen from
//! the other side.
//!
//! **One authorization machine per `SecurityContextId`, not per flow.** [`FlowSetup::authority`] is
//! an [`Arc`] and every concurrent flow of one context is handed the same handle. Chapter 33 and
//! `CLAUDE.md` require admission and revocation for one context to linearise in **one** state
//! machine; a flow holding its own would give two concurrent requests two orders, and a revocation
//! taken in one would not linearise against an admission taken in the other. The machine's methods
//! all take `&self` over one mutex, so sharing costs nothing and is the only correct shape.
//!
//! **The authorization expiry is a value with consequences.** Every token the flow mints expires
//! at the admission grant's horizon or at the credential's own expiry, whichever comes first — see
//! [`FlowSetup::authorization_horizon_seconds`] — and the authority refuses to let a token past it
//! be spent. There is no value here that means "never": a credential with a finite expiry has to
//! reach a commit, the commit's canonical encoding records the expiry it was made under, and an
//! expiry that could not be expressed would be the policy grandfathering chapter 33 forbids,
//! written into the type.

use crate::address::address_of;
use crate::canonical::{CanonicalWriter, schema};
use crate::commit::{CommittedSafePoint, StepCommitDraft};
use crate::consumption::{AdmissionConsumption, ConsumedAdmission};
use crate::coordinator::StepCommitCoordinator;
use crate::detokenize::{StopReason, StreamingDetokenizer};
use crate::dispatch::{Delivery, OutboxDispatcher, OutputTransport};
use crate::error::{StepCommitRefusal, StepCommitResult};
use crate::identity::{OutputSequence, StatefulWorkloadKind, StepCommitAnchor, StepCommitId};
use crate::intake::{AcceptedRequest, CacheOutcome, PrefixCache};
use crate::outbox::{OutputAckCursor, OutputFragment, StepOutboxRecord, StepOutputFragment};
use crate::payload::{
    DecodeStepPayload, PrefillChunkPayload, StepCommitPayload, StepPositionAdvance,
};
use crate::publication::{
    CommittedStatePublication, StatePublicationContract, StateRecoveryRecord,
};
use crate::reservation::{Reservation, ReservationSet};
use crate::resume::{
    CanonicalResumeDescriptor, Checkpoint, CheckpointKind, ResumeCheckpointPayload,
};
use crate::safe_point::HeadSafePoint;
use crate::sample::{OutputTransformStep, SamplingRecord, SelectionInput};
use crate::step::{FlowRecorder, FlowStep};
use crate::store::{PromptGeometry, StepCommitStore};
use crate::stub::{FlowBackend, PendingDecode};
use crate::submission::{
    AllocationKey, AttemptKey, IntentState, LeaseReleaseEvidence, PreparedStepContext,
    ResolvedStateSnapshot, StatePrecondition, SubmissionJournal,
};
use crate::verify::{SubmissionIntent, expected_fingerprint};
use std::sync::Arc;
use tenta_core_types::{
    BindingGeneration, ContentHash, PlanEpoch, RequestId, StateVersion, StepDurabilityClass,
    StepId, WriterEpoch,
};
use tenta_device::concurrency::BatchMutationSafePoint;
use tenta_executor::identity::{OperationAttemptId, StateReadLeaseId};
use tenta_executor::mutation::{BatchMutationKind, BatchMutationProtocol, CommittedSafePointRef};
use tenta_executor::recovery::{BackendOperationKind, OperationIdempotencyKey, RecoveryDecision};
use tenta_executor::slot::{RequestSlotId, RequestSlotLease, SlotRegistry};
use tenta_memory::RepresentationGeneration;
use tenta_security::{
    AdmissionBinding, AdmissionRequest, AdmissionSubject, AuthorizationStateMachine,
    AuthorizedOperationKind, ProvisionedClock, SecureClock, SecureTimestamp,
};
use tenta_state::encoding::{NumericalLineage, NumericalLineageRoot, StateErrorContractId};
use tenta_state::identity::{StateId, StateRange};
use tenta_state::tiering::persistent::RecordingStore;

/// How a request ended.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FlowOutcome {
    /// Generation reached a stop condition and everything was released.
    Completed,
    /// The caller cancelled. In-flight work drained and its unpublished result was dropped.
    Cancelled,
    /// The request ended with an authorization error and emitted nothing further.
    AuthorizationTerminated,
    /// The client reported a cursor the outbox cannot account for, so the request ended.
    ///
    /// Chapter 21.2 forbids guessing where to resume from an ambiguous cursor. Ending is the whole
    /// of the answer: nothing further is generated and nothing further is dispatched.
    AmbiguousOutput,
}

impl FlowOutcome {
    /// Whether the request has stopped for good.
    #[must_use]
    pub const fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::Completed
                | Self::Cancelled
                | Self::AuthorizationTerminated
                | Self::AmbiguousOutput
        )
    }

    /// Whether the request ended without leaving anything undecided.
    ///
    /// Chapter 21.2 allows collecting the outbox after an **unambiguous** end as well as after a
    /// durable acknowledgement. An ambiguous cursor is the one ending that is not unambiguous.
    #[must_use]
    pub const fn is_unambiguous(&self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Cancelled | Self::AuthorizationTerminated
        )
    }
}

/// What the request cost and produced. Step 26.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AccountingRecord {
    request: RequestId,
    prompt_tokens: usize,
    generated_tokens: usize,
    commits: usize,
    outcome: FlowOutcome,
    reservations_released: usize,
    pins_released: usize,
}

impl AccountingRecord {
    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn prompt_tokens(&self) -> usize {
        self.prompt_tokens
    }

    #[must_use]
    pub const fn generated_tokens(&self) -> usize {
        self.generated_tokens
    }

    #[must_use]
    pub const fn commits(&self) -> usize {
        self.commits
    }

    #[must_use]
    pub const fn outcome(&self) -> &FlowOutcome {
        &self.outcome
    }

    #[must_use]
    pub const fn reservations_released(&self) -> usize {
        self.reservations_released
    }

    #[must_use]
    pub const fn pins_released(&self) -> usize {
        self.pins_released
    }
}

/// Everything a flow needs before step 1.
#[derive(Debug)]
pub struct FlowSetup<S: StepCommitStore, B: FlowBackend> {
    pub store: S,
    pub backend: B,
    /// Step 19: the ordered output transforms of chapter 21, and the selection that ends them.
    ///
    /// Required, and there is no implementation of the trait in this crate. A request whose
    /// transform configuration could not be built therefore has no flow to run rather than a flow
    /// that quietly selects the largest logit — which is the "unknown configuration silently
    /// becomes greedy" this contract forbids.
    pub transforms: Box<dyn OutputTransformStep>,
    /// The one authorization state machine of this request's `SecurityContextId`.
    ///
    /// Shared, and shared deliberately. Chapter 33 and `CLAUDE.md` both say admission and
    /// revocation for one `SecurityContextId` linearise in **one** state machine; a flow that
    /// owned its own would give two concurrent requests of one context two orders, and a
    /// revocation taken in one of them would not linearise against an admission taken in the
    /// other. Every method of the machine takes `&self` and its interior is one mutex, so one
    /// handle serves every flow of the context at once —
    /// `one_authorization_machine_serves_one_security_context_across_concurrent_flows` is that
    /// property run in two threads.
    pub authority: Arc<AuthorizationStateMachine>,
    pub clock: ProvisionedClock,
    /// How long, in seconds from admission, the admission control's grant authorises this
    /// request's operations for. Step 8 decides it, exactly as it decides the durability class.
    ///
    /// Every token the flow mints expires at admission plus this, or when the credential behind
    /// the `SecurityContext` expires, whichever comes first. Zero is refused: a request whose
    /// authorisation is good for no time has no operation it could perform.
    ///
    /// It is a required field and there is no value that means "never". Chapter 33 and `CLAUDE.md`
    /// require live authorization with no policy grandfathering, and an expiry that could not be
    /// expressed would be grandfathering written into the type.
    pub authorization_horizon_seconds: u64,
    /// The class the admission control pinned. Step 8, and the only place it is decided.
    pub durability: StepDurabilityClass,
    /// The grants the scheduler made. All five, or the request does not start.
    pub reservations: Vec<Reservation>,
    /// The prefix and state cache step 7 looks in. A warm one is a resumed or repeated request.
    pub cache: PrefixCache,
    /// How many prompt tokens one prefill chunk covers.
    ///
    /// Pinned here rather than passed to [`RequestFlow::prefill`], because how many chunks a
    /// request has is what recovery counts commits against — and a chunk size a later call could
    /// change would make that count a guess.
    pub prefill_chunk_tokens: usize,
    /// **One more cut of the prompt, at this absolute position**, or `None` (every request until a backend states a
    /// snapshot grid finer than the chunk): the chunk that would run across it ends there, and the next one starts
    /// there and runs to the pinned grid's next point or the prompt's end. Pinned at open, like the chunk size, so
    /// the cuts of a prompt stay what recovery counts. A position on the pinned grid, at or before where a chunk
    /// starts, or at or past the prompt's end cuts nothing.
    pub prefill_end_cut: Option<usize>,
    /// **The prompt's tail cut, at this absolute position**, or `None` (every request on an engine that states no tail
    /// balance, `tenta_schedule::planner::TailBalance`): a prompt whose last chunk is short runs its last two chunks
    /// cut once, here, instead of at the pinned grid point between them. The chunk that would run across it ends there,
    /// and the next one runs from it across the grid point it replaces to the prompt's end. Pinned at open beside
    /// [`Self::prefill_end_cut`], never set with it.
    pub prefill_tail_cut: Option<usize>,
    /// The slot registry the request takes its `RequestSlotLease` from at step 9.
    ///
    /// `TF-P02-017` built it; this is where it is used. Step 9 reserves "memory, state, the slot
    /// lease and the budgets", and a slot lease is a lease with the ABA and zeroization lifecycle,
    /// not a number in a reservation.
    pub slots: SlotRegistry,
    /// Which slot of that registry the scheduler gave this request.
    pub slot: RequestSlotId,
    pub accepted: AcceptedRequest,
}

/// One request's road through chapter 38.1.
#[derive(Debug)]
pub struct RequestFlow<S: StepCommitStore, B: FlowBackend> {
    store: S,
    backend: B,
    transforms: Box<dyn OutputTransformStep>,
    /// One machine per `SecurityContextId`, held by every flow of that context. See
    /// [`FlowSetup::authority`].
    authority: Arc<AuthorizationStateMachine>,
    clock: ProvisionedClock,
    /// The secure time the request was admitted at. The wall-clock budget is measured from it.
    admitted_at: Option<SecureTimestamp>,
    /// When every token this flow mints stops being good.
    ///
    /// The admission grant's horizon and the credential's own expiry, whichever comes first. It
    /// is a value with consequences: [`RequestFlow::issue`] puts it on every `AdmissionRequest`,
    /// and the authority refuses to let a token past it be spent.
    authorization_expiry: SecureTimestamp,
    coordinator: StepCommitCoordinator,
    /// The authoritative operation stores this request's tokens are spent in.
    ///
    /// One per flow, built at [`RequestFlow::open`] over the journal the step commit store offered.
    /// It is the only thing in this crate that takes an `AdmissionBinding` by value, so there is
    /// exactly one place a permission of this request can be spent and exactly one ledger that
    /// records it.
    consumption: AdmissionConsumption,
    journal: SubmissionJournal,
    recorder: FlowRecorder,
    accepted: AcceptedRequest,
    reservations: ReservationSet,
    detokenizer: StreamingDetokenizer,
    dispatcher: OutboxDispatcher,
    cache: PrefixCache,
    durability: StepDurabilityClass,
    slots: SlotRegistry,
    slot: RequestSlotId,
    /// The lease step 9 acquired, until step 25 releases it.
    slot_lease: Option<RequestSlotLease>,
    /// How many pieces of this request's work the device has been given and has not reported back.
    ///
    /// The flow's own book of what it opened. The registry keeps the authoritative count — it is
    /// the one that refuses a fence — and this one exists so that a completion reported for
    /// nothing is refused instead of driving the registry's count below the truth. Both move in
    /// [`RequestFlow::open_device_work`] and [`RequestFlow::close_device_work`] and nowhere else,
    /// so there is one place where they can disagree and it is three lines long.
    in_flight: usize,

    state: StateId,
    /// What every step's precondition and publication carry that no step changes, taken once.
    invariant: FlowInvariants,
    state_version: StateVersion,
    writer_epoch: WriterEpoch,
    prefill_chunk_tokens: usize,
    /// [`FlowSetup::prefill_end_cut`].
    prefill_end_cut: Option<usize>,
    /// [`FlowSetup::prefill_tail_cut`].
    prefill_tail_cut: Option<usize>,
    plan_epoch: PlanEpoch,
    binding_generation: BindingGeneration,
    anchor: StepCommitAnchor,
    next_step: u64,
    next_commit: u64,
    next_attempt: u64,
    next_sequence: u64,

    prefilled_through: usize,
    /// **The next chunk's rows where the driver runs it in pieces** ([`Self::cut_next_chunk`]); taken by the chunk that
    /// runs next.
    next_piece: Option<usize>,
    reusable_prefix: usize,
    generated: Vec<u32>,
    /// What step 19 did in the step that ran last, one entry per position it decided.
    sampling: Vec<SamplingRecord>,
    commits: usize,
    /// How many tokens each decode commit accepted, in commit order.
    ///
    /// One entry per committed decode step and none for a prefill chunk, so the length is the
    /// number of decode commits and the sum is the length of [`Self::generated`]. Speculation makes
    /// an entry larger than one, and `ADR-0005` point 2 requires that distribution beside any
    /// percentile of inter-token latency: one commit that releases four fragments contributes four
    /// intervals, and percentiles that mix the two shapes describe neither.
    ///
    /// It is recorded here rather than counted by a caller because a caller counting return values
    /// would miscount the one step that commits a token it does not add to the generation — the
    /// step whose only content is the suffix the detokenizer was holding back.
    accepted_per_commit: Vec<usize>,
    released_pins: Vec<StateReadLeaseId>,
    cancelled: bool,
    /// A ceiling below the request's own `max_tokens`, set when the key and value pool cannot
    /// cover the room the request would need ([`Self::cap_budget`]). `None` is the request's own.
    budget_cap: Option<usize>,
    /// The text the detokenizer was holding back when the request was cancelled.
    ///
    /// Kept rather than dropped into a `let _`. It is the unpublished result the contract says a
    /// cancellation discards, and a test that wants to prove it was discarded needs the bytes
    /// rather than the absence of them: the assertion is that these bytes exist here, are not
    /// empty, and are in no outbox record and at no transport.
    withheld_on_cancel: Option<String>,
    outcome: Option<FlowOutcome>,
    accounting: Option<AccountingRecord>,
}

#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RecoveryApplicationState {
    pub(crate) prefilled_through: usize,
    pub(crate) next_step: u64,
    pub(crate) next_commit: u64,
    pub(crate) next_sequence: u64,
    pub(crate) generated: Vec<u32>,
    pub(crate) detokenizer_emitted: String,
    pub(crate) detokenizer_held: String,
    pub(crate) detokenizer_unfinished: Vec<u8>,
}

impl<S: StepCommitStore, B: FlowBackend> RequestFlow<S, B> {
    /// Steps 1 to 9, in the chapter's order.
    ///
    /// The request has already been accepted, validated and pinned — [`AcceptedRequest::accept`] is
    /// steps 1 to 6 — so what happens here is the cache lookup, the admission with the class pinned
    /// in the store, and the reservation of all five resources.
    pub fn open(setup: FlowSetup<S, B>) -> StepCommitResult<Self> {
        let FlowSetup {
            mut store,
            backend,
            transforms,
            authority,
            clock,
            authorization_horizon_seconds,
            durability,
            reservations,
            cache,
            prefill_chunk_tokens,
            prefill_end_cut,
            prefill_tail_cut,
            mut slots,
            slot,
            accepted,
        } = setup;
        if prefill_chunk_tokens == 0 {
            return Err(StepCommitRefusal::GenerationParameterRefused {
                parameter: "prefill_chunk_tokens",
                reason: "is zero, so the prefill would never advance",
            });
        }
        if authorization_horizon_seconds == 0 {
            return Err(StepCommitRefusal::GenerationParameterRefused {
                parameter: "authorization_horizon_seconds",
                reason: "is zero, so no operation of this request could be authorised",
            });
        }
        // The grant, clamped by the credential. `tenta-security` refuses a token that would
        // outlive the credential it was issued under, so the earlier of the two is the only expiry
        // a token of this request can carry — and the clamp is written here, once, rather than
        // being rediscovered at every mint.
        let admitted_at = clock.now();
        let credential_expiry = accepted.context().credential_expiry();
        let authorization_expiry = match admitted_at {
            Some(now) => SecureTimestamp::from_seconds(
                now.seconds().saturating_add(authorization_horizon_seconds),
            )
            .min(credential_expiry),
            // `ProvisionedClock` always answers, so this arm is unreachable for the only clock the
            // flow takes. It is written as the credential's own expiry — the narrowest value that
            // is never wider than a grant — because a machine with no secure time is refused by
            // the authority's own `NoSecureTime` at the first `admit`, before this value is read,
            // and inventing a second `NoSecureTime` beside `tenta-security`'s would be two names
            // for one refusal.
            None => credential_expiry,
        };

        let mut recorder = FlowRecorder::new();
        let request = accepted.request();
        // Steps 4 and 5 are the caller's — `AcceptedRequest::accept` takes token identifiers, and
        // nothing in this crate renders a chat template or runs a tokenizer. They are not entered,
        // because entering them would record work this flow did not do.
        for step in [
            FlowStep::Accept,
            FlowStep::Validate,
            FlowStep::PinVersions,
            FlowStep::Fingerprint,
        ] {
            recorder.enter(step)?;
        }

        // Step 7.
        recorder.enter(FlowStep::CacheLookup)?;
        let reusable_prefix = cache.lookup(accepted.fingerprint()).reusable_tokens();

        // Step 8: the class is pinned here, in the request record, at the moment of admission. A
        // resume finds it already pinned and reads it rather than choosing again — which is the
        // same rule seen from the other side.
        //
        // Reading the pinned value is only half of the contract, and the half that faces the store.
        // The half that faces the caller is that a resume asking for a *different* class is a
        // **refusal**: a caller that opened this request over an `Ephemeral` record while asking
        // for `DurableReplicated` would otherwise be handed the pinned class in silence and would
        // go on believing its steps are replicated. `CLAUDE.md` moves the class only through a
        // `DurabilityTransitionCommit` — with a full checkpoint upwards, and with the request
        // owner's consent, an SLA and a complete acknowledgement downwards — and none of that is
        // reachable through `open`. So the disagreement is refused here, and the agreement passes
        // through unchanged.
        recorder.enter(FlowStep::Admit)?;
        let genesis = Self::hash("request-flow-genesis", &[request.get()])?;
        let resuming = store.request_record(request).is_ok();
        if !resuming {
            store.open_request(request, durability, genesis.clone())?;
        }
        // **The prompt geometry is pinned in the record** (the open item of recovery: the run's figures were held in
        // memory alone, so a reopen cut the prompt by today's cache and settings and a chain they no longer fitted was
        // refused, or resumed under the wrong positions where the count still agreed): a request whose chain holds a
        // commit is cut as it was then; one with no commit yet is cut by today's figures and pins them, since nothing
        // committed depends on the figures it had
        let today = PromptGeometry {
            reusable_prefix,
            chunk_tokens: prefill_chunk_tokens,
            end_cut: prefill_end_cut,
            tail_cut: prefill_tail_cut,
        };
        let geometry = {
            let record = store.request_record(request)?;
            match record.prompt_geometry() {
                Some(pinned) if record.head().is_some() => pinned,
                _ => today,
            }
        };
        if store.request_record(request)?.head().is_none() {
            store.pin_prompt_geometry(request, today)?;
        }
        let PromptGeometry {
            reusable_prefix,
            chunk_tokens: prefill_chunk_tokens,
            end_cut: prefill_end_cut,
            tail_cut: prefill_tail_cut,
        } = geometry;
        if prefill_chunk_tokens == 0 {
            return Err(StepCommitRefusal::GenerationParameterRefused {
                parameter: "prefill_chunk_tokens",
                reason: "is zero in the pinned prompt geometry, so the prefill would never advance",
            });
        }
        let record = store.request_record(request)?;
        if record.durability() != durability {
            return Err(StepCommitRefusal::ResumeDurabilityClassMismatch {
                pinned: record.durability(),
                requested: durability,
            });
        }
        let durability = record.durability();
        let head = record.head().map(|head| {
            (
                head.commit(),
                head.commit_hash().clone(),
                head.step(),
                head.state_versions().to_vec(),
            )
        });
        let committed_through = record.committed_through();

        // Step 9: all five, or none — and the slot one is a real `RequestSlotLease` taken from
        // `TF-P02-017`'s registry, with the ABA and zeroization lifecycle behind it, rather than a
        // number. `is_released` on a counter proves nothing about a slot.
        recorder.enter(FlowStep::Reserve)?;
        let reservations = ReservationSet::complete(reservations)?;
        let slot_lease = slots
            .acquire(
                slot,
                PlanEpoch::initial(),
                request,
                accepted.context().tenant(),
                accepted.context().id(),
            )
            .map_err(executor_refusal)?;

        // Where this request's tokens will be spent, taken from the store that owns the
        // operations they authorise. A store that offers nothing refuses **here**, before a token
        // has been minted: `OperationStore::consume` would refuse a durable-kind store with no
        // journal anyway, and a flow that discovered that at its first commit would have already
        // reserved five resources and taken a slot lease for a request it could never run.
        let consumption = match store.consumption_journal() {
            Some(journal) => AdmissionConsumption::over(Arc::clone(&authority), journal)?,
            None => {
                return Err(StepCommitRefusal::ConsumptionHasNowhereToGo {
                    store: store.description(),
                });
            }
        };

        let detokenizer = StreamingDetokenizer::new(accepted.parameters().stop.clone())?;
        let state = StateId::new(request.get())
            .map_err(|_| StepCommitRefusal::ZeroIdentity { subject: "state" })?;
        let invariant = FlowInvariants::of(state)?;
        Ok(Self {
            store,
            backend,
            transforms,
            authority,
            admitted_at,
            authorization_expiry,
            clock,
            coordinator: StepCommitCoordinator::new(),
            consumption,
            // The journal's medium keeps every record exactly as before, and recovery reads them
            // the same way; only the medium's operation history, which nothing of a flow reads, is
            // not copied (TF-P02-123).
            journal: SubmissionJournal::over(RecordingStore::unrecorded()),
            recorder,
            reservations,
            detokenizer,
            dispatcher: OutboxDispatcher::new(request),
            cache,
            durability,
            slots,
            slot,
            slot_lease: Some(slot_lease),
            in_flight: 0,
            prefill_chunk_tokens,
            prefill_end_cut,
            prefill_tail_cut,
            state,
            invariant,
            state_version: head
                .as_ref()
                .and_then(|(_, _, _, versions)| versions.first().map(|(_, version)| *version))
                .unwrap_or(StateVersion::from_raw(0)),
            writer_epoch: WriterEpoch::initial(),
            plan_epoch: PlanEpoch::initial(),
            binding_generation: BindingGeneration::initial(),
            anchor: match &head {
                None => StepCommitAnchor::Genesis {
                    request,
                    genesis_hash: genesis,
                },
                Some((commit, commit_hash, _, _)) => StepCommitAnchor::Previous {
                    commit: *commit,
                    commit_hash: commit_hash.clone(),
                },
            },
            next_step: head
                .as_ref()
                .map_or(1, |(_, _, step, _)| step.get().saturating_add(1)),
            next_commit: head
                .as_ref()
                .map_or(1, |(commit, _, _, _)| commit.get().saturating_add(1)),
            next_attempt: 1,
            next_sequence: committed_through.map_or(1, |through| through.get().saturating_add(1)),
            prefilled_through: reusable_prefix,
            next_piece: None,
            reusable_prefix,
            generated: Vec::new(),
            sampling: Vec::new(),
            commits: 0,
            accepted_per_commit: Vec::new(),
            released_pins: Vec::new(),
            cancelled: false,
            budget_cap: None,
            withheld_on_cancel: None,
            outcome: None,
            accounting: None,
            accepted,
        })
    }

    /// Step 10. The flow picks among variants that were prepared; it does not invent one.
    pub fn choose_plan(&mut self, variants: &[PlanEpoch]) -> StepCommitResult<PlanEpoch> {
        self.recorder.enter(FlowStep::ChoosePlan)?;
        let chosen = variants
            .first()
            .copied()
            .ok_or(StepCommitRefusal::BackendAnswerRefused {
                reason: "offers no prepared plan variant to choose from",
            })?;
        self.plan_epoch = chosen;
        Ok(chosen)
    }

    /// Steps 11 and 12: chunked prefill, with one commit per stateful chunk.
    ///
    /// The loop is the invariant. A chunk that ran and did not commit, or a commit with no chunk
    /// behind it, cannot happen here because the chunk and the commit are the same iteration.
    pub fn prefill(&mut self) -> StepCommitResult<usize> {
        self.prefill_chunks(usize::MAX)
    }

    /// The flow's pinned cuts beside the grid ([`FlowCuts`]).
    fn cuts(&self) -> FlowCuts {
        FlowCuts {
            end: self.prefill_end_cut,
            tail: self.prefill_tail_cut,
        }
    }

    /// **The next chunk ends after `rows` of its rows**, short of its pinned end (`None`: at it): a mixed round's piece
    /// (`tenta_schedule::planner::MixedRounds::piece`), said by the driver before the piece reaches the device.
    /// [`Self::pending_prefill`] then names the piece and the next chunk [`Self::prefill_chunks`] runs is it; the chunk
    /// after it ends at the pinned end the piece stopped short of, so no other chunk of the prompt moves.
    pub const fn cut_next_chunk(&mut self, rows: Option<usize>) {
        self.next_piece = rows;
    }

    /// Where the chunk from `from` ends: its pinned end ([`chunk_end_cut`]), or `piece` rows on where that is nearer.
    fn next_chunk_end(&self, from: usize, piece: Option<usize>) -> usize {
        let total = self.accepted.tokens().len();
        let to = chunk_end_cut(from, self.prefill_chunk_tokens, total, self.cuts());
        piece.map_or(to, |rows| to.min(from.saturating_add(rows.max(1))))
    }

    /// Steps 11 and 12 for **at most `most` chunks**, resuming where the last call stopped.
    ///
    /// The chunks are the ones [`Self::prefill`] runs, cut at the same pinned boundaries and in the
    /// same order; only where the caller pauses between two of them changes. A serving driver uses
    /// this to give other seats their decode turns between two chunks of a long prompt, so the
    /// prompt's own arithmetic is unchanged and a decode client is not held for a whole prefill.
    /// Answers how many chunks ran; zero once the prompt is written.
    pub fn prefill_chunks(&mut self, most: usize) -> StepCommitResult<usize> {
        let mut piece = self.next_piece.take();
        if self.cancelled {
            return Err(StepCommitRefusal::CancelledFlowPlansNoNewWork);
        }
        self.guard_live()?;
        let total = self.accepted.tokens().len();
        let mut chunks = 0;
        while self.prefilled_through < total && chunks < most {
            self.recorder.enter(FlowStep::ChunkedPrefill)?;
            let from = self.prefilled_through;
            let to = self.next_chunk_end(from, piece.take());
            // The attempt is journalled before the chunk reaches the device. Chapter 22 puts the
            // durable record ahead of the external call, so that an attempt with no record is
            // proof that the device was never asked.
            let prepared = self.prepare_step()?;
            // The chunk goes to the device here, and from here until the commit lands it is work
            // in flight. A chunk that is refused, or a commit that does not write, leaves it in
            // flight — which is the truthful answer: nobody knows whether the device stopped.
            self.journal
                .advance(prepared.intent, IntentState::Dispatched)?;
            self.open_device_work()?;
            // **a chunk the backend refused with no effect** closes as a step that committed nothing: the same chunk
            // may be asked again
            if let Err(refusal) = self.backend.prefill_chunk(
                self.accepted.request(),
                from as u64,
                to as u64,
                &prepared.context,
            ) {
                return match refusal {
                    busy @ StepCommitRefusal::ExecutorBusy { .. } => {
                        self.step_had_no_effect(prepared, busy)
                    }
                    refusal => Err(refusal),
                };
            }
            self.journal
                .advance(prepared.intent, IntentState::Running)?;
            self.recorder.enter(FlowStep::CommitPrefillChunk)?;
            let range = StateRange::of(0, to as u64)?;
            self.commit_step(prepared, StepPayloadPlan::PrefillChunk { range }, None)?;
            self.close_device_work()?;
            self.prefilled_through = to;
            chunks += 1;
        }
        Ok(chunks)
    }

    /// Steps 15 to 21: one token, one commit, and no emission.
    ///
    /// The text this step produced is in the store's outbox and nowhere else. What comes back is
    /// how many tokens were committed, so a caller cannot mistake the return value for something it
    /// may show a client.
    /// **What this flow's next decode step would ask the device for.** See
    /// [`crate::stub::FlowBackend::pending_decode`].
    ///
    /// Asked of the backend rather than worked out here, so the arithmetic that turns a generation
    /// position into a device position lives in exactly one place — the backend that also uses it to
    /// answer the step itself. A second copy here would be a second encoding of the same rule, and
    /// the two disagreeing would show up as a batched dispatch computed for the wrong token.
    ///
    /// `None` while the flow cannot step at all, so a driver never gathers a hint from a request
    /// that is finished, cancelled or still prefilling.
    #[must_use]
    pub fn pending_decode(&self) -> Option<PendingDecode> {
        if self.cancelled
            || self.outcome.is_some()
            || !self.is_generating()
            || self.prefill_remaining() > 0
        {
            return None;
        }
        self.backend
            .pending_decode(self.generated.len() as u64, &self.generated)
    }

    /// **What this flow's next prefill chunk would ask the device for** (TF-P02-100): the prompt's
    /// next pinned chunk — the one [`Self::prefill_chunks`] would run now, cut at the same
    /// boundary — as the backend spells it. `None` once the prompt is written, for a cancelled or
    /// finished flow, and from a backend that has no such notion.
    #[must_use]
    pub fn pending_prefill(&self) -> Option<crate::stub::PendingPrefill> {
        if self.cancelled || self.outcome.is_some() {
            return None;
        }
        let total = self.accepted.tokens().len();
        if self.prefilled_through >= total {
            return None;
        }
        let from = self.prefilled_through;
        let to = self.next_chunk_end(from, self.next_piece);
        self.backend.pending_prefill(from as u64, to as u64)
    }

    /// **What this flow's next `most` prefill chunks would ask the device for** (ABI 72, group 48): the prompt's next
    /// pinned chunks in order, each cut where [`Self::prefill_chunks`] would cut it, as the backend spells them; fewer
    /// where the prompt ends first or the backend cannot name one, empty where [`Self::pending_prefill`] is `None`. The
    /// run ends with the chunk ending where the backend publishes a handle ([`crate::stub::FlowBackend::publishes_at`]):
    /// the seat stands exactly there when that chunk lands. With `past` it goes on behind one: a run that a device has begun
    /// is named as it was, whatever has been asked of the backend since.
    #[must_use]
    pub fn pending_prefill_run(&self, most: usize, past: bool) -> Vec<crate::stub::PendingPrefill> {
        let mut run = Vec::new();
        if self.cancelled || self.outcome.is_some() {
            return run;
        }
        let total = self.accepted.tokens().len();
        let mut from = self.prefilled_through;
        while run.len() < most && from < total {
            let to = chunk_end_cut(from, self.prefill_chunk_tokens, total, self.cuts());
            let Some(chunk) = self.backend.pending_prefill(from as u64, to as u64) else {
                break;
            };
            run.push(chunk);
            from = to;
            if !past && self.backend.publishes_at(to as u64) {
                break;
            }
        }
        run
    }

    /// **Whether another request waits for a handle that ends inside this flow's next `chunks` prefill chunks**, before the last
    /// one's end ([`crate::stub::FlowBackend::awaited_at`]): a run of them would write past it.
    #[must_use]
    pub fn is_awaited_within(&self, chunks: usize) -> bool {
        let run = self.pending_prefill_run(chunks, true);
        run.iter()
            .skip(1)
            .any(|chunk| self.backend.awaited_at(chunk.first_position))
    }

    /// Reads what the request's own text proposes for the next step, where [`Self::pending_draft`] would ask for a draft.
    pub fn note_own_text(&self) {
        if self.is_generating() && self.prefill_remaining() == 0 {
            self.backend
                .note_own_text(self.generated.len() as u64, &self.generated);
        }
    }

    /// The draft the next step would propose, under the same conditions as
    /// [`Self::pending_decode`]; empty when none.
    #[must_use]
    pub fn pending_draft(&self) -> Vec<u32> {
        if self.cancelled
            || self.outcome.is_some()
            || !self.is_generating()
            || self.prefill_remaining() > 0
        {
            return Vec::new();
        }
        self.backend
            .pending_draft(self.generated.len() as u64, &self.generated)
    }

    pub fn decode_step(&mut self) -> StepCommitResult<usize> {
        // The cancellation is checked first: a cancelled request's refusal should name the
        // cancellation, not read like the flow forgot where it was.
        if self.cancelled {
            return Err(StepCommitRefusal::CancelledFlowPlansNoNewWork);
        }
        if self.outcome.is_some() {
            return Err(StepCommitRefusal::FlowAlreadyFinished);
        }
        // **A prompt paused part-way is not a prompt that can be decoded from.** Since prefill can
        // run in bounded slices ([`Self::prefill_chunks`]), a driver that granted a decode turn to a
        // seat still prefilling would step from logits of a half-written prompt. Refused by name.
        if self.prefill_remaining() > 0 {
            return Err(StepCommitRefusal::FlowStepOutOfOrder {
                step: FlowStep::AdmitToDecodeLoop,
                after: self.recorder.entered().last().copied(),
            });
        }
        self.guard_live()?;
        let request = self.accepted.request();
        let position = self.generated.len() as u64;

        let phase = tenta_device::hot_trace::Span::start();
        self.recorder.enter(FlowStep::AdmitToDecodeLoop)?;
        // Step 16 is the extension point: this card provides the place, not the algorithm.
        self.recorder.enter(FlowStep::ChooseSpeculation)?;
        self.recorder.enter(FlowStep::Proposal)?;
        // The attempt is journalled first, and nothing of the step has reached the backend yet.
        // Chapter 22's invariant — a crash in `Prepared` with no durable `Dispatched` proves no
        // authorized call was made — holds only in this order; written after the proposal it would
        // record nothing at all for a step the device had already run.
        let prepared = self.prepare_step()?;
        // Everything from the proposal to the commit is one piece of work on the device. It is
        // opened before the first call that reaches the backend and closed after the commit lands,
        // so a step that stops anywhere in between leaves the device holding work — which is what
        // a cancellation then has to drain rather than assume away.
        self.journal
            .advance(prepared.intent, IntentState::Dispatched)?;
        self.open_device_work()?;
        phase.stop(tenta_device::hot_trace::Point::FlowPrepare);
        let phase = tenta_device::hot_trace::Span::start();
        let proposed =
            self.backend
                .propose(request, position, &self.generated, &prepared.context)?;
        self.recorder.enter(FlowStep::VerifyTarget)?;
        // a verify whose first device call (a plain step) the backend refused with no effect closes the same way
        let verified = match self
            .backend
            .verify(request, position, &proposed, &prepared.context)
        {
            Ok(verified) => verified,
            Err(busy @ StepCommitRefusal::ExecutorBusy { .. }) => {
                return self.step_had_no_effect(prepared, busy);
            }
            Err(refusal) => return Err(refusal),
        };
        // The prefix rule, unchanged and applied to exactly one half of the answer. The accepted
        // part must be a prefix of the proposal, token for token; anything else is a token
        // reaching a commit without having been proposed and confirmed, and it is refused. The
        // correction is not a proposal token and is not measured against the proposal — see
        // [`VerifiedProposal`] — but it is not committed unmeasured either: step 19 decides its
        // position on that position's own logits, exactly as it decides an accepted one.
        let accepted = verified.accepted();
        if accepted.len() > proposed.len() {
            return Err(StepCommitRefusal::BackendAnswerRefused {
                reason: "verified more tokens than it proposed",
            });
        }
        for (offset, token) in accepted.iter().enumerate() {
            if proposed.get(offset) != Some(token) {
                return Err(StepCommitRefusal::UnverifiedTokenReachedCommit {
                    token: u64::from(*token),
                });
            }
        }
        // Step 19, and it runs. The proposal and the verification above answered in finished
        // tokens; what decides which token this step produces is the ordered output transform
        // pipeline of chapter 21, applied here to the target's own logits.
        phase.stop(tenta_device::hot_trace::Point::FlowBackend);
        let phase = tenta_device::hot_trace::Span::start();
        self.recorder.enter(FlowStep::SampleWithConstraints)?;
        let accepted = accepted.to_vec();
        // **a step the backend refused with no effect** (an ordinary `BUSY`: only the first of a step's device calls, a
        // plain step's or a walk's first, is ever answered so) closes as a step that committed nothing, and may be asked
        // again
        let selected = match self.sample_positions(
            request,
            position,
            &accepted,
            verified.correction(),
            &prepared.context,
        ) {
            Ok(selected) => selected,
            Err(busy @ StepCommitRefusal::ExecutorBusy { .. }) => {
                return self.step_had_no_effect(prepared, busy);
            }
            Err(refusal) => return Err(refusal),
        };

        phase.stop(tenta_device::hot_trace::Point::FlowSample);
        let phase = tenta_device::hot_trace::Span::start();
        // The text of exactly the selected tokens. A proposal the transforms did not select
        // contributes nothing: it is not detokenized, not committed and not counted.
        let mut fragments: Vec<String> = Vec::new();
        let mut stop: Option<StopReason> = None;
        for token in &selected {
            if self.backend.is_end_of_sequence(*token) {
                stop = Some(StopReason::EndOfSequence);
                break;
            }
            if self.accepted.parameters().stop_tokens.contains(token) {
                stop = Some(StopReason::StopToken { token: *token });
                break;
            }
            let piece = self.backend.piece(*token)?;
            let text = self.detokenizer.push(*token, &piece)?;
            fragments.push(text);
            if self.detokenizer.stopped().is_some() {
                stop = self.detokenizer.stopped().cloned();
                break;
            }
        }

        phase.stop(tenta_device::hot_trace::Point::FlowDetok);
        let committed: Vec<u32> = selected.iter().copied().take(fragments.len()).collect();
        // Both budgets are decided here rather than after the step returns, so the stop that ends
        // the run is always a stop this step can flush the detokenizer into.
        //
        // The clock is read before the counter: a request that ran out of time ran out of time
        // whether or not it also ran out of tokens, and reporting the token budget for it would
        // send the client after the wrong limit.
        let budget = self.token_budget();
        if stop.is_none()
            && let Some((elapsed_seconds, budget_seconds)) = self.time_budget_spent()
        {
            stop = Some(StopReason::TimeBudget {
                elapsed_seconds,
                budget_seconds,
            });
        }
        if stop.is_none() && self.generated.len() + committed.len() >= budget {
            stop = Some(StopReason::TokenBudget);
        }

        // Ending the stream releases the suffix the detokenizer was holding back in case it turned
        // out to begin a stop string. That text was produced by tokens that are already committed,
        // and dropping it would lose output the client was entitled to — so the run's last step
        // carries it in its outbox rather than the detokenizer swallowing it.
        let tail = match stop.clone() {
            Some(reason) => self.detokenizer.finish(reason)?,
            None => String::new(),
        };
        self.journal
            .advance(prepared.intent, IntentState::Running)?;
        if committed.is_empty() {
            // The step produced no text — the first token step 19 selected was the end-of-sequence
            // token or a configured stop token. A `Decode` payload with an empty token list is not
            // a legal commit, so if there is held text to release, that token itself is what
            // carries it: the transforms selected it, and a token they selected may be committed.
            // It is not counted as generated text.
            if tail.is_empty() {
                // Nothing was committed, so there is nothing for the device still to be doing on
                // this request's behalf: the step is over and its work is closed. The attempt this
                // step journalled before it dispatched is resolved on the same completion rather
                // than left holding its pins.
                self.close_device_work()?;
                self.abandon_step(prepared)?;
                // Steps 20 and 21 are decided for this iteration: there was nothing to commit
                // and nothing to emit. A request that ends on its first token (an empty answer)
                // is a finished request, so the chapter's two steps are entered as the empty
                // decisions they were. Without them `finish` refused such a request with "the
                // request finished without `commit decode`" (found on Bielik 11B, 2026-11-06).
                // No commit is built and nothing reaches the store or the stream.
                self.recorder.enter(FlowStep::CommitDecode)?;
                self.recorder.enter(FlowStep::DetokenizeAndEmit)?;
                if let Some(reason) = stop {
                    self.stop(reason)?;
                }
                return Ok(0);
            }
            let Some(final_token) = selected.first().copied() else {
                return Err(StepCommitRefusal::HeldTextWithoutCommit { bytes: tail.len() });
            };
            self.recorder.enter(FlowStep::CommitDecode)?;
            let outbox = self.outbox_for(&[tail])?;
            self.commit_step(
                prepared,
                StepPayloadPlan::Decode {
                    tokens: vec![final_token],
                },
                outbox,
            )?;
            self.close_device_work()?;
            self.recorder.enter(FlowStep::DetokenizeAndEmit)?;
            if let Some(reason) = stop {
                self.stop(reason)?;
            }
            return Ok(0);
        }
        if !tail.is_empty() {
            fragments.push(tail);
        }
        let phase = tenta_device::hot_trace::Span::start();
        self.recorder.enter(FlowStep::CommitDecode)?;
        let outbox = self.outbox_for(&fragments)?;
        self.commit_step(
            prepared,
            StepPayloadPlan::Decode {
                tokens: committed.clone(),
            },
            outbox,
        )?;
        self.generated.extend(committed.iter().copied());
        phase.stop(tenta_device::hot_trace::Point::FlowCommit);
        let phase = tenta_device::hot_trace::Span::start();
        self.close_device_work()?;

        // Step 21 is the detokenization; the emission of it is the dispatcher's, behind the commit.
        self.recorder.enter(FlowStep::DetokenizeAndEmit)?;
        if let Some(reason) = stop {
            self.stop(reason)?;
        }
        phase.stop(tenta_device::hot_trace::Point::FlowClose);
        Ok(committed.len())
    }

    /// Step 22, first half: a request joining or leaving the batch moves only the generation.
    ///
    /// The composition change goes through `TF-P02-017`'s protocol and registry rather than being
    /// a counter increment beside them: a join takes a real [`RequestSlotLease`] and is refused for
    /// a slot without a zeroization proof, and a leave drives the slot through the whole
    /// `Revoking → Draining → Zeroizing → Released` lifecycle before the generation moves.
    pub fn adjust_batch(&mut self, kind: BatchMutationKind) -> StepCommitResult<BindingGeneration> {
        let protocol = BatchMutationProtocol::new(self.backend.batch_mutation().clone());
        if !protocol.admits(kind) {
            return Err(StepCommitRefusal::BackendAnswerRefused {
                reason: "was asked for a batch mutation it did not declare",
            });
        }
        // Batching two contexts together is only legal if the backend confirms per-slot isolation.
        // The declaration is read here rather than assumed, which is what makes it a declaration.
        let isolation = self.backend.isolation();
        if isolation.mode != tenta_device::isolation::ExecutionIsolationMode::PerSlot
            || !isolation.missing_guarantees().is_empty()
        {
            return Err(StepCommitRefusal::BackendAnswerRefused {
                reason: "does not confirm per-slot isolation, so its batch takes one context only",
            });
        }
        let slot = self.slot;
        let epoch = self.plan_epoch;
        let request = self.accepted.request();
        let tenant = self.accepted.context().tenant();
        let context = self.accepted.context().id();
        match kind {
            BatchMutationKind::Join => {
                let occupied_before = self.slots.generation_of(slot).map_err(executor_refusal)?
                    > tenta_executor::slot::SlotGeneration::initial();
                let lease = protocol
                    .join(
                        &mut self.slots,
                        slot,
                        epoch,
                        request,
                        tenant,
                        context,
                        occupied_before,
                    )
                    .map_err(executor_refusal)?;
                self.slot_lease = Some(lease);
            }
            BatchMutationKind::Leave => {
                let Some(lease) = self.slot_lease else {
                    return Err(StepCommitRefusal::BackendAnswerRefused {
                        reason: "was asked to leave a batch this request never joined",
                    });
                };
                protocol
                    .leave(&mut self.slots, &lease)
                    .map_err(executor_refusal)?;
                self.release_slot()?;
            }
            BatchMutationKind::Compact | BatchMutationKind::Remap => {
                // Neither changes which request owns which slot: compaction moves occupied slots
                // together and a remap changes a slot's physical index. The lease this request
                // holds is still its lease, so no stage of the registry's lifecycle happens and
                // only the generation moves — which is exactly what step 22's first half says a
                // composition change inside one variant does.
            }
            // `BatchMutationKind` is `tenta-executor`'s and is `#[non_exhaustive]`, so the compiler
            // requires an arm for a kind this build does not know. It is a refusal and not silence:
            // publishing a new `BindingGeneration` for a mutation the flow did not perform would
            // say the batch changed in a way nothing here carried out.
            _ => {
                return Err(StepCommitRefusal::BackendAnswerRefused {
                    reason: "was asked for a batch mutation this build does not know",
                });
            }
        }
        let next = self.binding_generation.successor()?;
        // The step is entered once the mutation is admitted. A refused step did not happen, and a
        // trace that recorded it would say the flow had been somewhere it never went.
        self.recorder.enter(FlowStep::AdjustBatchComposition)?;
        self.binding_generation = next;
        Ok(next)
    }

    /// Whether [`Self::release_slot`] would be able to give the slot back, asked without moving it.
    ///
    /// The drain's own first edge — `Active → Revoking` — is a mutation, so the questions it would
    /// refuse on have to be asked before it starts. There are two: an active slot with no lease to
    /// revoke it with, and work the device has not reported back. `self.in_flight` is the count the
    /// registry holds for this request's slot — [`Self::open_device_work`] and
    /// [`Self::close_device_work`] move both together — so it is the same number
    /// [`tenta_executor::slot::SlotRegistry::observe_fence`] would refuse on.
    fn check_slot_releasable(&self) -> StepCommitResult<()> {
        if self.slots.state_of(self.slot).map_err(executor_refusal)?
            == tenta_executor::slot::SlotLeaseState::Released
        {
            return Ok(());
        }
        if self.slots.state_of(self.slot).map_err(executor_refusal)?
            == tenta_executor::slot::SlotLeaseState::Active
            && self.slot_lease.is_none()
        {
            return Err(StepCommitRefusal::BackendAnswerRefused {
                reason: "holds an active slot with no lease to revoke it with",
            });
        }
        if self.in_flight > 0 {
            return Err(StepCommitRefusal::DrainStillInFlight {
                in_flight: self.in_flight,
            });
        }
        Ok(())
    }

    /// Drives a slot the request is giving up all the way to `Released`.
    ///
    /// Every stage is the registry's, in the registry's order: drain, fence, zeroize, release. The
    /// flow does not skip one, and the registry refuses if it tries.
    fn release_slot(&mut self) -> StepCommitResult<()> {
        if self.drain_to_fence()? {
            self.zeroize_and_release()?;
        }
        Ok(())
    }

    /// The drain: revoke, stop taking work, and observe the completion fence.
    ///
    /// Answers `false` when the slot is already released and there is nothing to drain. Everything
    /// else is either a completed drain or a refusal — and the refusal that matters is the fence's:
    /// [`tenta_executor::slot::SlotRegistry::observe_fence`] counts what the device still holds and
    /// will not declare a fence over it. That count is the reason this is a drain rather than a
    /// state name; see [`RequestFlow::cancel`].
    fn drain_to_fence(&mut self) -> StepCommitResult<bool> {
        let slot = self.slot;
        if self.slots.state_of(slot).map_err(executor_refusal)?
            == tenta_executor::slot::SlotLeaseState::Released
        {
            return Ok(false);
        }
        // `Active → Revoking` first, because that is the lifecycle's first edge and the registry
        // refuses a drain from anywhere else.
        if self.slots.state_of(slot).map_err(executor_refusal)?
            == tenta_executor::slot::SlotLeaseState::Active
        {
            let Some(lease) = self.slot_lease else {
                return Err(StepCommitRefusal::BackendAnswerRefused {
                    reason: "holds an active slot with no lease to revoke it with",
                });
            };
            self.slots.revoke(&lease).map_err(executor_refusal)?;
        }
        if self.slots.state_of(slot).map_err(executor_refusal)?
            == tenta_executor::slot::SlotLeaseState::Revoking
        {
            self.slots.begin_drain(slot).map_err(executor_refusal)?;
        }
        match self.slots.observe_fence(slot) {
            Ok(()) => Ok(true),
            Err(tenta_executor::error::ExecutorRefusal::SlotStillDraining {
                in_flight, ..
            }) => Err(StepCommitRefusal::DrainStillInFlight { in_flight }),
            Err(refusal) => Err(executor_refusal(refusal)),
        }
    }

    /// What the fence licenses: overwrite the slot's bytes, then give it back.
    fn zeroize_and_release(&mut self) -> StepCommitResult<()> {
        let slot = self.slot;
        if self.slots.state_of(slot).map_err(executor_refusal)?
            == tenta_executor::slot::SlotLeaseState::Draining
        {
            self.slots
                .begin_zeroization(slot)
                .map_err(executor_refusal)?;
        }
        if self.slots.state_of(slot).map_err(executor_refusal)?
            == tenta_executor::slot::SlotLeaseState::Zeroizing
        {
            self.slots.zeroize(slot).map_err(executor_refusal)?;
            self.slots.release(slot).map_err(executor_refusal)?;
        }
        self.slot_lease = None;
        Ok(())
    }

    /// Opens one piece of device work against this request's slot.
    ///
    /// The registry refuses this for a slot that is revoking or draining, which is what stops a
    /// cancelled request putting more work on a device it is in the middle of giving back.
    fn open_device_work(&mut self) -> StepCommitResult<()> {
        let Some(lease) = self.slot_lease else {
            return Err(StepCommitRefusal::BackendAnswerRefused {
                reason: "was asked for work on a slot whose lease it no longer holds",
            });
        };
        // The lease's plan epoch against the request's. The registry checks the slot identity, the
        // generation and the claims, and it does **not** check this: the epoch is a field of the
        // lease and nothing in `tenta-executor` compares it to anything. So a request that
        // published a new `PlanEpoch` and kept its old lease would go on submitting work under a
        // claim the rebind superseded, and every check between here and the device would pass.
        if lease.epoch() != self.plan_epoch {
            return Err(StepCommitRefusal::SlotLeaseUnderSupersededPlanEpoch {
                lease: lease.epoch().get(),
                plan: self.plan_epoch.get(),
            });
        }
        self.slots.open_work(&lease).map_err(executor_refusal)?;
        self.in_flight = self.in_flight.saturating_add(1);
        Ok(())
    }

    /// Records that one piece of this request's device work completed.
    fn close_device_work(&mut self) -> StepCommitResult<()> {
        if self.in_flight == 0 {
            return Err(StepCommitRefusal::NoWorkInFlight);
        }
        self.slots.close_work(self.slot).map_err(executor_refusal)?;
        self.in_flight -= 1;
        Ok(())
    }

    /// Releases the pins of every attempt the fence resolved.
    ///
    /// [`LeaseReleaseEvidence::ConfirmedFence`] and nothing else. The cancellation is not the
    /// evidence — it never is, and the enum has no variant for it — the fence the registry just
    /// declared is, and it is declared only once the device has reported everything back.
    ///
    /// An attempt whose answer is `Ambiguous` is left exactly where it is: `TF-P02-016`'s journal
    /// refuses to release one on any evidence, because ambiguous means nobody can say whether it
    /// ran. Their number comes back so the caller is told rather than left to notice.
    fn release_fenced_pins(&mut self) -> StepCommitResult<usize> {
        let mut ambiguous = 0;
        for intent in self.journal.unresolved() {
            let state = self.journal.record(intent)?.state();
            match state {
                IntentState::Ambiguous => {
                    ambiguous += 1;
                    continue;
                }
                // The fence says the device reported this attempt back, so `Dispatched` has an
                // answer and moves on to `Running` before it is resolved. The journal's own
                // transition table is what refuses any other route.
                IntentState::Dispatched => {
                    self.journal.advance(intent, IntentState::Running)?;
                }
                IntentState::Resolving | IntentState::Prepared | IntentState::Running => {}
                IntentState::Terminal => continue,
            }
            let released = self
                .journal
                .release_pins(intent, LeaseReleaseEvidence::ConfirmedFence)?;
            self.released_pins.extend(released);
        }
        Ok(ambiguous)
    }

    /// Step 22, second half: a change of plan publishes an epoch, at a committed safe point.
    ///
    /// The safe point is an argument rather than a flag, so there is no call that publishes one
    /// without naming which committed safe point it stands on.
    pub fn publish_plan_epoch(&mut self, next: PlanEpoch) -> StepCommitResult<PlanEpoch> {
        if !self
            .backend
            .batch_mutation()
            .safe_points
            .contains(&BatchMutationSafePoint::CommittedSafePoint)
        {
            return Err(StepCommitRefusal::PlanChangeOutsideSafePoint);
        }
        let StepCommitAnchor::Previous { commit_hash, .. } = &self.anchor else {
            // Nothing has been committed, so there is no safe point to stand on.
            return Err(StepCommitRefusal::PlanChangeOutsideSafePoint);
        };
        // Attested against the store, not made out of the flow's own field. The anchor is this
        // process's belief about where the request is; the head record is the fact. A flow whose
        // anchor is behind the head — or a caller replaying an old commit's hash — is refused here
        // rather than publishing an epoch against a safe point the request has moved past.
        let safe_point = CommittedSafePointRef::attested_by(
            &HeadSafePoint::new(&self.store, self.accepted.request()),
            commit_hash.clone(),
        )
        .map_err(executor_refusal)?;
        // A new epoch is a full rebind, and the slot lease is rebound with it — so the drain this
        // request would have to survive is asked about **before** the epoch moves, not after. A
        // publish that moved the epoch and then failed to give the slot back would leave the flow
        // holding a lease under a superseded epoch, which is the state the rebind exists to remove.
        self.check_slot_releasable()?;
        // Chapter 33 requires the live re-check and a token of the operation's own kind before a
        // rebind publish, exactly as it does before a commit or a dispatch. The two halves are two
        // attempts and two tokens: preparing a rebind is not publishing one.
        self.authority
            .check(
                &self.clock,
                self.accepted.context().id(),
                AuthorizedOperationKind::PrepareRebind,
            )
            .map_err(StepCommitRefusal::Authorization)?;
        let prepare = self.issue(AuthorizedOperationKind::PrepareRebind, "plan-epoch-prepare")?;
        self.authority
            .check(
                &self.clock,
                self.accepted.context().id(),
                AuthorizedOperationKind::PublishRebind,
            )
            .map_err(StepCommitRefusal::Authorization)?;
        let publish = self.issue(AuthorizedOperationKind::PublishRebind, "plan-epoch-publish")?;
        // Spent, not dropped. Both belong to `AuthoritativeStore::PreparationRegistry` — which
        // `tenta-security`'s own table says is process-local, because a prepared rebind candidate a
        // crash orphans is aborted and collected rather than resumed — so the store that consumes
        // them has no journal, and that is the contract's answer rather than a shortcut here.
        self.consumption.consume(prepare, &self.clock)?;
        self.consumption.consume(publish, &self.clock)?;
        let protocol = BatchMutationProtocol::new(self.backend.batch_mutation().clone());
        let published = protocol
            .publish_epoch(&safe_point, self.plan_epoch, next)
            .map_err(|_| StepCommitRefusal::PlanChangeOutsideSafePoint)?;
        self.recorder.enter(FlowStep::AdjustBatchComposition)?;
        self.plan_epoch = published;
        // A new epoch is a full rebind, so the generation restarts under it.
        self.binding_generation = BindingGeneration::initial();
        // And the slot goes through the registry's whole lifecycle under the new epoch rather than
        // being carried across it. `CLAUDE.md`: a new `PlanEpoch` "requires a full rebind at a
        // `CommittedSafePoint`" — the lease is part of what is rebound, because its epoch is part
        // of its claim. A request that left the batch has nothing to rebind and rebinds nothing.
        self.rebind_slot_to(published)?;
        Ok(published)
    }

    /// Gives the slot back and takes it again under `epoch`.
    ///
    /// Every stage is the registry's, in the registry's order — the same four
    /// [`Self::release_slot`] drives — and then one `acquire`, which is the only call that mints a
    /// lease carrying an epoch. Nothing here reaches inside a lease to overwrite a field: a lease
    /// under a new epoch is a new lease, taken after the old one was drained, fenced, zeroized and
    /// released.
    fn rebind_slot_to(&mut self, epoch: PlanEpoch) -> StepCommitResult<()> {
        if self.slot_lease.is_none() {
            return Ok(());
        }
        self.release_slot()?;
        let lease = self
            .slots
            .acquire(
                self.slot,
                epoch,
                self.accepted.request(),
                self.accepted.context().tenant(),
                self.accepted.context().id(),
            )
            .map_err(executor_refusal)?;
        self.slot_lease = Some(lease);
        Ok(())
    }

    /// Whether step 23's loop has another iteration in it.
    ///
    /// The loop's condition, as a question a caller may ask. It is the same condition
    /// [`Self::run_to_stop`] loops on, read from the same two facts — the request has not ended
    /// and the token budget is not spent — so a caller driving the loop by hand stops exactly where
    /// the built-in loop stops.
    #[must_use]
    pub fn is_generating(&self) -> bool {
        self.outcome.is_none() && self.generated.len() < self.token_budget()
    }

    /// The most tokens this request may generate. The budget step 23's loop counts against.
    #[must_use]
    pub fn token_budget(&self) -> usize {
        let own = self.accepted.parameters().max_tokens as usize;
        self.budget_cap.map_or(own, |cap| cap.min(own))
    }

    /// **Lowers the most this request may generate to `total` tokens, or lifts the lowering.**
    ///
    /// The serving core calls this when the shared key and value pool cannot cover the room the
    /// request would need to go on: the request then ends by the ordinary token budget, so it
    /// finishes `length`, its detokenizer flushes what it held and its text is whole. Never below
    /// what is already generated. `None` lifts it, for a pool that has room again.
    pub fn cap_budget(&mut self, total: Option<usize>) {
        self.budget_cap = total.map(|total| total.max(self.generated.len()));
    }

    /// **Ends the request now with the token budget as its reason**, for a pool that cannot give
    /// it room for even one more step. Between two iterations of the loop, where the recorder is
    /// complete. **What the detokenizer still held (a possible stop string's text, an unfinished
    /// character as U+FFFD) is committed in a flush** (owner decision of 2026-11-20, the review of
    /// c76ad04ce: it was dropped): the request's last commit, its outbox the tail and no token, the next
    /// version of the same state with no device effect. An empty tail writes no flush.
    pub fn end_for_capacity(&mut self) -> StepCommitResult<()> {
        if self.outcome.is_some() || self.cancelled {
            return Ok(());
        }
        // the step is prepared before the stream is finished (the review of 93be22159, its Low 1): a refused
        // preparation leaves the tail where it was, its error the caller's
        // decided on the text the finish gives out, not on whether anything is held: a stop string the flushed text
        // completes can leave nothing to send (the review of 00a63877a, its Low 3)
        let tail = self.detokenizer.tail_for(StopReason::TokenBudget)?;
        if !tail.is_empty() {
            let prepared = self.prepare_step()?;
            // **the tail is committed before the stream is finished** (the review of 613e2392a, its Low 2): a
            // commit refused leaves the stream holding it; and a refusal before the commit gives the prepared
            // attempt back (its Low 3) rather than leaving its intent Dispatched with its pins
            // the journal's only road to a commit is Dispatched then Running (`IntentState::may_move_to`); a flush
            // dispatches no device word, so its Dispatched records the host's own attempt and nothing else
            let ready = self
                .journal
                .advance(prepared.intent, IntentState::Dispatched)
                .and_then(|()| self.journal.advance(prepared.intent, IntentState::Running))
                .and_then(|()| self.outbox_for(&[tail]));
            let outbox = match ready {
                Ok(outbox) => outbox,
                Err(refusal) => {
                    // (released on `Completion`: a flush's ticket is the host's own attempt, no device word was ever
                    // sent under it, and the refusal is that attempt's completion; no other evidence of the four fits
                    // better, and a no-dispatch proof is the orphan collector's, read from the authoritative store; the
                    // review of 239e8d8c6, its Low 4)
                    let _given_back = self.abandon_step(prepared);
                    return Err(refusal);
                }
            };
            self.commit_step(prepared, StepPayloadPlan::Flush, outbox)?;
            let _committed = self.detokenizer.finish(StopReason::TokenBudget)?;
        } else {
            let _nothing = self.detokenizer.finish(StopReason::TokenBudget)?;
        }
        self.outcome = Some(FlowOutcome::Completed);
        Ok(())
    }

    /// One iteration of step 23's loop: the decode step, and the marker that closes the iteration.
    ///
    /// The entry a caller needs to drive the loop itself. `run_to_stop` used to be the only way
    /// into step 23, so a caller that wanted to do anything between two iterations — dispatch the
    /// outbox, take an inter-token interval, account for host overhead — had to call
    /// [`Self::decode_step`] directly and lose the step-23 marker, which then made
    /// [`FlowRecorder::require_complete`] refuse at [`Self::finish`]. `TF-P02-024` reported that as
    /// the direct cause of its missing inter-token intervals and three of its five host-overhead
    /// parts.
    ///
    /// It changes nothing about when output may leave. `ARCH-STEP-COMMIT`'s rule is structural and
    /// stays structural: this returns a count, never text, and a fragment reaches a client only
    /// through [`Self::dispatch_outbox`], which reads the committed outbox out of the store. A
    /// caller that calls this and then dispatches is emitting after the commit because there is no
    /// other order available to it.
    ///
    /// Returns how many tokens the iteration committed. Zero means the step ended the run.
    pub fn decode_once(&mut self) -> StepCommitResult<usize> {
        let produced = self.decode_step()?;
        // Step 23 closes an iteration rather than opening one: the chapter puts it after the
        // emission, and a marker entered first would put the trace out of the chapter's order.
        self.recorder.enter(FlowStep::RepeatUntilStop)?;
        Ok(produced)
    }

    /// Step 23: decode until a stop condition, a cancellation or the token budget, **emitting
    /// nothing**.
    ///
    /// Written over [`Self::decode_once`] and [`Self::is_generating`], so the loop a caller drives
    /// by hand and the loop this runs are the same loop rather than two statements of one.
    ///
    /// **It is not the shape chapter 38.1 asks a serving caller for, and since 2026-08-25 that is
    /// said here rather than discovered downstream.** The chapter puts the emission at step 21,
    /// between the commit at step 20 and the repeat at step 23, so a caller that runs this and then
    /// dispatches has emitted every fragment of the request after the last one was produced. That
    /// is what the serving entry did until `TF-P02-024` round 6, and it is what made every
    /// inter-token interval it reported a fraction of a microsecond. A caller that shows text to a
    /// client, or measures when it did, drives [`Self::decode_once`] and [`Self::stream_outbox`]
    /// itself; this remains for a caller that wants the tokens and no stream.
    pub fn run_to_stop(&mut self) -> StepCommitResult<usize> {
        while self.is_generating() {
            if self.decode_once()? == 0 {
                break;
            }
        }
        self.close_generation()?;
        Ok(self.generated.len())
    }

    /// Closes step 23's loop for a run that never entered it.
    ///
    /// The budget is decided inside the step, so a run that reached it has already stopped and
    /// flushed. This only covers the case where the budget was already met before the loop — which
    /// is a case a caller driving the loop by hand reaches exactly as this one does, so it is a
    /// method rather than three lines duplicated at each call site.
    pub fn close_generation(&mut self) -> StepCommitResult<()> {
        if self.outcome.is_none() && self.generated.len() >= self.token_budget() {
            self.stop(StopReason::TokenBudget)?;
        }
        Ok(())
    }

    /// Steps 24 to 26.
    ///
    /// The order matters and is the chapter's: publish what is cacheable, then release, then
    /// account. Releasing before publishing would publish from resources that are gone.
    pub fn finish(&mut self) -> StepCommitResult<&AccountingRecord> {
        if self.accounting.is_some() {
            return self
                .accounting
                .as_ref()
                .ok_or(StepCommitRefusal::FlowAlreadyFinished);
        }
        let outcome = self.outcome.clone().unwrap_or(FlowOutcome::Completed);

        // Every check first, and only then the first side effect. Steps 24 and 25 publish the
        // cacheable state and give five reservations back; a refusal after either of them leaves
        // the request published, its resources gone, no `AccountingRecord` and no second attempt —
        // the recorder refuses step 24 a second time, so step 26 becomes unreachable. So the two
        // things that can refuse here are asked before anything is published: whether the run is
        // complete enough to finalize, and whether the slot can actually be given back.
        if outcome == FlowOutcome::Completed {
            self.recorder
                .require_complete_before(Some(FlowStep::PublishCacheableState))?;
        }
        self.check_slot_releasable()?;

        self.recorder.enter(FlowStep::PublishCacheableState)?;
        let tokens = self.accepted.tokens().len();
        let fingerprint = self.accepted.fingerprint().clone();
        self.cache.publish(&fingerprint, tokens);

        self.recorder.enter(FlowStep::ReleaseResources)?;
        let released = self.reservations.release()?.len();
        let pins = self.released_pins.len();
        // Step 25 releases the slot lease as well, through the registry's own lifecycle. What the
        // end-of-run assertion then reads is the registry's slot state, not a flag on a counter.
        // `check_slot_releasable` above asked the same questions this can refuse on, so a refusal
        // here would mean the registry moved between the two calls rather than that the flow
        // published before it checked.
        self.release_slot()?;

        self.recorder.enter(FlowStep::Finalize)?;
        // A request that was cancelled or ended by an authorization error did not run the rest of
        // the chapter, and demanding that it had would refuse every such request. Completeness is
        // asked of a request that completed.
        if outcome == FlowOutcome::Completed {
            self.recorder.require_complete()?;
        }
        self.outcome = Some(outcome.clone());
        self.accounting = Some(AccountingRecord {
            request: self.accepted.request(),
            prompt_tokens: tokens,
            generated_tokens: self.generated.len(),
            commits: self.commits,
            outcome,
            reservations_released: released,
            pins_released: pins,
        });
        self.accounting
            .as_ref()
            .ok_or(StepCommitRefusal::FlowAlreadyFinished)
    }

    /// Cancellation: stop planning new work, drain what is in flight, drop its unpublished result.
    ///
    /// It does not pretend to interrupt a kernel that cannot be interrupted. Three things happen,
    /// in this order, and the middle one is the drain.
    ///
    /// 1. **No new work is planned.** Every entry point refuses from here on.
    /// 2. **The drain.** The slot is revoked, put into `Draining`, and then the completion fence is
    ///    asked for. [`tenta_executor::slot::SlotRegistry::observe_fence`] counts what the device
    ///    still holds and refuses while the count is not zero, so a cancellation with a step in
    ///    flight comes back [`StepCommitRefusal::DrainStillInFlight`] carrying that count
    ///    and the request stays draining. When the device reports the work back — through
    ///    [`RequestFlow::observe_completion`], which is the only thing that closes an opened piece
    ///    of work — cancelling again fences, releases the pins of every attempt the fence resolved
    ///    on [`LeaseReleaseEvidence::ConfirmedFence`], overwrites the slot's bytes and gives it
    ///    back. Cancellation itself never releases a pin; the fence does, and the fence is a fact
    ///    about the device rather than about the caller's intention.
    /// 3. **The unpublished result is dropped.** Whatever the detokenizer was holding back is kept
    ///    in [`RequestFlow::withheld_on_cancel`] and put into no outbox record, so what was
    ///    discarded can be read and shown to be nowhere else.
    ///
    /// Calling it again is how a caller finishes a drain that could not finish the first time. The
    /// first call's decisions are not taken twice.
    pub fn cancel(&mut self) -> StepCommitResult<()> {
        self.cancelled = true;
        self.outcome = Some(FlowOutcome::Cancelled);
        if self.withheld_on_cancel.is_none() {
            // Whatever the detokenizer was holding back is the unpublished result of work that has
            // already been committed, and a cancelled request publishes nothing further — so it is
            // taken out of the detokenizer and kept here instead of being emitted. The drop is the
            // decision, and it is the one the contract names.
            self.withheld_on_cancel = Some(self.detokenizer.finish(StopReason::Cancelled)?);
        }
        self.dispatcher.terminate(FlowOutcome::Cancelled);
        if !self.drain_to_fence()? {
            return Ok(());
        }
        let ambiguous = self.release_fenced_pins()?;
        self.zeroize_and_release()?;
        if ambiguous > 0 {
            return Err(StepCommitRefusal::AmbiguousAttemptsHoldTheirPins {
                attempts: ambiguous,
            });
        }
        Ok(())
    }

    /// The device reporting one piece of this request's work back.
    ///
    /// The completion callback of an asynchronous submission path, written as a call because this
    /// flow's caller drives it. It is the **only** thing that reduces what the slot registry counts
    /// as in flight, which is what makes a drain provable: a fence is refused until every piece of
    /// work opened has been reported back through here, and no amount of cancelling substitutes
    /// for one of these arriving.
    pub fn observe_completion(&mut self) -> StepCommitResult<()> {
        self.close_device_work()
    }

    /// How many pieces of this request's work the device has not reported back.
    #[must_use]
    pub const fn in_flight(&self) -> usize {
        self.in_flight
    }

    /// The text a cancellation took out of the detokenizer and did not publish.
    ///
    /// `None` until the request is cancelled. Empty where the detokenizer was holding nothing.
    #[must_use]
    pub fn withheld_on_cancel(&self) -> Option<&str> {
        self.withheld_on_cancel.as_deref()
    }

    /// Whether the request was cancelled.
    #[must_use]
    pub const fn is_cancelled(&self) -> bool {
        self.cancelled
    }

    /// One outbox dispatch attempt, with its own token.
    ///
    /// The live check comes first: chapter 33 requires it before an emission, and a token minted
    /// before a revocation does not survive one.
    pub fn dispatch_outbox<T: OutputTransport + ?Sized>(
        &mut self,
        transport: &mut T,
    ) -> StepCommitResult<Vec<Delivery>> {
        if self.outcome.as_ref() == Some(&FlowOutcome::AmbiguousOutput) {
            return Err(StepCommitRefusal::AmbiguousAckCursor {
                request: self.accepted.request(),
                reported: 0,
            });
        }
        self.authority
            .check(
                &self.clock,
                self.accepted.context().id(),
                AuthorizedOperationKind::OutboxDispatch,
            )
            .map_err(StepCommitRefusal::Authorization)?;
        let admission = self.issue(AuthorizedOperationKind::OutboxDispatch, "outbox-dispatch")?;
        self.dispatcher.dispatch(
            &self.store,
            transport,
            admission,
            &mut self.consumption,
            &self.clock,
        )
    }

    /// One streaming dispatch attempt: what has been committed since the last one, and its own
    /// token.
    ///
    /// The emission of step 21, for a caller driving step 23's loop itself. Every guard
    /// [`Self::dispatch_outbox`] takes is taken here too, in the same order and for the same
    /// reasons — the ambiguous cursor, the live authorization check, a token minted for this
    /// attempt and no other — and what differs is only where the attempt starts reading. See
    /// [`OutboxDispatcher::stream`] for why that difference exists and what it does not weaken.
    pub fn stream_outbox<T: OutputTransport + ?Sized>(
        &mut self,
        transport: &mut T,
    ) -> StepCommitResult<Vec<Delivery>> {
        if self.outcome.as_ref() == Some(&FlowOutcome::AmbiguousOutput) {
            return Err(StepCommitRefusal::AmbiguousAckCursor {
                request: self.accepted.request(),
                reported: 0,
            });
        }
        self.authority
            .check(
                &self.clock,
                self.accepted.context().id(),
                AuthorizedOperationKind::OutboxDispatch,
            )
            .map_err(StepCommitRefusal::Authorization)?;
        let admission = self.issue(AuthorizedOperationKind::OutboxDispatch, "outbox-stream")?;
        self.dispatcher.stream(
            &self.store,
            transport,
            admission,
            &mut self.consumption,
            &self.clock,
        )
    }

    /// The client's acknowledgement. An ambiguous one ends the request.
    ///
    /// "Ends" is a state, not a returned error. After an ambiguous cursor the flow refuses to
    /// generate and refuses to dispatch, because the contract forbids resuming emission from a
    /// cursor nothing can account for — and an error a caller may ignore is not a refusal to
    /// resume.
    pub fn acknowledge(&mut self, cursor: OutputAckCursor) -> StepCommitResult<OutputAckCursor> {
        match self.dispatcher.acknowledge(&mut self.store, cursor) {
            Ok(next) => Ok(next),
            Err(refusal) => {
                if matches!(refusal, StepCommitRefusal::AmbiguousAckCursor { .. }) {
                    self.outcome = Some(FlowOutcome::AmbiguousOutput);
                    self.cancelled = true;
                    self.dispatcher.terminate(FlowOutcome::AmbiguousOutput);
                }
                Err(refusal)
            }
        }
    }

    /// Records how the request ended, so the outbox may be collected on the second disjunct.
    pub fn terminate_outbox(&mut self) {
        if let Some(outcome) = self.outcome.clone() {
            self.dispatcher.terminate(outcome);
        }
    }

    /// Collects one outbox record, refusing before its acknowledgement is durable enough.
    pub fn collect_outbox(&mut self, sequence: OutputSequence) -> StepCommitResult<()> {
        self.dispatcher.collect(&self.store, sequence)
    }

    /// Where recovery resumes: the last committed safe point, and nothing else.
    ///
    /// It reads the chain out of the store rather than anything in memory, which is what makes it a
    /// resume rather than a continuation.
    pub fn last_safe_point(&self) -> StepCommitResult<StepCommitId> {
        let chain = self.store.chain(self.accepted.request())?;
        chain
            .last()
            .copied()
            .ok_or(StepCommitRefusal::ResumeNotFromLastSafePoint {
                expected: 0,
                found: 0,
            })
    }

    /// Re-checks authorization and answers where the request resumes from.
    ///
    /// A context that has been revoked or has expired ends the request with an authorization error:
    /// nothing is resumed and nothing further is emitted.
    pub fn recover(&mut self) -> StepCommitResult<StepCommitId> {
        match self.authority.check(
            &self.clock,
            self.accepted.context().id(),
            AuthorizedOperationKind::Recovery,
        ) {
            Ok(_) => {}
            Err(refusal) => {
                self.outcome = Some(FlowOutcome::AuthorizationTerminated);
                self.cancelled = true;
                return Err(StepCommitRefusal::Authorization(refusal));
            }
        }
        let resume = self.last_safe_point()?;

        // The chain is the only account of what happened. Everything in memory ahead of it is
        // discarded — a token generated into a commit that did not land did not happen.
        let chain = self.store.chain(self.accepted.request())?;
        let expected_chunks = self.expected_prefill_chunks();
        // **the chain's own kinds say which commits wrote the prompt** (the review of 3e6ef7a08, its Medium): a
        // count against today's geometry took a prompt chunk for a decode where another request had published a
        // longer prefix before the reopen; the prompt commits come first and every commit after them is past the
        // prompt (decode commits, and a flush where one ended the request)
        let kinds = self.store.chain_workloads(self.accepted.request())?;
        let chunks = kinds
            .iter()
            .take_while(|kind| **kind == StatefulWorkloadKind::PrefillChunk)
            .count();
        let decoded = chain.len().saturating_sub(chunks);
        // the run's figures are not pinned in the record: a chain the reopened geometry does not cut the same way is
        // refused, never resumed under the wrong positions (a prompt commit after a decode, more prompt commits than
        // the reopened flow cuts, or a decode before the whole prompt)
        let disagrees = kinds.len() != chain.len()
            || kinds
                .get(chunks..)
                .is_some_and(|later| later.contains(&StatefulWorkloadKind::PrefillChunk))
            || chunks > expected_chunks
            || (decoded > 0 && chunks != expected_chunks);
        if disagrees {
            return Err(StepCommitRefusal::RecoveredChainDisagrees {
                prefill_commits: chunks,
                later_commits: decoded,
                expected_chunks,
            });
        }
        // The prefill picks up where the committed chunks left off, so a resumed request neither
        // repeats a chunk nor skips one.
        // where the committed chunks end, cut as the flow cuts them (a run that started off the pinned grid, or one
        // with an end cut, does not advance a whole chunk a commit)
        let prefilled_through = position_after_chunks(
            self.reusable_prefix,
            chunks,
            self.prefill_chunk_tokens,
            self.accepted.tokens().len(),
            self.cuts(),
        );
        let next_step = (chain.len() as u64).saturating_add(1);
        // **a request whose last commit is a flush is finished** (owner decision of 2026-11-20): nothing is
        // re-issued for it and nothing past the flush is resumed
        let ended_by_flush = self
            .store
            .request_record(self.accepted.request())?
            .head()
            .is_some_and(|head| head.workload() == StatefulWorkloadKind::Flush);

        // Resuming a request that already decoded means submitting again at the position the
        // interrupted step was working on — and that step may have reached the device before it
        // died, because the durable `Resolving` record precedes the call rather than replacing it.
        // So the position the resumed run asks for is a position whose dispatch is not accounted
        // for, and chapter 33 allows that only where the backend's declaration says the operation
        // may be replayed. The declaration is consulted here rather than defaulted to a retry.
        //
        // Reading the committed tokens below is *not* part of what this gates: it is a read of the
        // chain and reaches no backend.
        if decoded > 0 && !ended_by_flush {
            // What the resumed run will re-issue is a `Submit`.
            let operation = BackendOperationKind::Submit;
            let decision = self.recovery_decision(operation)?;
            // Replay-safe means it may simply be run again. A deduplicated dispatch is also
            // permitted, because the commits that follow carry idempotency keys the store
            // deduplicates. A level that demands a durable query first is *not* something this
            // synchronous replay performs, so it refuses rather than redispatching by default —
            // which is the "default retry" the card forbids.
            if !matches!(
                decision,
                RecoveryDecision::ReplayPermitted | RecoveryDecision::RequiresDeduplicatedDispatch
            ) {
                return Err(StepCommitRefusal::RecoveryRedispatchNotPermitted {
                    operation,
                    decision,
                });
            }
        }

        // The committed prefix is **read**, not recomputed. `StepCommitStore::committed_tokens`
        // answers with the tokens the chain's `Decode` payloads carry, in commit order, and those
        // are the request's answer: chapter 21.2 puts the resume point at the last
        // `CommittedSafePoint` and nowhere else.
        //
        // It used to be rebuilt by re-issuing `propose`/`verify` for every committed position. That
        // was sound only while the committed set *was* the verified set. It is not: `TF-P02-034`
        // made step 19's ordered transforms the authority over each position, and
        // `sample_positions` pushes the transform's token even where it disagrees with the verified
        // candidate — so a request with any non-neutral sampling commits tokens the proposer never
        // offered, and replaying the proposer would resume a different continuation under sequence
        // numbers the client already has.
        //
        // The detokenizer is rebuilt by pushing exactly those tokens back through it, under exactly
        // the guards `decode_step` applies, so its held-back suffix comes back as the interrupted
        // run had it: a stop token or the end of sequence ends the walk without being counted,
        // which is what the run did with it.
        let mut detokenizer = StreamingDetokenizer::new(self.accepted.parameters().stop.clone())?;
        let mut generated = Vec::new();
        let committed = self.store.committed_tokens(self.accepted.request())?;
        for token in committed {
            let token = token.get();
            if self.backend.is_end_of_sequence(token) {
                break;
            }
            if self.accepted.parameters().stop_tokens.contains(&token) {
                break;
            }
            let piece = self.backend.piece(token)?;
            detokenizer.push(token, &piece)?;
            generated.push(token);
            if detokenizer.stopped().is_some() {
                break;
            }
        }
        // The sequences already committed are already spoken for; the next one follows them.
        let committed_through = self
            .store
            .request_record(self.accepted.request())?
            .committed_through()
            .map_or(0, OutputSequence::get);
        let next_sequence = committed_through.saturating_add(1);

        // **The recorder carries the steps the chain proves** (the open item of 2026-11-21: a recovered flow's
        // `finish` refused FlowStepMissing { ChunkedPrefill }, its recorder holding no marker of the steps the run
        // before the restart took): the commits before the restart are durable, so a committed prompt chunk proves
        // the prefill's two steps and a commit past the prompt proves the decode loop's required steps (16 and 22,
        // optional, are not entered), each entered once in the chapter's order; the recorder does not demand to have
        // seen them run. Entered before anything of the flow moves (the review of 3e6ef7a08, its Low 1), so a
        // refusal here leaves the admission unspent and the flow as it was. A recovered flow is past these steps:
        // a later `choose_plan` is refused out of order (its Low 2), the plan being chosen before `recover`.
        let proven = |step: FlowStep| {
            step.position().is_some_and(|position| {
                (chunks > 0
                    && (FlowStep::ChunkedPrefill.position()
                        ..=FlowStep::CommitPrefillChunk.position())
                        .contains(&Some(position)))
                    || (decoded > 0
                        && (FlowStep::AdmitToDecodeLoop.position()
                            ..=FlowStep::RepeatUntilStop.position())
                            .contains(&Some(position)))
            })
        };
        for step in FlowStep::SEQUENCE {
            if proven(*step)
                && step.scope().is_required()
                && !self.recorder.entered().contains(step)
            {
                self.recorder.enter(*step)?;
            }
        }
        let admission = self.issue(AuthorizedOperationKind::Recovery, "request-flow-recovery")?;
        self.consumption.consume(admission, &self.clock)?;

        // a flush ended the stream: its text is already in its outbox record, so the stream is finished as it was
        // and the request is complete, with nothing to send again
        if ended_by_flush {
            let _delivered = detokenizer.finish(StopReason::TokenBudget)?;
            self.outcome = Some(FlowOutcome::Completed);
        }
        self.prefilled_through = prefilled_through;
        self.next_step = next_step;
        self.next_commit = next_step;
        self.detokenizer = detokenizer;
        self.generated = generated;
        self.next_sequence = next_sequence;
        Ok(resume)
    }

    /// What the backend's declaration allows for one kind of operation.
    ///
    /// The absence of a row is not a default retry. It falls through to the operation's own replay
    /// safety, and a kind that is not replay-safe with no declared level is a refusal.
    pub fn recovery_decision(
        &self,
        operation: BackendOperationKind,
    ) -> StepCommitResult<RecoveryDecision> {
        self.backend
            .attempt_recovery()
            .decide_retry(operation)
            .map_err(|_| StepCommitRefusal::BackendAnswerRefused {
                reason: "declares no recovery level for an operation that may not be replayed",
            })
    }

    /// How many prompt tokens are still to be prefilled: zero once [`Self::prefill`] (or enough
    /// [`Self::prefill_chunks`] calls) wrote the whole prompt.
    #[must_use]
    pub fn prefill_remaining(&self) -> usize {
        self.accepted
            .tokens()
            .len()
            .saturating_sub(self.prefilled_through)
    }

    /// The pinned chunk size this flow cuts its prompt at.
    #[must_use]
    pub const fn prefill_chunk_tokens(&self) -> usize {
        self.prefill_chunk_tokens
    }

    /// How many prefill chunks are still to run: the prompt tokens left cut at the pinned chunk size,
    /// zero once the prompt is written. The chunks are the pinned ones, so this is a function of the
    /// prompt and of how many chunks already ran, never of any other request.
    #[must_use]
    pub fn prefill_chunks_remaining(&self) -> usize {
        chunks_between_cut(
            self.prefilled_through,
            self.accepted.tokens().len(),
            self.prefill_chunk_tokens,
            self.cuts(),
        )
    }

    /// How many prefill chunks this request's pinned input implies.
    ///
    /// A function of the prompt, the reusable prefix and the pinned chunk size, all of which are
    /// fixed before the first chunk runs. That is what makes it usable as a count on resume rather
    /// than a number somebody remembered.
    #[must_use]
    pub fn expected_prefill_chunks(&self) -> usize {
        chunks_between_cut(
            self.reusable_prefix,
            self.accepted.tokens().len(),
            self.prefill_chunk_tokens,
            self.cuts(),
        )
    }

    /// The committed output, read out of the store, in sequence order.
    ///
    /// The only account of what a client was entitled to see. A resumed request is compared against
    /// this rather than against anything the process was holding.
    pub fn committed_output(&self) -> StepCommitResult<Vec<(u64, String)>> {
        let mut output = Vec::new();
        for record in self.store.committed_outbox(self.accepted.request())? {
            let first = record.first_sequence().get();
            for (offset, fragment) in record.fragments().iter().enumerate() {
                let StepOutputFragment::TokenText(text) = fragment else {
                    continue;
                };
                output.push((first + offset as u64, text.text().to_owned()));
            }
        }
        Ok(output)
    }

    /// **What an ended flow kept of its steps**: the commit store, the consumption records and the submission journal, a few
    /// records a token. Nothing reads them again, and freeing them takes time that grows with the answer, so the caller
    /// chooses where it is spent. The backend's handle and the slot are given back here.
    pub fn into_history(self) -> (S, AdmissionConsumption, SubmissionJournal) {
        (self.store, self.consumption, self.journal)
    }

    /// The steps entered, in the order they were entered.
    #[must_use]
    pub fn trace(&self) -> &[FlowStep] {
        self.recorder.entered()
    }

    #[must_use]
    pub const fn store(&self) -> &S {
        &self.store
    }

    #[must_use]
    pub const fn backend(&self) -> &B {
        &self.backend
    }

    /// The one authorization state machine of this request's `SecurityContextId`.
    ///
    /// Every concurrent flow of that context answers this with the same machine, because they were
    /// all handed the same [`Arc`]. That is the ownership rule as an observable fact rather than a
    /// convention: `std::ptr::eq` on two flows' answers is a test.
    #[must_use]
    pub fn authority(&self) -> &AuthorizationStateMachine {
        &self.authority
    }

    /// A second handle on that machine, for a caller opening another flow of the same context.
    #[must_use]
    pub fn authority_handle(&self) -> Arc<AuthorizationStateMachine> {
        Arc::clone(&self.authority)
    }

    /// When every token this flow mints stops being good.
    ///
    /// The admission grant's horizon and the credential's expiry, whichever comes first.
    #[must_use]
    pub const fn authorization_expiry(&self) -> SecureTimestamp {
        self.authorization_expiry
    }

    #[must_use]
    pub const fn journal(&self) -> &SubmissionJournal {
        &self.journal
    }

    #[must_use]
    pub const fn reservations(&self) -> &ReservationSet {
        &self.reservations
    }

    #[must_use]
    pub const fn detokenizer(&self) -> &StreamingDetokenizer {
        &self.detokenizer
    }

    #[must_use]
    pub const fn dispatcher(&self) -> &OutboxDispatcher {
        &self.dispatcher
    }

    #[must_use]
    pub const fn cache(&self) -> &PrefixCache {
        &self.cache
    }

    /// The slot registry this request's lease lives in. What the end-of-run assertion reads.
    #[must_use]
    pub const fn slots(&self) -> &SlotRegistry {
        &self.slots
    }

    /// The lease the request holds, while it holds one.
    #[must_use]
    pub const fn slot_lease(&self) -> Option<RequestSlotLease> {
        self.slot_lease
    }

    #[must_use]
    pub fn generated(&self) -> &[u32] {
        &self.generated
    }

    #[cfg(test)]
    pub(crate) fn recovery_application_state_for_test(&self) -> RecoveryApplicationState {
        RecoveryApplicationState {
            prefilled_through: self.prefilled_through,
            next_step: self.next_step,
            next_commit: self.next_commit,
            next_sequence: self.next_sequence,
            generated: self.generated.clone(),
            detokenizer_emitted: self.detokenizer.emitted().to_owned(),
            detokenizer_held: self.detokenizer.held().to_owned(),
            detokenizer_unfinished: self.detokenizer.unfinished_bytes().to_owned(),
        }
    }

    /// What step 19 did in the step that ran last, one entry per position it decided.
    ///
    /// The logits as the transforms left them, and the selection they ended in. This is the
    /// evidence that the step happened: a recorder entry says a step was entered, and these are the
    /// numbers it changed.
    #[must_use]
    pub fn last_sampling(&self) -> &[SamplingRecord] {
        &self.sampling
    }

    /// Re-provisions the secure clock this request decides expiry and its time budget against.
    ///
    /// The flow reads no clock of its own — `tenta_core_types::SecureClock` is the only time this
    /// tree will act on and it is provisioned from outside. A driver that runs a request over more
    /// than an instant reports the current provisioned time here, and a reading earlier than the
    /// last one is refused: a clock that went backwards would make an expired context live again
    /// and a spent budget unspent.
    pub fn observe(&mut self, clock: ProvisionedClock) -> StepCommitResult<()> {
        if let (Some(next), Some(current)) = (clock.now(), self.clock.now())
            && next.seconds() < current.seconds()
        {
            return Err(StepCommitRefusal::SecureClockWentBackwards {
                from: current.seconds(),
                to: next.seconds(),
            });
        }
        self.clock = clock;
        Ok(())
    }

    #[must_use]
    pub const fn commits(&self) -> usize {
        self.commits
    }

    /// How many tokens each decode commit accepted, in commit order.
    ///
    /// The distribution `ADR-0005` point 2 requires beside any percentile of inter-token latency.
    /// One entry per decode commit; a prefill chunk contributes none.
    #[must_use]
    pub fn accepted_per_commit(&self) -> &[usize] {
        &self.accepted_per_commit
    }

    #[must_use]
    pub const fn plan_epoch(&self) -> PlanEpoch {
        self.plan_epoch
    }

    #[must_use]
    pub const fn binding_generation(&self) -> BindingGeneration {
        self.binding_generation
    }

    #[must_use]
    pub fn released_pins(&self) -> &[StateReadLeaseId] {
        &self.released_pins
    }

    #[must_use]
    pub const fn outcome(&self) -> Option<&FlowOutcome> {
        self.outcome.as_ref()
    }

    #[must_use]
    pub const fn accounting(&self) -> Option<&AccountingRecord> {
        self.accounting.as_ref()
    }

    #[must_use]
    pub const fn reusable_prefix(&self) -> usize {
        self.reusable_prefix
    }

    #[must_use]
    pub fn cache_outcome(&self) -> CacheOutcome {
        self.cache.lookup(self.accepted.fingerprint())
    }

    /// The store, for a test that needs to interrupt it. Not part of the flow's own contract.
    pub fn store_mut(&mut self) -> &mut S {
        &mut self.store
    }

    /// The journal, for the same reason.
    pub fn journal_mut(&mut self) -> &mut SubmissionJournal {
        &mut self.journal
    }

    /// Ends the run. Loud about text it would otherwise drop.
    ///
    /// Everything that ends a run goes through `decode_step`, which flushes the detokenizer into
    /// the step's own outbox before calling this. If a caller finds another way to end one while
    /// text is still held, that is output being lost and it is a refusal, not a silent drop.
    fn stop(&mut self, reason: StopReason) -> StepCommitResult<()> {
        let tail = self.detokenizer.finish(reason)?;
        if !tail.is_empty() {
            return Err(StepCommitRefusal::HeldTextWithoutCommit { bytes: tail.len() });
        }
        self.outcome = Some(FlowOutcome::Completed);
        Ok(())
    }

    /// Step 19 over every position this step decides.
    ///
    /// One selection per position, each on that position's own logits, and the loop stops at the
    /// first position where the candidate and the transforms disagree. With nothing verified and no
    /// correction there is still one position to decide: a proposal is an optimization, and what
    /// chapter 21 says produces a token is the transform pipeline.
    ///
    /// How many positions the step decides is the accepted prefix plus the correction, if the
    /// target gave one — the correction names the position right after the prefix, which is the
    /// position the flow would otherwise have paid another target forward pass for in the next
    /// step. Where the candidate for a position comes from changes nothing about what is committed
    /// there: it is the token the transforms selected on that position's logits, and no other.
    ///
    /// The two checks after `apply` read the numbers the transforms left behind rather than the
    /// fact that they were called. A step that only recorded itself could answer neither.
    fn sample_positions(
        &mut self,
        request: RequestId,
        position: u64,
        verified: &[u32],
        correction: Option<u32>,
        context: &PreparedStepContext,
    ) -> StepCommitResult<Vec<u32>> {
        // **The rows of the step before go back to the backend rather than being dropped.**
        //
        // This is where a sampling record dies: it is kept for the length of one step so a caller
        // can read what step 19 did, and the step after it takes its place. The vector inside it is
        // a whole vocabulary — 970 KiB on `qwen38-27b` — and the layer that produced it keeps a
        // bounded pool of such buffers, so handing it back here is the difference between a step
        // that reuses a warm allocation and one that takes a fresh zero-filled page range from the
        // allocator. See [`crate::stub::FlowBackend::recycle_row`].
        //
        // **It happens before this step asks for anything**, which is what makes it useful: the
        // backend has the buffer in hand before the next `logits` call, and in a concurrent driver
        // every seat of a batch gives its row back before the next batch is dispatched.
        while let Some(record) = self.sampling.pop() {
            self.backend
                .recycle_row(record.into_transformed().into_values());
        }
        let mut selected: Vec<u32> = Vec::new();
        // The continuation each position follows: everything committed into the generation, then
        // everything this step has already decided. It is grown in step with `selected`, so the
        // sequence the backend is handed and the sequence the transforms see are the same list
        // built once rather than two lists that agree today.
        let mut continuation: Vec<u32> = self.generated.clone();
        let rounds = verified
            .len()
            .saturating_add(usize::from(correction.is_some()))
            .max(1);
        for offset in 0..rounds {
            let at = position.saturating_add(offset as u64);
            let mut logits = self.backend.logits(request, at, &continuation, context)?;
            let input = SelectionInput::new(
                request,
                at,
                self.accepted.tokens(),
                &self.generated,
                &selected,
            );
            let selection = self.transforms.apply(input, &mut logits)?;
            let token = selection.token();
            // A token outside the vector is refused by `of_token`; a token every stage suppressed
            // is refused here. Negative infinity is how suppression is spelled, and selecting one
            // anyway would publish the answer the request's own constraints ruled out.
            if logits.suppresses(token)? {
                return Err(StepCommitRefusal::SuppressedTokenSelected { token });
            }
            self.sampling
                .push(SamplingRecord::new(at, logits, selection));
            selected.push(token);
            continuation.push(token);
            // The candidate for this position: the accepted prefix's token where there is one, and
            // past the prefix the target's own correction. Exactly one of the two can be here,
            // because `rounds` is the prefix plus at most that one correction.
            let candidate = match verified.get(offset) {
                Some(token) => Some(*token),
                None => correction,
            };
            if candidate != Some(token) {
                // The candidate and the transforms disagree at this position. The transforms are
                // the authority, so their token stands and the rest of the proposal is dropped
                // rather than committed without having been selected. Resampling the remainder of
                // a rejected draft is speculation's own business and belongs to `TF-P02-021`.
                break;
            }
        }
        Ok(selected)
    }

    /// Whether the request's wall-clock budget is spent, and by how much.
    ///
    /// `None` where the request declared no budget. The clock is a [`ProvisionedClock`], which
    /// always answers, so the two `?` on its readings are total rather than a check that quietly
    /// does not happen — and there is deliberately no fallback to the process clock, here or
    /// anywhere else in this tree.
    fn time_budget_spent(&self) -> Option<(u64, u64)> {
        let budget = self.accepted.parameters().max_time_seconds?;
        let started = self.admitted_at?;
        let now = self.clock.now()?;
        let elapsed = now.seconds().saturating_sub(started.seconds());
        (elapsed >= budget).then_some((elapsed, budget))
    }

    /// Policy, expiry, revocation and the version pin, before a commit.
    ///
    /// Step 3 pins the model, processor and configuration versions so later steps cannot change
    /// them. That is a refusal rather than a comment: the pin is compared with what the backend is
    /// serving now, and a version that moved under the request ends the step rather than answering
    /// with a mixture of two versions.
    fn guard_live(&self) -> StepCommitResult<()> {
        self.authority
            .check(
                &self.clock,
                self.accepted.context().id(),
                AuthorizedOperationKind::StepCommit,
            )
            .map(|_| ())
            .map_err(StepCommitRefusal::Authorization)?;
        self.accepted
            .versions()
            .still_current(self.backend.current_versions())
    }

    fn outbox_for(&mut self, fragments: &[String]) -> StepCommitResult<Option<StepOutboxRecord>> {
        let text: Vec<&String> = fragments.iter().filter(|text| !text.is_empty()).collect();
        if text.is_empty() {
            return Ok(None);
        }
        let first = OutputSequence::new(self.next_sequence)?;
        let fragments = text
            .iter()
            .map(|piece| StepOutputFragment::TokenText(OutputFragment::new(piece)))
            .collect::<Vec<_>>();
        self.next_sequence = self
            .next_sequence
            .checked_add(fragments.len() as u64)
            .ok_or(StepCommitRefusal::SequenceExhausted)?;
        Ok(Some(StepOutboxRecord::new(
            self.accepted.request(),
            first,
            fragments,
        )?))
    }

    /// Mints one token for one attempt, and takes the live check that would spend it.
    ///
    /// Two things happen here and both are chapter 33's.
    ///
    /// The expiry on the request is [`Self::authorization_expiry`] — the admission grant's horizon
    /// clamped by the credential — and not a literal. A credential with a finite expiry could not
    /// previously reach a commit at all, because `tenta-security` refuses a token that would
    /// outlive its credential; and every commit's canonical encoding recorded "never expires",
    /// which is policy grandfathering written into the fingerprint.
    ///
    /// The token's own consuming clauses — secure time, the credential, the published epoch and
    /// policy version, the scopes, that this machine issued this identity, and the token's expiry —
    /// are read at the moment it is spent, **inside** the transaction that spends it. Round 3 took
    /// that check here instead, because nothing in this crate consumed anything and here was the
    /// only place left to take it; since 2026-08-25 every token goes through
    /// [`crate::consumption::AdmissionConsumption::consume`], which is
    /// `tenta_security::OperationStore::consume`, which takes the check itself. Taking it twice
    /// would be two decisions about one token with a window between them, and the rule lives in
    /// [`AuthorizationStateMachine::authorize_consumption`] either way.
    ///
    /// A token minted here and then refused at consumption is dropped un-settled, which records it
    /// in the machine's abandonment ledger — which is where a permission that was issued and never
    /// spent belongs.
    fn issue(
        &mut self,
        operation: AuthorizedOperationKind,
        body: &str,
    ) -> StepCommitResult<AdmissionBinding> {
        let attempt = self.next_attempt;
        self.next_attempt = attempt
            .checked_add(1)
            .ok_or(StepCommitRefusal::SequenceExhausted)?;
        let payload_hash = Self::hash(body, &[self.accepted.request().get(), attempt])?;
        let admission = self
            .authority
            .admit(
                &self.clock,
                AdmissionRequest {
                    context: self.accepted.context().id(),
                    operation,
                    subject: AdmissionSubject::Request {
                        request: self.accepted.request(),
                        tenant: self.accepted.context().tenant(),
                        security_context: self.accepted.context().id(),
                    },
                    attempt: OperationAttemptId::new(attempt).map_err(|_| {
                        StepCommitRefusal::ZeroIdentity {
                            subject: "operation attempt",
                        }
                    })?,
                    idempotency_key: OperationIdempotencyKey::new(payload_hash.clone()),
                    payload_hash,
                    expires_at: self.authorization_expiry,
                },
            )
            .map_err(StepCommitRefusal::Authorization)?;
        Ok(admission)
    }

    /// The durable `SubmissionIntent::Resolving` record of one step, written before the step runs.
    ///
    /// Chapter 22 is explicit about the order: *"only a persisted `Prepared` may move to a
    /// durably recorded `Dispatched`, always before the external backend is called"*, and the
    /// invariant that rests on it is that a crash in `Prepared` with no durable `Dispatched` is the
    /// proof that no authorized call was made. Written after the backend has already been called,
    /// the journal cannot prove that: the attempt would leave no record at all while the device did
    /// run the pass, and a recovery reading the chain would conclude nothing was dispatched.
    ///
    /// So this is a separate call, and [`Self::prefill`] and [`Self::decode_step`] make it before
    /// they open device work. Nothing here depends on what the step will produce — the payload hash
    /// is over the request, the step, the commit identifier and the version being published, all of
    /// which are fixed before the first token is proposed.
    ///
    /// The order inside is chapter 33's and chapter 21.2's: the token, then the durable `Resolving`
    /// record that consumes it, then the resolution and its pins.
    fn prepare_step(&mut self) -> StepCommitResult<PreparedStep> {
        let phase = tenta_device::hot_trace::Span::start();
        self.guard_live()?;
        let request = self.accepted.request();
        let step = StepId::new(self.next_step)?;
        let commit_id = StepCommitId::new(self.next_commit)?;
        let expected = self.state_version;
        let published = StateVersion::from_raw(expected.get().saturating_add(1));
        let lineage_root = self.invariant.lineage_root.clone();
        let error_contract = StateErrorContractId::new(1)?;
        let contract =
            StatePublicationContract::new(self.state, expected, self.writer_epoch, error_contract);

        // The durable `Resolving` record, before anything of the state is resolved. It already
        // carries the attempt key, the payload hash, the plan, the binding generation, the
        // canonical claims and every precondition.
        let payload_hash = Self::hash(
            "request-flow-step",
            &[request.get(), step.get(), commit_id.get(), published.get()],
        )?;
        let claims_root = Self::hash("request-flow-claims", &[request.get(), step.get()])?;
        let key = AttemptKey::seal(
            request,
            step,
            self.accepted.context().tenant(),
            self.accepted.context().id(),
            self.plan_epoch,
            self.binding_generation,
            payload_hash,
            claims_root,
        )?;
        let precondition = self.precondition(expected, &lineage_root, error_contract)?;
        let intent_record =
            SubmissionIntent::record(request, step, self.plan_epoch, vec![contract.clone()])?;
        // The admission is minted **before** the journal write, and the journal write is what
        // consumes it. Chapter 22 puts the consumption at the `Resolving` record: a token minted
        // after the state was resolved and pinned would leave a revocation landing in between with
        // pins already taken under nothing.
        let authorization = self.issue(AuthorizedOperationKind::StepCommit, "request-flow-step")?;
        phase.stop(tenta_device::hot_trace::Point::FlowPrepareHash);
        let phase = tenta_device::hot_trace::Span::start();
        // By value, into the call that writes the `Resolving` record: the token is spent in the
        // authoritative store inside `open`, and what comes back from it is the identity of a
        // permission that no longer exists.
        let intent = self.journal.open(
            key,
            intent_record.clone(),
            vec![precondition.clone()],
            authorization,
            &mut self.consumption,
            &self.clock,
        )?;
        let authorization = self.journal.record(intent)?.admission().clone();

        // Only now is the state resolved, and the allocation journal records the key before the
        // allocator is called so a crash between them is survivable.
        let allocation = AllocationKey::seal(intent, 0, precondition.requirement_hash()?)?;
        self.journal.record_allocation(allocation.clone())?;
        let lease =
            StateReadLeaseId::new(intent.get()).map_err(|_| StepCommitRefusal::ZeroIdentity {
                subject: "state read lease",
            })?;
        self.journal.record_allocated(&allocation, lease)?;
        let snapshot = ResolvedStateSnapshot::seal(&[precondition], vec![(self.state, lease)])?;
        self.journal.publish_prepared(intent, snapshot)?;
        phase.stop(tenta_device::hot_trace::Point::FlowPrepareJournal);
        let phase = tenta_device::hot_trace::Span::start();

        self.store.record_intent(intent_record)?;
        let context = PreparedStepContext::from_prepared_record(self.journal.record(intent)?)?;
        phase.stop(tenta_device::hot_trace::Point::FlowPrepareStore);
        Ok(PreparedStep {
            step,
            commit_id,
            expected,
            published,
            lineage_root,
            error_contract,
            contract,
            intent,
            authorization,
            context,
        })
    }

    /// Resolves a prepared attempt that produced nothing to commit.
    ///
    /// The step ran on the device and ended without a payload — the first token step 19 selected
    /// was a stop with no held text behind it. The attempt is not left non-terminal for that: the
    /// device reported the work back, so its already recorded `Running` state is
    /// resolved and its pins are released on the same `Completion` evidence.
    /// **A step the executor refused with no effect** ([`StepCommitRefusal::ExecutorBusy`]): nothing of it reached the
    /// device's state, so its device work is closed as done and its attempt abandoned on that completion, exactly as a
    /// step that committed nothing; the refusal is answered, and the flow may ask the same step again.
    fn step_had_no_effect<T>(
        &mut self,
        prepared: PreparedStep,
        busy: StepCommitRefusal,
    ) -> StepCommitResult<T> {
        self.close_device_work()?;
        self.abandon_step(prepared)?;
        Err(busy)
    }

    fn abandon_step(&mut self, prepared: PreparedStep) -> StepCommitResult<()> {
        let released = self
            .journal
            .release_pins(prepared.intent, LeaseReleaseEvidence::Completion)?;
        self.released_pins.extend(released);
        Ok(())
    }

    /// The one place a commit is built, and the only path that publishes a state version.
    ///
    /// It adopts the attempt [`Self::prepare_step`] made durable before the backend was called: the
    /// commit, then the release on the strength of a completion.
    fn commit_step(
        &mut self,
        prepared: PreparedStep,
        plan: StepPayloadPlan,
        outbox: Option<StepOutboxRecord>,
    ) -> StepCommitResult<()> {
        let phase = tenta_device::hot_trace::Span::start();
        self.guard_live()?;
        let request = self.accepted.request();
        let PreparedStep {
            step,
            commit_id,
            expected,
            published,
            lineage_root,
            error_contract,
            contract,
            intent,
            authorization,
            context: _,
        } = prepared;

        let (workload, payload, checkpoints) = self.payload_for(&plan, published)?;
        let descriptor = CanonicalResumeDescriptor::seal(request, step, workload, checkpoints)?;
        let publication = self.publication(expected, published, &lineage_root, error_contract)?;
        let lineages = vec![(self.state, lineage_root)];
        let fingerprint = expected_fingerprint(&lineages)?;
        let safe_point = CommittedSafePoint::new(
            request,
            step,
            workload,
            vec![(self.state, published)],
            lineages,
            fingerprint,
            StepPositionAdvance::WorkloadAdvanced,
            address_of(&descriptor)?,
        )?;

        let recovery = StateRecoveryRecord::DurableCheckpoint {
            state: self.state,
            checkpoint: Self::hash("request-flow-checkpoint", &[published.get()])?,
            manifest: Self::hash("request-flow-manifest", &[published.get()])?,
        };
        let draft = StepCommitDraft {
            request,
            step,
            idempotency_key: commit_id,
            expected_previous_commit: self.anchor.clone(),
            plan_epoch: self.plan_epoch,
            durability: self.durability,
            authorization,
            safe_point,
            payload,
            expected_state_publications: vec![contract],
            state_publications: vec![publication],
            state_recovery: vec![recovery],
            output: outbox,
        };
        phase.stop(tenta_device::hot_trace::Point::FlowCommitBuild);
        let phase = tenta_device::hot_trace::Span::start();
        let receipt = self
            .coordinator
            .commit(&mut self.store, draft, descriptor)?;
        phase.stop(tenta_device::hot_trace::Point::FlowCommitCoordinator);
        let phase = tenta_device::hot_trace::Span::start();

        // The attempt reached a terminal answer, so its pins may go — on that evidence and on no
        // other. A timeout or an ambiguous answer would leave them exactly where they are.
        let released = self
            .journal
            .release_pins(intent, LeaseReleaseEvidence::Completion)?;
        self.released_pins.extend(released);
        // The commit is in the store and the attempt has its tombstones, so the attempts before it go.
        self.journal.collect_settled()?;
        phase.stop(tenta_device::hot_trace::Point::FlowCommitRelease);
        let phase = tenta_device::hot_trace::Span::start();

        self.anchor = receipt.anchor().clone();
        self.state_version = published;
        self.next_step += 1;
        self.next_commit += 1;
        self.commits += 1;
        // One entry per decode commit, recorded where the commit lands rather than where a step
        // returns: a step that returns zero because its only content was the held-back suffix still
        // committed a token, and a step that abandoned its attempt committed nothing at all.
        if let StepPayloadPlan::Decode { tokens } = &plan {
            self.accepted_per_commit.push(tokens.len());
        }
        phase.stop(tenta_device::hot_trace::Point::FlowCommitCounters);
        Ok(())
    }

    fn precondition(
        &self,
        version: StateVersion,
        lineage_root: &NumericalLineageRoot,
        error_contract: StateErrorContractId,
    ) -> StepCommitResult<StatePrecondition> {
        Ok(StatePrecondition::new(
            self.state,
            version,
            self.writer_epoch,
            Self::hash("request-flow-anchor", &[self.state.get(), version.get()])?,
            Self::hash(
                "request-flow-fingerprint",
                &[self.state.get(), version.get()],
            )?,
            lineage_root.clone(),
            error_contract,
            self.invariant.encoding_map.clone(),
            RepresentationGeneration::initial(),
            self.invariant.replica_set.clone(),
        ))
    }

    fn publication(
        &self,
        expected: StateVersion,
        published: StateVersion,
        lineage_root: &NumericalLineageRoot,
        error_contract: StateErrorContractId,
    ) -> StepCommitResult<CommittedStatePublication> {
        Ok(CommittedStatePublication::new(
            self.state,
            expected,
            published,
            self.writer_epoch,
            lineage_root.clone(),
            error_contract,
            self.invariant.encoding_map.clone(),
            RepresentationGeneration::initial(),
            self.invariant.replica_set.clone(),
            None,
        ))
    }

    fn payload_for(
        &self,
        plan: &StepPayloadPlan,
        version: StateVersion,
    ) -> StepCommitResult<(
        StatefulWorkloadKind,
        StepCommitPayload,
        ResumeCheckpointPayload,
    )> {
        let point = |label: &str, kind: CheckpointKind| -> StepCommitResult<Checkpoint> {
            Ok(Checkpoint::new(
                kind,
                Self::hash(label, &[self.state.get(), version.get()])?,
            ))
        };
        match plan {
            StepPayloadPlan::PrefillChunk { range } => {
                let preprocessing = point("flow-preprocessing", CheckpointKind::Preprocessing)?;
                let position = point("flow-position", CheckpointKind::Position)?;
                Ok((
                    StatefulWorkloadKind::PrefillChunk,
                    StepCommitPayload::PrefillChunk(PrefillChunkPayload::new(
                        *range,
                        preprocessing.clone(),
                        position.clone(),
                    )?),
                    ResumeCheckpointPayload::PrefillChunk {
                        committed_range: *range,
                        preprocessing,
                        position,
                    },
                ))
            }
            StepPayloadPlan::Decode { tokens } => {
                let rng = point("flow-rng", CheckpointKind::Rng)?;
                let sampler = point("flow-sampler", CheckpointKind::Sampler)?;
                let constraints = point("flow-constraints", CheckpointKind::Constraint)?;
                let speculation = point("flow-speculation", CheckpointKind::Speculation)?;
                let detokenizer = point("flow-detokenizer", CheckpointKind::Detokenizer)?;
                let ids = tokens
                    .iter()
                    .map(|token| crate::identity::TokenId::new(*token))
                    .collect::<Vec<_>>();
                Ok((
                    StatefulWorkloadKind::Decode,
                    StepCommitPayload::Decode(DecodeStepPayload::new(
                        ids,
                        rng.clone(),
                        sampler.clone(),
                        constraints.clone(),
                        speculation.clone(),
                        detokenizer.clone(),
                    )?),
                    ResumeCheckpointPayload::Decode {
                        rng,
                        sampler,
                        constraints,
                        speculation,
                        detokenizer,
                    },
                ))
            }
            StepPayloadPlan::Flush => {
                let detokenizer = point("flow-detokenizer", CheckpointKind::Detokenizer)?;
                Ok((
                    StatefulWorkloadKind::Flush,
                    StepCommitPayload::Flush(crate::FlushStepPayload::new(detokenizer.clone())?),
                    ResumeCheckpointPayload::Flush { detokenizer },
                ))
            }
        }
    }

    fn hash(label: &str, values: &[u64]) -> StepCommitResult<ContentHash> {
        flow_hash(label, values)
    }

    /// The invariants this flow took at its open, beside the values a step would compute; for
    /// the test that pins them as the same.
    #[cfg(test)]
    pub(crate) fn invariants_against_recomputation(
        &self,
    ) -> StepCommitResult<[(ContentHash, ContentHash); 3]> {
        Ok([
            (
                self.invariant.encoding_map.clone(),
                Self::hash("request-flow-encoding-map", &[self.state.get()])?,
            ),
            (
                self.invariant.replica_set.clone(),
                Self::hash("request-flow-replica-set", &[self.state.get()])?,
            ),
            (
                self.invariant.lineage_root.hash().clone(),
                NumericalLineage::exact().root()?.hash().clone(),
            ),
        ])
    }
}

/// Carries an executor refusal across the crate boundary as its own sentence.
fn executor_refusal(refusal: tenta_executor::error::ExecutorRefusal) -> StepCommitRefusal {
    StepCommitRefusal::Executor {
        refusal: refusal.to_string(),
    }
}

/// **The parts of every step's precondition and publication that no step changes** (TF-P02-123).
///
/// The encoding map and the replica set are digests of the flow's one state identity, and the
/// lineage root is the exact lineage's: each was recomputed, from the same inputs, two or three
/// times a step. They are taken once at [`RequestFlow::open`] and cloned into each record, so every
/// record carries the same bytes it carried before; `flow_invariants_are_what_each_step_computed`
/// pins them against the recomputation.
#[derive(Clone, Debug)]
struct FlowInvariants {
    encoding_map: ContentHash,
    replica_set: ContentHash,
    lineage_root: NumericalLineageRoot,
}

impl FlowInvariants {
    fn of(state: StateId) -> StepCommitResult<Self> {
        Ok(Self {
            encoding_map: flow_hash("request-flow-encoding-map", &[state.get()])?,
            replica_set: flow_hash("request-flow-replica-set", &[state.get()])?,
            lineage_root: NumericalLineage::exact().root()?,
        })
    }
}

/// [`RequestFlow::hash`], for a value taken before there is a flow.
fn flow_hash(label: &str, values: &[u64]) -> StepCommitResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer.text(label);
    writer.list(values.len());
    for value in values {
        writer.u64(*value);
    }
    writer.hash(schema("request-flow", 1)?)
}

/// What a step is about to commit. Not public: the flow decides, not a caller.
#[derive(Clone, Debug)]
enum StepPayloadPlan {
    PrefillChunk {
        range: StateRange,
    },
    Decode {
        tokens: Vec<u32>,
    },
    /// A request's last commit, carrying only the text its stream still held (owner decision of 2026-11-20).
    Flush,
}

/// One step's durable attempt, between the journal write and the commit that adopts it.
///
/// Every field is fixed before the backend is called, which is the point: none of them is a
/// function of what the step produces. Holding them here rather than recomputing them at the commit
/// is what makes the commit the *same* attempt the journal already recorded, rather than a second
/// one that happens to agree.
#[derive(Debug)]
struct PreparedStep {
    step: StepId,
    commit_id: StepCommitId,
    expected: StateVersion,
    published: StateVersion,
    lineage_root: NumericalLineageRoot,
    error_contract: StateErrorContractId,
    contract: StatePublicationContract,
    intent: tenta_executor::identity::SubmissionIntentId,
    /// The identity of the token this attempt spent. The token itself was consumed in the
    /// authoritative store at the `Resolving` record and does not exist any more.
    authorization: ConsumedAdmission,
    context: PreparedStepContext,
}

/// **Where the chunk that starts at `from` ends**: `chunk` positions on, or the next multiple of
/// `chunk` when `from` is not on the pinned grid (a hit attached at a narrower snapshot grid), and
/// never past `total`. From a multiple of `chunk` this is `from + chunk`, so every cut of a run
/// that starts on the grid is what it always was, and a run that starts off it rejoins the grid at
/// its first chunk: the cuts of a prompt stay a function of the prompt.
#[must_use]
pub(crate) fn chunk_end(from: usize, chunk: usize, total: usize) -> usize {
    (from - from % chunk + chunk).min(total)
}

/// **The flow's pinned cuts beside the grid**: the end cut ([`FlowSetup::prefill_end_cut`]) and the tail cut
/// ([`FlowSetup::prefill_tail_cut`]); an `Option<usize>` is an end cut alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FlowCuts {
    pub(crate) end: Option<usize>,
    pub(crate) tail: Option<usize>,
}

impl From<Option<usize>> for FlowCuts {
    fn from(end: Option<usize>) -> Self {
        Self { end, tail: None }
    }
}

/// **[`chunk_end`] with the flow's cuts** ([`FlowCuts`]): the chunk ends at a cut that lies strictly inside it; a
/// chunk starting at or past the tail cut, short of the grid point the tail cut replaces, runs across that point to the
/// prompt's end (never past one chunk); otherwise the pinned grid's end. So every cut of a prompt is an absolute
/// position: a multiple of `chunk`, a cut, or the prompt's end, and two runs of one prompt from different starts cut
/// alike wherever both write.
#[must_use]
pub(crate) fn chunk_end_cut(
    from: usize,
    chunk: usize,
    total: usize,
    cuts: impl Into<FlowCuts>,
) -> usize {
    let FlowCuts { end, tail } = cuts.into();
    let to = chunk_end(from, chunk, total);
    if let Some(cut) = [end, tail]
        .into_iter()
        .flatten()
        .find(|cut| from < *cut && *cut < to)
    {
        return cut;
    }
    match tail {
        Some(cut) if from >= cut && to == cut - cut % chunk + chunk && total - from <= chunk => {
            total
        }
        _ => to,
    }
}

/// How many chunks cut `[from, total)` at the pinned grid and the flow's cuts.
#[must_use]
pub(crate) fn chunks_between_cut(
    from: usize,
    total: usize,
    chunk: usize,
    cuts: impl Into<FlowCuts>,
) -> usize {
    let cuts = cuts.into();
    let (mut at, mut chunks) = (from, 0);
    while at < total {
        at = chunk_end_cut(at, chunk, total, cuts);
        chunks += 1;
    }
    chunks
}

/// Where a run that started at `from` stands after `chunks` chunks, cut as the flow cuts them.
#[must_use]
pub(crate) fn position_after_chunks(
    from: usize,
    chunks: usize,
    chunk: usize,
    total: usize,
    cuts: impl Into<FlowCuts>,
) -> usize {
    let cut = cuts.into();
    let mut at = from.min(total);
    for _ in 0..chunks {
        if at >= total {
            break;
        }
        at = chunk_end_cut(at, chunk, total, cut);
    }
    at
}

/// How many chunks cut `[from, total)` at the pinned grid (the tests' count of the grid alone).
#[cfg(test)]
#[must_use]
pub(crate) fn chunks_between(from: usize, total: usize, chunk: usize) -> usize {
    if from >= total {
        return 0;
    }
    let first = chunk_end(from, chunk, total);
    1 + (total - first).div_ceil(chunk)
}

#[cfg(test)]
mod chunk_cut_tests {
    use super::{
        chunk_end, chunk_end_cut, chunks_between, chunks_between_cut, position_after_chunks,
    };

    /// **Every cut of a prompt is an absolute position, whatever the run's start and with the end cut** (the design
    /// of denser snapshots, 2026-11-20: a request that attached at a snapshot point off the chunk grid, and a
    /// prompt whose last chunk is cut at its last snapshot-grid point): over every chunk, snapshot grid, prompt
    /// length, start on the snapshot grid and cut on it, each chunk ends on a multiple of the chunk, at the cut or
    /// at the prompt's end; the cut is a chunk's end exactly when it lies inside the run and off the chunk grid;
    /// the counted chunks are the chunks cut; a resumed flow stands where its committed chunks ended; and two
    /// prompts sharing a prefix, started at different points of it, cut alike wherever both write.
    ///
    /// **Mutations.** Cut relative to the run's start (`from + chunk`); count no chunk for the cut; resume by
    /// whole chunks.
    #[test]
    fn every_cut_is_an_absolute_position_whatever_the_start_and_the_end_cut() {
        for chunk in [32_usize, 64, 128] {
            let grid = 16;
            for total in (chunk + 1)..(3 * chunk + 20) {
                for start in (0..total).step_by(grid) {
                    for cut in std::iter::once(None).chain((grid..total).step_by(grid).map(Some)) {
                        let mut ends = Vec::new();
                        let mut from = start;
                        while from < total {
                            let to = chunk_end_cut(from, chunk, total, cut);
                            assert!(to > from && to <= total);
                            assert!(
                                to.is_multiple_of(chunk) || Some(to) == cut || to == total,
                                "chunk {chunk} total {total} start {start} cut {cut:?}: a chunk ends at {to}"
                            );
                            ends.push(to);
                            from = to;
                        }
                        let cut_made = cut.is_some_and(|cut| {
                            start < cut && cut < total && !cut.is_multiple_of(chunk)
                        });
                        assert_eq!(
                            cut.is_some_and(|cut| cut_made && ends.contains(&cut)),
                            cut_made
                        );
                        assert_eq!(chunks_between_cut(start, total, chunk, cut), ends.len());
                        for (ran, end) in ends.iter().enumerate() {
                            assert_eq!(
                                position_after_chunks(start, ran + 1, chunk, total, cut),
                                *end
                            );
                        }
                        // the same prompt from position zero cuts at every one of these ends past the start
                        let mut whole = Vec::new();
                        let mut from = 0;
                        while from < total {
                            from = chunk_end_cut(from, chunk, total, cut);
                            whole.push(from);
                        }
                        let shared: Vec<usize> =
                            whole.into_iter().filter(|end| *end > start).collect();
                        assert_eq!(shared, ends, "two starts of one prompt cut differently");
                    }
                }
            }
        }
        // no cut: the pinned grid's cuts exactly
        assert_eq!(chunk_end_cut(0, 16, 100, None), chunk_end(0, 16, 100));
        assert_eq!(
            chunks_between_cut(12, 100, 16, None),
            chunks_between(12, 100, 16)
        );
    }

    /// **A tail cut ends the chunk it lies in, and the chunk from it runs across the grid point it replaces to the
    /// prompt's end, whatever the run's start** (ADR-0055 amendment of 2026-12-15): over every prompt whose last chunk
    /// is short, the tail cut at the middle of its last two chunks on a quarter-chunk grid, and every start on that
    /// grid, each chunk ends at the cut, on the chunk grid or at the prompt's end; the grid point the cut replaces is a
    /// chunk end only for a run that starts there; no chunk passes one chunk; the counts and the resume points are the
    /// chunks cut; and two starts of one prompt cut alike wherever both write.
    ///
    /// **Mutations.** Stop the tail's chunk at the grid point: the replaced point is an end from position zero. Count
    /// the chunks by the grid alone: the count is one short or long.
    #[test]
    fn a_tail_cut_replaces_the_grid_point_between_the_last_two_chunks() {
        use super::FlowCuts;
        for chunk in [32_usize, 64, 128] {
            let grid = chunk / 4;
            for total in (chunk + 1)..(3 * chunk) {
                let short = total % chunk;
                if short == 0 || short >= grid {
                    continue;
                }
                let from_tail = total - short - chunk;
                let cut = from_tail + (chunk + short) / 2 / grid * grid;
                let replaced = total - short;
                let cuts = FlowCuts {
                    end: None,
                    tail: Some(cut),
                };
                let run = |start: usize| {
                    let mut ends = Vec::new();
                    let mut from = start;
                    while from < total {
                        let to = chunk_end_cut(from, chunk, total, cuts);
                        assert!(
                            to > from && to - from <= chunk,
                            "{chunk} {total} {start}: {from}..{to}"
                        );
                        assert!(to.is_multiple_of(chunk) || to == cut || to == total);
                        ends.push(to);
                        from = to;
                    }
                    ends
                };
                let whole = run(0);
                assert!(
                    whole.contains(&cut) && !whole.contains(&replaced),
                    "{whole:?}"
                );
                for start in (0..total).step_by(grid) {
                    let ends = run(start);
                    assert_eq!(chunks_between_cut(start, total, chunk, cuts), ends.len());
                    for (ran, end) in ends.iter().enumerate() {
                        assert_eq!(
                            position_after_chunks(start, ran + 1, chunk, total, cuts),
                            *end
                        );
                    }
                    let shared: Vec<usize> =
                        whole.iter().copied().filter(|end| *end > start).collect();
                    if start != replaced {
                        assert_eq!(shared, ends, "{chunk} {total}: two starts cut differently");
                    }
                }
            }
        }
    }

    #[test]
    fn a_run_on_the_grid_cuts_where_it_always_did() {
        assert_eq!(chunk_end(0, 16, 100), 16);
        assert_eq!(chunk_end(32, 16, 100), 48);
        assert_eq!(chunk_end(96, 16, 100), 100);
        assert_eq!(chunks_between(0, 100, 16), 7);
    }

    /// **From position zero no image pad is ever a chunk alone** (TF-P02-136, ADR-0065): a backend
    /// runs a one-token prompt chunk as a step and refuses image rows there, so a chunk holding an
    /// image pad must have at least two tokens. Cut from zero on any grid of two or more, every
    /// chunk but the last is a whole grid unit, so the only chunk that can hold one token is the
    /// prompt's last; a prompt the template wrote as `<|vision_start|>` pads `<|vision_end|>`
    /// (and the entry refuses one that ends on a pad) ends on no pad. Every prompt shape of a
    /// prefix, one pad run and a suffix is cut here on every grid from 2 to 40.
    ///
    /// **Mutation.** Let `chunk_end` cut a chunk of one ahead of the grid (`from + 1` where `from`
    /// is one short of a unit): a pad lands alone and this fails.
    #[test]
    fn from_zero_no_image_pad_is_a_chunk_alone() {
        const PAD: u32 = 7;
        const OTHER: u32 = 1;
        for chunk in 2..=40_usize {
            for before in 0..=chunk + 1 {
                for pads in 1..=2 * chunk + 1 {
                    for after in 0..=chunk {
                        // text, `<|vision_start|>`, the pads, `<|vision_end|>`, text
                        let mut prompt = vec![OTHER; before + 1];
                        prompt.extend(std::iter::repeat_n(PAD, pads));
                        prompt.extend(std::iter::repeat_n(OTHER, after + 1));
                        let total = prompt.len();
                        let mut from = 0;
                        while from < total {
                            let to = chunk_end(from, chunk, total);
                            assert!(
                                to - from >= 2 || prompt[from] != PAD,
                                "chunk {chunk}: a pad alone at {from} of {total}"
                            );
                            assert!(to - from == chunk || to == total);
                            from = to;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_run_off_the_grid_rejoins_it_at_its_first_chunk() {
        assert_eq!(chunk_end(12, 16, 100), 16);
        assert_eq!(chunk_end(12, 16, 14), 14);
        assert_eq!(chunks_between(12, 100, 16), 7);
        assert_eq!(chunks_between(100, 100, 16), 0);
    }
}
