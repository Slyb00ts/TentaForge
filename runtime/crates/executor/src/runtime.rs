// =============================================================================
// File: runtime.rs
// Description: The executor itself: the submission port, the administrative handle, and the state
//              both of them speak to. The hot path and the device-wide operations are two handles,
//              not two methods on one.
// Example: let (port, admin) = ExecutionRuntime::open(PlanEpoch::initial());
// =============================================================================

use crate::backend::{DispatchRequest, ExecutionBackend};
use crate::cancellation::{CancellationToken, DispatchClaim};
use crate::error::{ExecutorRefusal, ExecutorResult};
use crate::event::{
    BackendError, BackendErrorKind, BackendOutcome, EventOutcome, ExecutionEvent, ExecutionFailure,
    RuntimeEvent,
};
use crate::identity::{StateReadLeaseId, SubmissionIntentId};
use crate::lease::{ResourceLease, StateReadLease, StateReadLedger};
use crate::mutation::CommittedSafePointRef;
use crate::operation::BackendOperation;
use crate::site::{EdgeClass, ExecutionSite, MaterializedEdge};
use crate::ticket::ExecutionTicket;
use crate::visibility::FenceSide;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};
use tenta_core_types::{DeviceId, MemorySpaceId, PlanEpoch, RequestId};
use tenta_memory::{
    BufferId, BufferLeaseId, EventId, LeaseLedger, MemoryRefusal, RepresentationId, ResourceId,
};
use tenta_plan::ExecutionPlan;
use tenta_telemetry::TraceStage;

/// One thing the executor did, in the order it did it.
///
/// The log exists because "the buffer was never freed before completion" is a statement about an
/// order, and an order cannot be checked by looking at a final state. It is diagnostic: it is
/// reachable from [`Administration`] and from nothing on the submission path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExecutionEffect {
    EventOpened {
        event: EventId,
    },
    /// The executor stopped holding the work back. A backend receives it after this point and
    /// never before it.
    ReleasedForDispatch {
        intent: SubmissionIntentId,
        event: EventId,
    },
    EventSettled {
        event: EventId,
        outcome: EventOutcome,
    },
    BufferReleased {
        buffer: BufferId,
    },
    RepresentationInvalidated {
        representation: RepresentationId,
    },
}

impl fmt::Display for ExecutionEffect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EventOpened { event } => write!(formatter, "opened {event}"),
            Self::ReleasedForDispatch { intent, event } => {
                write!(formatter, "released {intent} for dispatch on {event}")
            }
            Self::EventSettled { event, outcome } => {
                write!(formatter, "settled {event} as {outcome}")
            }
            Self::BufferReleased { buffer } => write!(formatter, "released {buffer}"),
            Self::RepresentationInvalidated { representation } => {
                write!(formatter, "invalidated {representation}")
            }
        }
    }
}

struct TicketRecord {
    request: RequestId,
    stage: TraceStage,
    device: Option<DeviceId>,
    buffer_leases: Vec<(BufferLeaseId, BufferId)>,
    state_leases: Vec<StateReadLeaseId>,
    cancellation: CancellationToken,
}

struct PendingWork {
    intent: SubmissionIntentId,
    completion: EventId,
    epoch: PlanEpoch,
    operation: BackendOperation,
    device: DeviceId,
    outstanding: BTreeSet<EventId>,
    cancellation: CancellationToken,
}

/// One fence the executor worked out: which backend emits it, on which edge, on which side.
type FencePlan = Vec<(Arc<dyn ExecutionBackend>, MaterializedEdge, FenceSide)>;

/// Work the executor has stopped holding back, with the fences its edges cost.
struct ReadyWork {
    inner: Arc<RuntimeInner>,
    backend: Arc<dyn ExecutionBackend>,
    request: DispatchRequest,
    fences: FencePlan,
}

struct RuntimeState {
    published_epoch: PlanEpoch,
    ledger: LeaseLedger,
    state_leases: StateReadLedger,
    backends: BTreeMap<DeviceId, Arc<dyn ExecutionBackend>>,
    sites: BTreeMap<ExecutionSite, DeviceId>,
    queues: BTreeMap<DeviceId, u32>,
    in_flight: BTreeMap<DeviceId, u32>,
    events: BTreeMap<EventId, Arc<RuntimeEvent>>,
    event_site: BTreeMap<EventId, ExecutionSite>,
    tickets: BTreeMap<SubmissionIntentId, TicketRecord>,
    by_completion: BTreeMap<EventId, SubmissionIntentId>,
    pending: Vec<PendingWork>,
    edges: Vec<MaterializedEdge>,
    producers: BTreeMap<EventId, BTreeSet<EventId>>,
    effects: Vec<ExecutionEffect>,
    failures: BTreeMap<RequestId, Vec<ExecutionFailure>>,
    deferred: BTreeMap<BufferId, Vec<EventId>>,
    next_intent: u64,
}

impl RuntimeState {
    fn new(published_epoch: PlanEpoch) -> Self {
        Self {
            published_epoch,
            ledger: LeaseLedger::new(),
            state_leases: StateReadLedger::default(),
            backends: BTreeMap::new(),
            sites: BTreeMap::new(),
            queues: BTreeMap::new(),
            in_flight: BTreeMap::new(),
            events: BTreeMap::new(),
            event_site: BTreeMap::new(),
            tickets: BTreeMap::new(),
            by_completion: BTreeMap::new(),
            pending: Vec::new(),
            edges: Vec::new(),
            producers: BTreeMap::new(),
            effects: Vec::new(),
            failures: BTreeMap::new(),
            deferred: BTreeMap::new(),
            next_intent: 0,
        }
    }

    fn backend(&self, device: DeviceId) -> ExecutorResult<Arc<dyn ExecutionBackend>> {
        self.backends
            .get(&device)
            .cloned()
            .ok_or(ExecutorRefusal::BackendNotRegistered { device })
    }

    /// Which backend serves a site.
    ///
    /// Every site has one, including a transport and the host: a site nothing executes is a site
    /// whose work would be admitted, leased and then have nowhere to go, and the ticket would name
    /// a completion nobody could ever signal.
    fn device_of(&self, site: ExecutionSite) -> ExecutorResult<DeviceId> {
        self.sites
            .get(&site)
            .copied()
            .ok_or(ExecutorRefusal::SiteNotRegistered { site })
    }

    fn event(&self, event: EventId) -> ExecutorResult<Arc<RuntimeEvent>> {
        self.events
            .get(&event)
            .cloned()
            .ok_or(ExecutorRefusal::DependencyOnUnknownEvent { event })
    }

    /// Whether `target` is already reachable from `from` by following producer edges. A dependency
    /// closing such a path would be an ordering with no order in it.
    fn reaches(&self, from: EventId, target: EventId) -> bool {
        let mut seen = BTreeSet::new();
        let mut frontier = vec![from];
        while let Some(node) = frontier.pop() {
            if node == target {
                return true;
            }
            if !seen.insert(node) {
                continue;
            }
            if let Some(producers) = self.producers.get(&node) {
                frontier.extend(producers.iter().copied());
            }
        }
        false
    }
}

pub(crate) struct RuntimeInner {
    state: Mutex<RuntimeState>,
}

impl RuntimeInner {
    fn lock(&self) -> ExecutorResult<MutexGuard<'_, RuntimeState>> {
        self.state
            .lock()
            .map_err(|_| ExecutorRefusal::StatePoisoned)
    }
}

/// The executor.
///
/// It is opened once and hands back two handles that share it. The split is the point: a caller
/// holding the submission port cannot reach device-wide synchronization, cannot publish a plan
/// epoch and cannot invalidate a representation, because those methods are not on it and no
/// accessor leads from one handle to the other.
pub struct ExecutionRuntime;

impl ExecutionRuntime {
    /// Opens an executor at a published plan epoch.
    #[must_use]
    pub fn open(published_epoch: PlanEpoch) -> (SubmissionPort, Administration) {
        let inner = Arc::new(RuntimeInner {
            state: Mutex::new(RuntimeState::new(published_epoch)),
        });
        (
            SubmissionPort {
                inner: Arc::clone(&inner),
            },
            Administration { inner },
        )
    }
}

/// The one value that can settle an event.
///
/// It is neither `Copy` nor `Clone` and completing consumes it, so a completion cannot be signalled
/// twice; and it is handed to exactly one backend with exactly one dispatch, so it cannot be
/// signalled by somebody who does not own the work.
pub struct CompletionSignal {
    inner: Arc<RuntimeInner>,
    event: EventId,
}

impl fmt::Debug for CompletionSignal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "CompletionSignal({})", self.event)
    }
}

impl CompletionSignal {
    /// The event this signal settles.
    #[must_use]
    pub const fn event(&self) -> EventId {
        self.event
    }

    /// Settles the event, once.
    pub fn complete(self, outcome: BackendOutcome) -> ExecutorResult<()> {
        let inner = Arc::clone(&self.inner);
        let event = self.event;
        let (settled, ready) = {
            let mut state = inner.lock()?;
            let mut settled = Vec::new();
            settle(&mut state, event, Some(outcome), &mut settled)?;
            let ready = drain_ready(&mut state, &inner, &mut settled)?;
            (settled, ready)
        };
        finish_batch(&inner, settled, ready)
    }
}

/// The hot path.
///
/// Every method that creates work returns an [`ExecutionTicket`], and every ticket names a
/// completion event. There is no operation here without one, and there is no device-wide
/// synchronization here at all.
#[derive(Clone)]
pub struct SubmissionPort {
    inner: Arc<RuntimeInner>,
}

impl SubmissionPort {
    /// Submits one operation against the published plan.
    ///
    /// The published epoch comes from the executor, not from the caller. A guard reading an epoch
    /// its caller supplied would be answering the question with the question.
    pub fn submit(
        &self,
        plan: &ExecutionPlan,
        operation: BackendOperation,
    ) -> ExecutorResult<ExecutionTicket> {
        let (ticket, settled, ready) = {
            let mut state = self.inner.lock()?;
            let published = state.published_epoch;
            plan.executable(published)?;
            let mut settled = Vec::new();
            let ticket = admit(&mut state, published, operation)?;
            let ready = drain_ready(&mut state, &self.inner, &mut settled)?;
            (ticket, settled, ready)
        };
        finish_batch(&self.inner, settled, ready)?;
        Ok(ticket)
    }

    /// Asks for a resource to go away, and hands back the ticket that says when it did.
    ///
    /// Release is an operation like any other and so it has an event. If a lease still holds the
    /// buffer the release is deferred and the event settles when the last lease goes — exactly
    /// once, however many completions raced to be the one that freed it.
    pub fn release_resource(
        &self,
        buffer: BufferId,
        request: RequestId,
    ) -> ExecutorResult<ExecutionTicket> {
        let (ticket, settled, ready) = {
            let mut state = self.inner.lock()?;
            // Asked before an event exists: a release of a buffer this executor never knew is a
            // refusal, and it must not leave behind an event nothing will ever signal.
            state.ledger.buffer_charge(buffer)?;
            let intent = next_intent(&mut state)?;
            let event = open_event(&mut state)?;
            // A release is irrevocable from here: the resource is given up now, or as soon as the
            // last lease on it goes, and no cancellation gives it back.
            let cancellation = CancellationToken::irrevocable();
            state.tickets.insert(
                intent,
                TicketRecord {
                    request,
                    stage: TraceStage::ResourceRelease,
                    device: None,
                    buffer_leases: Vec::new(),
                    state_leases: Vec::new(),
                    cancellation: cancellation.clone(),
                },
            );
            state.by_completion.insert(event, intent);
            let mut settled = Vec::new();
            match state.ledger.release_buffer(buffer) {
                Ok(()) => {
                    state
                        .effects
                        .push(ExecutionEffect::BufferReleased { buffer });
                    settle(&mut state, event, None, &mut settled)?;
                }
                Err(MemoryRefusal::ReleaseBlockedByLease { .. }) => {
                    state.deferred.entry(buffer).or_default().push(event);
                }
                Err(other) => {
                    // Unwind rather than leave a pending event behind: a later lease could be
                    // taken against it and would wait for a completion that is never coming.
                    state.ledger.abandon_event(event)?;
                    state.tickets.remove(&intent);
                    state.by_completion.remove(&event);
                    return Err(ExecutorRefusal::Memory(other));
                }
            }
            let ready = drain_ready(&mut state, &self.inner, &mut settled)?;
            let ticket =
                ExecutionTicket::issue(intent, event, Vec::new(), Vec::new(), cancellation);
            (ticket, settled, ready)
        };
        finish_batch(&self.inner, settled, ready)?;
        Ok(ticket)
    }

    /// The event of an identifier, so a caller can wait on it or hang a callback off it.
    pub fn event(&self, event: EventId) -> ExecutorResult<Arc<dyn ExecutionEvent>> {
        let state = self.inner.lock()?;
        Ok(state.event(event)?)
    }

    /// Every asynchronous failure attributed to this request.
    ///
    /// This is the request half of "an asynchronous error is attributed to an event and propagated
    /// to the request". There is no path in this crate on which a failure reaches an event and not
    /// this list.
    pub fn request_failures(&self, request: RequestId) -> ExecutorResult<Vec<ExecutionFailure>> {
        let state = self.inner.lock()?;
        Ok(state.failures.get(&request).cloned().unwrap_or_default())
    }
}

/// The administrative and diagnostic handle.
///
/// Everything here is off the hot path by construction: registration, epoch publication,
/// representation invalidation, device-wide synchronization and the effect log.
#[derive(Clone)]
pub struct Administration {
    inner: Arc<RuntimeInner>,
}

impl Administration {
    /// Registers a backend, refusing one built against another contract version and one whose
    /// declared concurrency contradicts itself.
    pub fn register_backend(&self, backend: Arc<dyn ExecutionBackend>) -> ExecutorResult<()> {
        let mut state = self.inner.lock()?;
        let device = backend.device();
        if backend.contract_version() != crate::abi::EXECUTION_CONTRACT_VERSION {
            return Err(ExecutorRefusal::ContractVersionMismatch {
                expected: crate::abi::EXECUTION_CONTRACT_VERSION,
                declared: backend.contract_version(),
            });
        }
        if !backend.concurrency().inconsistencies().is_empty() {
            return Err(ExecutorRefusal::ConcurrencyDeclarationInconsistent { device });
        }
        if state.backends.contains_key(&device) {
            return Err(ExecutorRefusal::BackendAlreadyRegistered { device });
        }
        // Invariant 52: a backend declaring a durable level offers the whole group that level
        // names. The list of functions comes from the one table, not from a second list here.
        if let Some(capabilities) = backend.attempt_recovery() {
            let declared_durable = capabilities
                .operations()
                .iter()
                .any(|capability| capability.level().is_durable());
            if declared_durable && backend.recovery_provider().is_none() {
                let level = capabilities
                    .operations()
                    .iter()
                    .map(crate::recovery::AttemptRecoveryOperationCapability::level)
                    .find(crate::recovery::AttemptRecoveryLevel::is_durable_ref)
                    .unwrap_or(crate::recovery::AttemptRecoveryLevel::DurableAttemptQuery);
                let function = level
                    .required_functions()?
                    .first()
                    .map_or("query_attempt", |function| function.name());
                return Err(ExecutorRefusal::RecoveryFunctionMissing { function });
            }
        }
        state.backends.insert(device, backend);
        state.queues.insert(device, 0);
        state.in_flight.insert(device, 0);
        Ok(())
    }

    /// Registers a site work may run on, naming the backend that serves it.
    ///
    /// A transport and the host are sites like a queue: something executes a transfer and something
    /// executes host staging, and whatever that is declares a visibility model the executor reads
    /// the fences off. A site served by nothing could take work and never give it anywhere.
    ///
    /// A queue counts against the device's declared `max_queues`. The number is read off
    /// `ExecutionConcurrencyCapabilities` and nowhere else, because chapter 42 forbids a second
    /// flag beside that declaration and a declaration nothing enforces is a comment.
    pub fn register_site(&self, site: ExecutionSite, device: DeviceId) -> ExecutorResult<()> {
        let mut state = self.inner.lock()?;
        if state.sites.contains_key(&site) {
            return Err(ExecutorRefusal::SiteAlreadyRegistered { site });
        }
        let backend = state.backend(device)?;
        if let ExecutionSite::Queue(queue) = site {
            if queue.device() != device {
                return Err(ExecutorRefusal::SiteDeviceMismatch { site, device });
            }
            let declared = backend.concurrency().max_queues;
            let used = state.queues.get(&device).copied().unwrap_or(0);
            if used >= declared {
                return Err(ExecutorRefusal::QueueLimitExceeded { device, declared });
            }
            state.queues.insert(device, used.saturating_add(1));
        }
        state.sites.insert(site, device);
        Ok(())
    }

    /// Tells the executor about an allocation it will be asked to protect and release.
    pub fn register_buffer(
        &self,
        buffer: BufferId,
        space: MemorySpaceId,
        bytes: u64,
    ) -> ExecutorResult<()> {
        let mut state = self.inner.lock()?;
        state.ledger.record_buffer(buffer, space, bytes, None)?;
        Ok(())
    }

    /// Invalidates a representation, refusing while any state read lease still pins it.
    ///
    /// The ledger answers, not the caller. A caller passing "nothing needs this any more" would be
    /// asserting something only the executor knows.
    pub fn invalidate_representation(
        &self,
        representation: RepresentationId,
    ) -> ExecutorResult<()> {
        let mut state = self.inner.lock()?;
        state.state_leases.invalidate(representation)?;
        state
            .effects
            .push(ExecutionEffect::RepresentationInvalidated { representation });
        Ok(())
    }

    /// The published plan epoch.
    pub fn published_epoch(&self) -> ExecutorResult<PlanEpoch> {
        let state = self.inner.lock()?;
        Ok(state.published_epoch)
    }

    /// Publishes the next plan epoch by compare-and-set, refusing while work is still held back.
    ///
    /// **This is the door that mutates.** `BatchMutationProtocol::publish_epoch` takes a safe point
    /// and returns a value; this one changes the epoch every submit is checked against, and until
    /// 2026-08-26 it took no safe point at all — so the criterion
    /// `plan_epoch_change_requires_full_rebind_at_safe_point`, which is about the other function,
    /// was true and the sentence a reader draws from it ("a plan epoch cannot be published outside
    /// a `CommittedSafePoint`") was not.
    ///
    /// Four rules in one call.
    ///
    /// - The **safe point**, carried by the type. Since `TF-P02-045`'s round a
    ///   [`CommittedSafePointRef`] cannot be built without a
    ///   [`crate::mutation::CommittedSafePointAuthority`] having answered that the hash is the
    ///   commit the request's head stands on, so there is nothing left for this body to check and
    ///   nothing a caller can hand it that skipped the check. Before that round both doors asked
    ///   only whether the digest was non-zero, and a replayed hash of an old commit is not zero.
    /// - The **compare**, because two publishers advancing from one observation would both believe
    ///   they were the successor.
    /// - **Monotonicity**, because an epoch that can go backwards makes
    ///   [`crate::rebind::BoundExecutable::still_valid`]'s epoch check meaningless: a binding
    ///   invalidated by a plan change becomes valid again when the epoch is set back to what it was,
    ///   which is the ABA this crate spends a whole slot registry preventing one level down.
    /// - The **pending check**, because work admitted at one epoch and not yet released for
    ///   dispatch is not at a safe point, and invariant 26 puts a plan change at one.
    pub fn publish_epoch(
        &self,
        safe_point: &CommittedSafePointRef,
        expected: PlanEpoch,
        next: PlanEpoch,
    ) -> ExecutorResult<()> {
        // See the note above: the proof is the type, so there is nothing to read here.
        let _ = safe_point;
        let mut state = self.inner.lock()?;
        if state.published_epoch != expected {
            return Err(ExecutorRefusal::EpochNotPublished {
                published: state.published_epoch,
                submitted: expected,
            });
        }
        if next <= expected {
            return Err(ExecutorRefusal::EpochNotPublished {
                published: expected,
                submitted: next,
            });
        }
        if !state.pending.is_empty() {
            return Err(ExecutorRefusal::PlanEpochChangeWithPendingWork {
                pending: state.pending.len(),
            });
        }
        state.published_epoch = next;
        Ok(())
    }

    /// Waits for one device to go idle. Administrative and diagnostic, and unreachable from the
    /// submission port.
    pub fn synchronize_device(&self, device: DeviceId) -> ExecutorResult<()> {
        let backend = {
            let state = self.inner.lock()?;
            state.backend(device)?
        };
        backend.synchronize()
    }

    /// How many executions the executor counts as outstanding on a device.
    pub fn in_flight(&self, device: DeviceId) -> ExecutorResult<u32> {
        let state = self.inner.lock()?;
        Ok(state.in_flight.get(&device).copied().unwrap_or(0))
    }

    /// Everything the executor did, in order.
    pub fn effects(&self) -> ExecutorResult<Vec<ExecutionEffect>> {
        let state = self.inner.lock()?;
        Ok(state.effects.clone())
    }

    /// Every happens-before edge the executor materialized.
    pub fn edges(&self) -> ExecutorResult<Vec<MaterializedEdge>> {
        let state = self.inner.lock()?;
        Ok(state.edges.clone())
    }
}

fn next_intent(state: &mut RuntimeState) -> ExecutorResult<SubmissionIntentId> {
    let next =
        state
            .next_intent
            .checked_add(1)
            .ok_or(ExecutorRefusal::RecoverySequenceExhausted {
                at: state.next_intent,
            })?;
    let intent = SubmissionIntentId::new(next)?;
    state.next_intent = next;
    Ok(intent)
}

fn open_event(state: &mut RuntimeState) -> ExecutorResult<EventId> {
    let event = state.ledger.open_event()?;
    state
        .events
        .insert(event, Arc::new(RuntimeEvent::open(event)));
    state.effects.push(ExecutionEffect::EventOpened { event });
    Ok(event)
}

/// Admits one operation: leases, pins, edges, and a hold until its dependencies are done.
fn admit(
    state: &mut RuntimeState,
    published: PlanEpoch,
    operation: BackendOperation,
) -> ExecutorResult<ExecutionTicket> {
    let site = operation.site();
    let device = state.device_of(site)?;
    let backend = state.backend(device)?;
    let declared = backend.concurrency().max_in_flight;
    let outstanding = state.in_flight.get(&device).copied().unwrap_or(0);
    if outstanding >= declared {
        return Err(ExecutorRefusal::InFlightLimitExceeded {
            device,
            declared,
            in_flight: outstanding,
        });
    }

    let intent = next_intent(state)?;
    let completion = open_event(state)?;
    state.event_site.insert(completion, site);

    // Everything fallible between the opened event and the commit below is staged first, so a
    // refusal anywhere in it unwinds instead of stranding. Without the staging, a failure past
    // the open left the event open forever, its buffer leases taken, its representation pins
    // held, and any edges it had already materialized pointing at a completion nobody would ever
    // be able to settle — one call deep in this crate's own hot path.
    let edges_before = state.edges.len();
    match stage_admission(state, &operation, intent, completion) {
        Ok(staged) => {
            let ticket = ExecutionTicket::issue(
                intent,
                completion,
                staged.leases,
                staged.state_leases,
                staged.cancellation.clone(),
            );
            state.tickets.insert(
                intent,
                TicketRecord {
                    request: operation.request(),
                    stage: operation.stage(),
                    device: Some(device),
                    buffer_leases: staged.lease_ids,
                    state_leases: staged.state_lease_ids,
                    cancellation: staged.cancellation.clone(),
                },
            );
            state.by_completion.insert(completion, intent);
            state.pending.push(PendingWork {
                intent,
                completion,
                epoch: published,
                operation,
                device,
                outstanding: staged.outstanding,
                cancellation: staged.cancellation,
            });
            Ok(ticket)
        }
        Err(failure) => {
            unwind_admission(state, completion, *failure.staged, edges_before)?;
            Err(failure.refusal)
        }
    }
}

/// What staging an admission acquired, kept together so a refusal can hand every piece back.
struct StagedAdmission {
    leases: Vec<ResourceLease>,
    lease_ids: Vec<(BufferLeaseId, BufferId)>,
    state_leases: Vec<StateReadLease>,
    state_lease_ids: Vec<StateReadLeaseId>,
    outstanding: BTreeSet<EventId>,
    cancellation: CancellationToken,
}

/// A staging refusal together with everything staging had already acquired on the way to it.
/// The acquisitions are boxed because six containers are heavy and refusals want to be cheap.
struct AdmissionFailure {
    refusal: ExecutorRefusal,
    staged: Box<StagedAdmission>,
}

/// Takes the leases, pins the representations and materializes the edges of one admission.
///
/// Infallible bookkeeping stays in `admit`; this function holds exactly the steps that can refuse
/// after the admission's event already exists.
fn stage_admission(
    state: &mut RuntimeState,
    operation: &BackendOperation,
    intent: SubmissionIntentId,
    completion: EventId,
) -> Result<StagedAdmission, AdmissionFailure> {
    let mut staged = Box::new(StagedAdmission {
        leases: Vec::new(),
        lease_ids: Vec::new(),
        state_leases: Vec::new(),
        state_lease_ids: Vec::new(),
        outstanding: BTreeSet::new(),
        cancellation: CancellationToken::open(),
    });
    for (buffer, access) in operation.buffers() {
        match state.ledger.take_lease(*buffer, *access, &[completion]) {
            Ok(lease) => {
                staged.lease_ids.push((lease.id(), *buffer));
                staged.leases.push(ResourceLease::hold(
                    ResourceId::Buffer(*buffer),
                    *access,
                    completion,
                ));
            }
            Err(refusal) => {
                return Err(AdmissionFailure {
                    refusal: refusal.into(),
                    staged,
                });
            }
        }
    }

    for resolved in operation.representations() {
        match state.state_leases.pin(
            resolved.representation(),
            resolved.generation(),
            resolved.version(),
            intent,
            completion,
        ) {
            Ok(lease) => {
                staged.state_lease_ids.push(lease.id());
                staged.state_leases.push(lease);
            }
            Err(refusal) => {
                return Err(AdmissionFailure { refusal, staged });
            }
        }
    }

    for dependency in operation.depends_on() {
        if let Err(refusal) = materialize(state, *dependency, completion, operation.site()) {
            return Err(AdmissionFailure { refusal, staged });
        }
        if !state.ledger.event_completed(*dependency) {
            staged.outstanding.insert(*dependency);
        }
    }
    Ok(*staged)
}

/// Gives back everything a refused admission had already acquired, and closes its event.
///
/// The order is `settle`'s order, for the reason settle's own comment gives: the ledger record
/// ends first, then the pins, then the leases, so no release walks into a refusal the previous
/// step already removed. The event ends `Failed` rather than open — an admission that refused
/// never reached a backend, and an open event nobody can ever settle is precisely the shape this
/// crate refuses to produce. `release_resource` has carried the same discipline for its own
/// failure window since it was written; admission is the path that missed it.
fn unwind_admission(
    state: &mut RuntimeState,
    completion: EventId,
    staged: StagedAdmission,
    edges_before: usize,
) -> ExecutorResult<()> {
    state.ledger.complete_event(completion)?;
    let mut unpinned = Ok(());
    for lease in &staged.state_lease_ids {
        let outcome = state.state_leases.unpin(*lease);
        if unpinned.is_ok() {
            unpinned = outcome;
        }
    }
    for (lease, buffer) in &staged.lease_ids {
        state.ledger.release_lease(*lease)?;
        if !state.ledger.buffer_is_leased(*buffer) && state.deferred.contains_key(buffer) {
            state.ledger.release_buffer(*buffer)?;
            state
                .effects
                .push(ExecutionEffect::BufferReleased { buffer: *buffer });
            for release_event in state.deferred.remove(buffer).unwrap_or_default() {
                let mut settled = Vec::new();
                settle(state, release_event, None, &mut settled)?;
                for (event, outcome) in settled {
                    for callback in event.settle(outcome)? {
                        callback(event.id(), &outcome);
                    }
                }
            }
        }
    }
    state.edges.truncate(edges_before);
    state.producers.remove(&completion);
    // The event stays in the map the way every settled event does: still answerable for what
    // became of the work it named, now with a terminal answer instead of an open one.
    if let Some(event) = state.events.get(&completion).cloned() {
        // Nobody can hold this id: the ticket was never issued, so no caller and no callback
        // exists. The outcome says what is true — the work never reached a backend.
        let outcome = EventOutcome::RefusedBeforeDispatch;
        let _ = event.settle(outcome);
        state.effects.push(ExecutionEffect::EventSettled {
            event: completion,
            outcome,
        });
    }
    state.event_site.remove(&completion);
    unpinned
}

/// Materializes one happens-before edge and works out what it costs in fences.
fn materialize(
    state: &mut RuntimeState,
    producer_event: EventId,
    consumer_event: EventId,
    consumer_site: ExecutionSite,
) -> ExecutorResult<()> {
    if producer_event == consumer_event || state.reaches(producer_event, consumer_event) {
        return Err(ExecutorRefusal::DependencyCycle {
            from: producer_event,
            to: consumer_event,
        });
    }
    state.event(producer_event)?;
    let producer_site = *state.event_site.get(&producer_event).ok_or(
        ExecutorRefusal::DependencyOnUnknownEvent {
            event: producer_event,
        },
    )?;
    let class = EdgeClass::classify(producer_site, consumer_site);
    let produce = state
        .backend(state.device_of(producer_site)?)?
        .visibility()
        .requirement(class)?
        .produce()
        .to_vec();
    let consume = state
        .backend(state.device_of(consumer_site)?)?
        .visibility()
        .requirement(class)?
        .consume()
        .to_vec();
    state.edges.push(MaterializedEdge::build(
        producer_event,
        consumer_event,
        producer_site,
        consumer_site,
        class,
        produce,
        consume,
    ));
    state
        .producers
        .entry(consumer_event)
        .or_default()
        .insert(producer_event);
    Ok(())
}

/// Releases every held-back operation whose dependencies have all completed.
///
/// The cancellation check and the release are one step under this lock, so a cancellation landing
/// between them cannot exist.
fn drain_ready(
    state: &mut RuntimeState,
    inner: &Arc<RuntimeInner>,
    settled: &mut Vec<(Arc<RuntimeEvent>, EventOutcome)>,
) -> ExecutorResult<Vec<ReadyWork>> {
    let mut ready = Vec::new();
    loop {
        let Some(index) = state.pending.iter().position(|work| {
            work.outstanding
                .iter()
                .all(|event| state.ledger.event_completed(*event))
        }) else {
            return Ok(ready);
        };
        let work = state.pending.remove(index);
        match work.cancellation.claim_dispatch()? {
            DispatchClaim::RefusedByCancellation => {
                settle(state, work.completion, None, settled)?;
            }
            DispatchClaim::Granted => {
                let outstanding = state.in_flight.get(&work.device).copied().unwrap_or(0);
                state
                    .in_flight
                    .insert(work.device, outstanding.saturating_add(1));
                state.event(work.completion)?.mark_in_flight()?;
                state.effects.push(ExecutionEffect::ReleasedForDispatch {
                    intent: work.intent,
                    event: work.completion,
                });
                let fences = fences_for(state, work.completion)?;
                let backend = state.backend(work.device)?;
                ready.push(ReadyWork {
                    inner: Arc::clone(inner),
                    backend,
                    request: DispatchRequest::build(
                        work.intent,
                        work.completion,
                        work.epoch,
                        work.operation,
                    ),
                    fences,
                });
            }
        }
    }
}

fn fences_for(state: &RuntimeState, consumer_event: EventId) -> ExecutorResult<FencePlan> {
    let mut planned = Vec::new();
    for edge in state
        .edges
        .iter()
        .filter(|edge| edge.consumer_event() == consumer_event)
    {
        for side in FenceSide::ALL {
            if edge.fences(side).is_empty() {
                continue;
            }
            let site = match side {
                FenceSide::Produce => edge.producer(),
                FenceSide::Consume => edge.consumer(),
            };
            let device = state.device_of(site)?;
            planned.push((state.backend(device)?, edge.clone(), side));
        }
    }
    Ok(planned)
}

/// Settles one event and everything its settling frees.
///
/// `reported` is what the backend said, or `None` when the executor settled the event itself: a
/// release that had nothing left to wait for, or work cancelled before it was ever dispatched.
fn settle(
    state: &mut RuntimeState,
    event: EventId,
    reported: Option<BackendOutcome>,
    settled: &mut Vec<(Arc<RuntimeEvent>, EventOutcome)>,
) -> ExecutorResult<()> {
    state.ledger.complete_event(event)?;

    let intent = state
        .by_completion
        .get(&event)
        .copied()
        .ok_or(ExecutorRefusal::EventWithoutTicket { event })?;
    let record = state
        .tickets
        .get(&intent)
        .ok_or(ExecutorRefusal::TicketUnknown { intent })?;
    let request = record.request;
    let stage = record.stage;
    let device = record.device;
    let dispatched = record.cancellation.is_dispatched()?;
    let requested = record.cancellation.is_cancellation_requested()?;
    let cancellable = record.cancellation.is_cancellable()?;
    let buffer_leases = record.buffer_leases.clone();
    let state_lease_ids = record.state_leases.clone();

    let outcome = match reported {
        Some(BackendOutcome::Succeeded) => {
            if requested {
                EventOutcome::CompletedAfterCancellationRequest
            } else {
                EventOutcome::Completed
            }
        }
        Some(BackendOutcome::Failed(error)) => {
            let failure = ExecutionFailure::attribute(event, request, stage, error);
            state.failures.entry(request).or_default().push(failure);
            EventOutcome::Failed(failure)
        }
        None => {
            // Cancelled before dispatch only if there was something left to prevent. A deferred
            // release that has just come due *happened*: the buffer is freed and the effect log
            // says so, so reporting it as prevented would be the executor contradicting itself.
            if requested && !dispatched && cancellable {
                EventOutcome::CancelledBeforeDispatch
            } else if requested {
                EventOutcome::CompletedAfterCancellationRequest
            } else {
                EventOutcome::Completed
            }
        }
    };

    state
        .effects
        .push(ExecutionEffect::EventSettled { event, outcome });
    settled.push((state.event(event)?, outcome));

    if let (Some(device), true) = (device, dispatched) {
        let outstanding = state.in_flight.get(&device).copied().unwrap_or(0);
        state
            .in_flight
            .insert(device, outstanding.saturating_sub(1));
    }
    // Every pin is released before the first refusal is propagated. The loop used to be
    // `unpin(lease)?` inside the runtime lock, so a refusal partway through left some of this
    // submission's representations unpinned and the rest pinned for the life of the process — and
    // the buffer-lease release below never ran at all. A settle is a completion: what it releases,
    // it releases.
    let mut unpinned = Ok(());
    for lease in state_lease_ids {
        let outcome = state.state_leases.unpin(lease);
        if unpinned.is_ok() {
            unpinned = outcome;
        }
    }
    for (lease, buffer) in buffer_leases {
        state.ledger.release_lease(lease)?;
        if !state.ledger.buffer_is_leased(buffer) && state.deferred.contains_key(&buffer) {
            state.ledger.release_buffer(buffer)?;
            state
                .effects
                .push(ExecutionEffect::BufferReleased { buffer });
            for release_event in state.deferred.remove(&buffer).unwrap_or_default() {
                settle(state, release_event, None, settled)?;
            }
        }
    }
    // The first pin refusal, propagated after everything this settle owns has been released rather
    // than in the middle of releasing it.
    unpinned
}

/// Everything that must happen after the lock is gone.
///
/// A backend refusal here does not end the batch: every ready item is an independent submission
/// whose admission already succeeded, so stopping at the first refusal would strand each later
/// item's completion exactly the way a failed admission used to strand its own. Failures come
/// back as data instead — one `(event, refusal)` pair per item — and [`finish_batch`] carries
/// each pair back through the lock, where `settle` turns it into a failed event and releases
/// what the work held.
fn finish(
    settled: Vec<(Arc<RuntimeEvent>, EventOutcome)>,
    ready: Vec<ReadyWork>,
) -> ExecutorResult<Vec<(EventId, ExecutorRefusal)>> {
    for (event, outcome) in settled {
        let callbacks = event.settle(outcome)?;
        for callback in callbacks {
            callback(event.id(), &outcome);
        }
    }
    let mut failures = Vec::new();
    for work in ready {
        let completion = work.request.completion();
        let mut attempted = Ok(());
        for (backend, edge, side) in &work.fences {
            if attempted.is_ok() {
                attempted = backend.emit_fence(edge, *side);
            }
        }
        if attempted.is_ok() {
            let signal = CompletionSignal {
                inner: work.inner,
                event: completion,
            };
            attempted = work.backend.dispatch(work.request, signal);
        }
        if let Err(refusal) = attempted {
            failures.push((completion, refusal));
        }
    }
    Ok(failures)
}

/// Runs one post-lock batch and carries every dispatch failure back through the lock.
///
/// A dispatch that refused is a failed event like any other: attributed to its request through
/// the same `settle` the backend's own failure path uses, its leases and pins released, its
/// device's in-flight count given back. Settling can free buffers and complete dependencies, so
/// the loop re-drains after each round of failures until nothing new is left.
fn finish_batch(
    inner: &Arc<RuntimeInner>,
    settled: Vec<(Arc<RuntimeEvent>, EventOutcome)>,
    ready: Vec<ReadyWork>,
) -> ExecutorResult<()> {
    let mut settled = settled;
    let mut ready = ready;
    loop {
        let failures = finish(settled, ready)?;
        if failures.is_empty() {
            return Ok(());
        }
        // Carry each failure back through the lock as a failed event. Settling can free buffers
        // and complete dependencies, so a round may release more work; every round settles at
        // least the events it was handed, so the loop terminates with the events.
        (settled, ready) = {
            let mut state = inner.lock()?;
            let mut newly_settled = Vec::new();
            for (event, _) in &failures {
                settle(
                    &mut state,
                    *event,
                    Some(BackendOutcome::Failed(BackendError::new(
                        BackendErrorKind::Rejected,
                        0,
                    ))),
                    &mut newly_settled,
                )?;
            }
            let new_ready = drain_ready(&mut state, inner, &mut newly_settled)?;
            (newly_settled, new_ready)
        };
    }
}
