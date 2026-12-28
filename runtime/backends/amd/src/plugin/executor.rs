// =============================================================================
// File: executor.rs
// Description: The state behind this backend's C surface: handles, the draining lifecycle, and the
//              KFD allocations the memory group hands out.
// Example: executor::backend().alloc(device, 4096)
// =============================================================================

//! Nothing here is `extern "C"`. This is the Rust half — one process-global state, serialised by a
//! mutex, that [`crate::plugin::tables`] calls into after it has checked the caller's pointers.
//!
//! Two rules shape every method:
//!
//! - **the draining gate is the ABI's own.** Every method starts at [`AmdBackend::admit_call`],
//!   which asks [`GroupFunction::draining_admission`] what kind of call this is and
//!   [`LifecyclePhase::admits`] whether this phase serves it. `TF-P02-011` made that classification
//!   an exhaustive match over every function of the ABI so it cannot be inherited from whichever
//!   call site was written first, and this crate calls it rather than restating it. A method that
//!   forgot the phase check would forget the capability check with it, because the same
//!   `GroupFunction` value names both.
//! - **a handle is resolved against the live generation before it is used.** A handle from a
//!   fenced incarnation is [`AmdPluginRefusal::StaleGeneration`], not a lookup miss.

use crate::kernels::schedule::RowAnswer;
use crate::memory::retention::DrainOutcome;
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::plugin::capability::{AMD_MAX_ALLOCATION_BYTES, AMD_TOTAL_MEMORY_BYTES};
use crate::plugin::error::{
    AmdHandleKind, AmdPluginRefusal, AmdPluginResult, IdentityUnavailable, SubmissionDefect,
    allocation_refusal, device_refusal,
};
use crate::plugin::identity;
use crate::plugin::resident::{self, LoadedModel, PendingLoad, WorkspaceRecord};
use crate::submit::NativeContext;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use tenta_device::plugin::api::{
    BackendCreateInfo, BindInfoRepr, CapabilityBlobRepr, CoreCompletionCallback, DeviceEntryRepr,
    ExecuteResultRepr, HealthRepr, OpenedDeviceIdentityReport,
};
use tenta_device::plugin::conformance::precondition_digest;
use tenta_device::plugin::error::ActiveResource;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::hosting::ExecutionBuffers;
use tenta_device::plugin::lifecycle::{BackendLifecycle, LifecyclePhase};
use tenta_device::plugin::repr::{
    ArtifactRepr, BackendHandle, BackendSubmitIdentity, BatchedStepRepr, ContentHashRepr,
    DeviceHandle, EventHandle, ExecutableHandle, ExecutionBufferRepr,
    ModelArtifactLoadCapabilityRepr, ModelHandle, ModelLoadContextRepr, ModelLoadHandle,
    ModelLoadWorkspacePairRepr, ModelSnapshotRepr, PlacementLedgerRepr, PlacementReportRepr,
    PrefixContextRepr, ProfileRefRepr, QueueHandle, SeatCapacityRepr, SeatContextRepr,
    SeatReservationRepr, SecurityEnvelope, StateRepresentationRequirementRepr,
    WorkspaceCapacityRepr, WorkspaceHandle, WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;

/// The adapter path this backend is reached through. Exactly one, as chapter 22 requires of a
/// `BackendExecutableRegion`.
pub const AMD_ADAPTER_PATH_KIND: &[u8] = b"amd-native-kfd";

/// The version of that adapter path.
pub const AMD_ADAPTER_PATH_VERSION: u32 = 1;

/// One executable region this backend has compiled or loaded.
#[derive(Clone, Debug)]
struct ExecutableRecord {
    device: u64,
    /// The backend whose device compiled it: the one whose `destroy` it holds up.
    backend: u64,
    artifact_hash: ContentHashRepr,
    constraint: Option<ProfileRefRepr>,
    allocations: Vec<ExecutionBufferRepr>,
    rebind_candidate: bool,
    invalidated: bool,
    /// The completed executions this region may replay, and what each one left in the output —
    /// **only those whose event nobody has waited on yet.**
    ///
    /// **The length is recorded, and it is not bookkeeping.** `ExecuteRequest::confirm_outputs`
    /// refuses a result that reports no output bytes against a non-empty output declaration, with
    /// `ExecutionOutputUnaccounted`. So a replay that answered zero would be a hard host refusal,
    /// not a stale buffer; a replay reports the length it actually left in the output allocation.
    ///
    /// **A record leaves when its event is waited on** ([`AmdBackend::wait_event`]): the caller has
    /// then observed the completion, and a repeat of that identity is answered from
    /// [`Self::observed`] with a refusal, not a replay. This used to keep every execution for the
    /// life of the region — one entry a decode step, never removed — and `execute` cloned the
    /// whole record, map included, on every call, so memory and the cost of a step grew with every
    /// token served (ADR-0034 Stage 3 S1, defect 2).
    executed: BTreeMap<AmdSubmissionKey, ExecutedRecord>,
    /// The highest submission intent whose execution was waited on, per `(incarnation, recovery
    /// domain)`. One word per attempt domain, not one per step: an execute at or below it that has
    /// no live record in [`Self::executed`] is [`AmdPluginRefusal::ExecutionAlreadyObserved`] —
    /// never run again. ADR-0018 forbids an expiry that would let a repeated identity take effect
    /// twice, and this keeps that rule without keeping every identity.
    observed: BTreeMap<(u64, u64), u64>,
}

impl ExecutableRecord {
    /// Whether an execute with `key` repeats a submission whose completion was already observed.
    fn already_observed(&self, key: &AmdSubmissionKey) -> bool {
        self.observed
            .get(&(key.incarnation, key.recovery_domain))
            .is_some_and(|&highest| key.intent <= highest)
    }

    /// Drops the replay record of `key`, whose event was waited on, and raises the watermark.
    fn observe(&mut self, key: AmdSubmissionKey) {
        self.executed.remove(&key);
        let highest = self
            .observed
            .entry((key.incarnation, key.recovery_domain))
            .or_insert(key.intent);
        *highest = (*highest).max(key.intent);
    }
}

/// What one completed execution left behind, for a deduplicated replay.
#[derive(Clone, Copy, Debug)]
struct ExecutedRecord {
    event: u64,
    output_bytes_written: u64,
}

/// A submission key for deduplicating execution within an executable region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct AmdSubmissionKey {
    intent: u64,
    sequence: u32,
    incarnation: u64,
    recovery_domain: u64,
}

impl AmdSubmissionKey {
    fn of(identity: &BackendSubmitIdentity) -> Self {
        Self {
            intent: identity.submission_intent,
            sequence: identity.attempt.sequence,
            incarnation: identity.attempt.incarnation,
            recovery_domain: identity.attempt.recovery_domain,
        }
    }
}

/// Make an allocation resident. The only residency transition this exposure serves.
pub const RESIDENCY_MAKE_RESIDENT: u32 = 0;

/// Evict an allocation. Declared so the code has a name, and refused: an allocation of this
/// exposure is mapped when it is made and stays mapped until it is freed, so there is nothing here
/// that could honestly answer an eviction.
pub const RESIDENCY_EVICT: u32 = 1;

/// One KFD allocation, held across threads under this module's mutex.
///
/// [`MemoryBuffer`] holds the mapped address as a raw pointer, so it is neither `Send` nor `Sync`
/// by inference. This newtype is where the argument for crossing threads is made, and it is made
/// once rather than at each use.
struct SharedAllocation {
    buffer: Option<MemoryBuffer>,
    host_buffer: Option<Vec<u8>>,
    device: u64,
    bytes: u64,
    /// Set when `free` has zeroed the record's bytes and retired it.
    ///
    /// The record stays in the map so that the zeroization the requirement names is observable as
    /// bytes rather than as a flag; every resolver refuses a record that carries this. It is the
    /// same shape the CPU backend's `AllocationRecord` has, down to the reason — handle numbers are
    /// monotonic and never reused, so a retained record can never be mistaken for a live one. What
    /// that costs is stated on [`AmdBackend::free`].
    freed: bool,
}

// SAFETY: the only thing in `MemoryBuffer` that is not already `Send` is the mapped address, and an
// `mmap` of `/dev/kfd` belongs to the process rather than to the thread that made it: the mapping,
// the KFD handle and the file descriptors behind it are valid on every thread of this process.
// Dropping the buffer on any thread makes no syscall — it parks the record with the card's
// retention owner, whose retirement ioctls and `munmap` are equally thread-agnostic (ADR-0032).
// Every value of this type lives inside `AmdBackend`, which is reachable only through the mutex in
// [`backend`], so no two threads ever hold one at the same time.
unsafe impl Send for SharedAllocation {}

/// One device this backend has open.
#[derive(Clone, Copy, Debug)]
struct OpenDevice {
    physical: u64,
    security: SecurityEnvelope,
    /// The backend that opened it, which is the one whose `destroy` it holds up.
    backend: u64,
    /// **Why the last load, open or execution on this device was refused** (ABI 42 group 39):
    /// one fixed record, `NONE` from the open, overwritten by the next refusal
    /// ([`AmdBackend::note_refusal`]), so recording one allocates nothing: the shared layer's
    /// record (ADR-0069 step 1).
    last_refusal: tenta_device::plugin::refusal::DeviceRefusalRecord,
}

const MAX_NATIVE_SOURCE_REGISTRATIONS: usize = 64;

/// The native device retains a nonowning borrow of the synchronized original host gate.
struct NativeSourceRegistration {
    device: DeviceHandle,
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "ADR-0035 AMD native source operations (TF-P02-068): the native producer that would call this retained endpoint is not built; the borrow is held, never entered"
        )
    )]
    context: std::sync::atomic::AtomicPtr<core::ffi::c_void>,
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "ADR-0035 AMD native source operations (TF-P02-068): the native producer that would call this retained endpoint is not built; the borrow is held, never entered"
        )
    )]
    callback: Option<
        extern "C" fn(
            *mut core::ffi::c_void,
            *const tenta_device::plugin::repr::SourceParentRequest,
            *mut tenta_device::plugin::repr::SourceParentReply,
        ) -> Status,
    >,
    installation: tenta_device::plugin::repr::SourceOperationContext,
    native_borrow: bool,
    first_cause: Option<tenta_device::plugin::error::PluginRefusal>,
}

/// One queue this backend has open, and what it was created for.
///
/// A queue here is a lifetime and an owner, not a backlog. Every operation this exposure performs
/// finishes inside its own call, so there is never anything queued behind one; what the handle buys
/// is that a submission names the device it belongs to and is fenced by the incarnation that made
/// it. `DeviceLimits::max_queue_depth` is zero for exactly this reason, and a depth above zero
/// would be a number nothing schedules against.
#[derive(Clone, Copy, Debug)]
struct QueueRecord {
    device: u64,
    kind: u32,
}

/// Every event this backend has handed out, in the two shapes their lifetimes need.
///
/// Every event is complete from the moment it is made, because the work it stands for is already
/// done when the call that made it returns. What differs is whether it is **retired**: the request a
/// submission admitted is outstanding until somebody waits on its event, and chapter 34 refuses an
/// unload while a request is outstanding; a copy's or an execute's event admitted no request and is
/// retired when it is made.
///
/// **A retired event is held as part of a run of consecutive raw handles, not as a record.** Handle
/// numbers are monotonic and never reused, so "this raw was an event and it is retired" is exact as
/// a membership in `retired`, and a decode step — whose three events are consecutive handles —
/// extends one run instead of adding three records. It used to be a map entry per event, never
/// removed: about three a step, for the life of the process (ADR-0034 Stage 3 S1, defect 2). Every
/// answer an event gives is unchanged: `query` is one, `wait` is a no-op after the first, `cancel`
/// is `NothingToCancel`, and a raw that was never an event is still an unknown handle.
#[derive(Debug, Default)]
struct EventLedger {
    /// Submissions whose request is still outstanding: complete and not yet waited on.
    outstanding: BTreeSet<u64>,
    /// Every other event, as runs `start -> end` (both inclusive) of consecutive raw handles.
    retired: BTreeMap<u64, u64>,
}

impl EventLedger {
    /// Records `raw` as a retired event, extending or joining the runs beside it.
    fn retire(&mut self, raw: u64) {
        if self.is_retired(raw) {
            return;
        }
        let joins_before = self
            .retired
            .range(..raw)
            .next_back()
            .filter(|(_, end)| end.checked_add(1) == Some(raw))
            .map(|(start, _)| *start);
        let after = raw
            .checked_add(1)
            .and_then(|next| self.retired.get(&next).copied().map(|end| (next, end)));
        let start = joins_before.unwrap_or(raw);
        let end = match after {
            Some((next, end)) => {
                self.retired.remove(&next);
                end
            }
            None => raw,
        };
        self.retired.insert(start, end);
    }

    fn is_retired(&self, raw: u64) -> bool {
        self.retired
            .range(..=raw)
            .next_back()
            .is_some_and(|(_, end)| raw <= *end)
    }

    fn knows(&self, raw: u64) -> bool {
        self.outstanding.contains(&raw) || self.is_retired(raw)
    }

    /// How many entries this ledger holds: outstanding events plus retired runs.
    #[cfg(test)]
    fn entries(&self) -> usize {
        self.outstanding.len() + self.retired.len()
    }
}

/// **The card this process runs work on**: the one the host selected
/// ([`crate::discovery::Device::selected`], `tenta --devices <card>`), the first card unless it named
/// another. A call that asks for the other card is refused by [`AmdBackend::open_device`] rather than
/// served by the wrong silicon.
pub(crate) fn running_card() -> crate::discovery::Device {
    crate::discovery::Device::selected()
}

/// Everything this backend holds behind the ABI.
pub struct AmdBackend {
    generation: u64,
    next_raw: u64,
    lifecycle: BackendLifecycle,
    /// Every live backend of this incarnation, by raw handle.
    backends: BTreeMap<u64, BackendHandle>,
    devices: BTreeMap<u64, OpenDevice>,
    source_registrations: [Option<NativeSourceRegistration>; MAX_NATIVE_SOURCE_REGISTRATIONS],
    allocations: BTreeMap<u64, SharedAllocation>,
    outstanding_bytes: u64,
    /// The list `probe` hands out a descriptor over. Built once per probe and never resized while a
    /// descriptor is live, because the ABI's ownership rule is that the buffer stays valid until
    /// `free_device_list`.
    probe_list: Vec<DeviceEntryRepr>,
    outstanding_device_lists: usize,
    context: Option<NativeContext>,
    /// **The other cards' contexts, by `gpu_id`** (ADR-0034 group 23): a model whose stages span
    /// cards runs each stage on its own card's context. The selected card stays
    /// [`Self::context`], which every word that is not a model's keeps using.
    peer_contexts: BTreeMap<u64, NativeContext>,
    queues: BTreeMap<u64, QueueRecord>,
    events: EventLedger,
    /// The execute events whose replay record is still held, and which executable and identity
    /// each one belongs to: what [`Self::wait_event`] reads to drop that record.
    live_executions: BTreeMap<u64, (u64, AmdSubmissionKey)>,
    executables: BTreeMap<u64, ExecutableRecord>,
    /// The models this backend holds resident, keyed by the raw of a `ModelHandle`.
    models: BTreeMap<u64, resident::LoadedModel>,
    /// **The DFlash drafter models this backend holds** (TF-P02-021), keyed by the raw of their
    /// `ModelHandle`: loaded through the same model words, lent to a target by `attach_drafter`.
    drafters: BTreeMap<u64, resident::LoadedDrafter>,
    /// **The Piper voices this backend holds** (ABI 35 group 34), keyed by the raw of their
    /// `ModelHandle`: no seat, run by `get_voice` and `synthesize`.
    voices: BTreeMap<u64, resident::LoadedVoice>,
    /// Which drafter model each target model drafts with, by raw handle: where a detached
    /// drafter goes back to.
    drafter_links: BTreeMap<u64, u64>,
    /// **The drafters a target holds for their owner** (TF-P02-104, 2026-11-20): a split drafter
    /// detached and kept in its target's cards, and a drafter whose image went with its target.
    drafter_holdings: super::drafter_holdings::DrafterHoldings,
    /// The model loads in progress, keyed by the raw of a `ModelLoadHandle`.
    loads: BTreeMap<u64, resident::PendingLoad>,
    /// The workspaces handed out, keyed by the raw of a `WorkspaceHandle`.
    workspaces: BTreeMap<u64, resident::WorkspaceRecord>,
    /// **Which `(model, workspace)` pair each executable was bound to (ADR-0034 Stage 2).**
    ///
    /// Keyed by the raw of an `ExecutableHandle`. This is what lets one process hold several
    /// resident models on one card: an execute no longer has to infer the device's single resident
    /// model, it reads the pair its executable was bound to.
    model_bindings: BTreeMap<u64, (u64, u64)>,
    /// **The parked pieces a model's short promise found and could not credit** (by the model's
    /// raw): the promise's credit is not tried again while the same count stands, so a piece
    /// that never retires (behind a queue no settle reaches) costs a waiting request's promises
    /// one wait on the neighbours' work, not one a probe (`reserve_seat`).
    promise_credit_dry: BTreeMap<u64, usize>,
    /// **The tensor-graph loads (TF-P02-080 S6-AMD-2, ADR-0045)**, apart from the decoder loads:
    /// their handles share this backend's raw numbering, so a handle names one kind or the other.
    graphs: crate::plugin::graph::CardGraphs,
    /// The core's completion handler, and the context it asked to be called back with.
    ///
    /// One, not a list: the ABI registers a handler per device and this exposure serves one
    /// security context per process, so a second registration replaces the first rather than
    /// joining it.
    callback: Option<CoreCompletionCallback>,
    callback_context: u64,
    /// A delivery that is owed once this backend's lock is dropped.
    ///
    /// The handler runs on this thread and may call straight back into the ABI; calling it while
    /// the state is locked would deadlock on the first such call. So the `extern "C"` layer takes
    /// this with [`AmdBackend::take_pending_delivery`] after it drops the guard.
    pending: Option<(CoreCompletionCallback, u32)>,
    /// **The models whose step word is running with this state's lock released** (TF-P02-117),
    /// by raw handle, each with its card's `gpu_id`. Such a model is out of [`Self::models`] for
    /// the length of its step and is put back before the word answers; see [`step_unlocked`].
    stepping: BTreeMap<u64, u64>,
    /// **Every live ticket of ABI 36 group 35** (ADR-0064), by executable and number, and where
    /// each one's answer is. See [`super::async_step`].
    tickets:
        tenta_pool_runtime::TicketBook<super::async_step::AmdTickets, super::async_step::AmdStaged>,
    /// **How many times a device's group 39 record was written or kept by a note** (ABI 42): what
    /// [`Self::word_noted`] compares across a word, so a word that chose its own record (a miss, a
    /// worded `UNSUPPORTED`, a refusal mapped to another) keeps it and a word that noted nothing
    /// has its refusal noted.
    refusal_notes: u64,
}

/// **What a word names its device by** (ABI 42 group 39): the handle [`AmdBackend::word_noted`]
/// resolves to the open device whose record a refusal of the word sets. A load's words resolve
/// their load's device themselves ([`AmdBackend::device_of_load`]), beside a graph branch.
#[derive(Clone, Copy, Debug)]
pub(crate) enum DeviceNamedBy {
    /// A resident model, drafter, voice or graph model, by the raw of its handle.
    Model(u64),
    Device(DeviceHandle),
    Executable(ExecutableHandle),
    Workspace(WorkspaceHandle),
    Queue(QueueHandle),
}

impl AmdBackend {
    fn new() -> Self {
        Self {
            refusal_notes: 0,
            stepping: BTreeMap::new(),
            tickets: tenta_pool_runtime::TicketBook::new(super::async_step::AMD_TICKET_LIMITS),
            generation: 0,
            next_raw: 1,
            lifecycle: BackendLifecycle::active(),
            backends: BTreeMap::new(),
            drafters: BTreeMap::new(),
            voices: BTreeMap::new(),
            drafter_links: BTreeMap::new(),
            drafter_holdings: super::drafter_holdings::DrafterHoldings::default(),
            devices: BTreeMap::new(),
            source_registrations: std::array::from_fn(|_| None),
            allocations: BTreeMap::new(),
            outstanding_bytes: 0,
            probe_list: Vec::new(),
            outstanding_device_lists: 0,
            context: None,
            peer_contexts: BTreeMap::new(),
            queues: BTreeMap::new(),
            events: EventLedger::default(),
            live_executions: BTreeMap::new(),
            executables: BTreeMap::new(),
            models: BTreeMap::new(),
            loads: BTreeMap::new(),
            workspaces: BTreeMap::new(),
            model_bindings: BTreeMap::new(),
            promise_credit_dry: BTreeMap::new(),
            graphs: crate::plugin::graph::CardGraphs::default(),
            callback: None,
            callback_context: 0,
            pending: None,
        }
    }

    /// Records a device as open without going near KFD.
    ///
    /// `open_device` probes the card, opens a context and acquires an address space, so every test
    /// of anything that takes a `DeviceHandle` would otherwise need the hardware. What the queue,
    /// submission and callback rules are about is none of that: they are about handles,
    /// generations, security envelopes and the lifecycle. This puts a device in the map so those
    /// rules can be exercised on a host with no card, and it is not compiled into the library.
    #[cfg(test)]
    pub(crate) fn opened_for_a_test(
        &mut self,
        physical: u64,
        security: SecurityEnvelope,
    ) -> DeviceHandle {
        let backend = self.backends.keys().next().copied().unwrap_or(0);
        self.opened_on_a_test_backend(backend, physical, security)
    }

    /// How many cards other than the primary one this backend holds a context for (group 23).
    /// **The routed-stream record of `seat`'s seat at `positions` held** (a card test's view,
    /// `ScheduleEngine::stream_record_for_a_test`).
    #[cfg(test)]
    pub(crate) fn stream_record_for_a_test(
        &mut self,
        seat: &SeatContextRepr,
        positions: usize,
    ) -> Vec<f32> {
        let model = self
            .resident_model(seat.model.0.raw)
            .expect("the seat's resident model");
        let index = model.seat_of(seat.slot).expect("the seat").index();
        // every card's record in rank order (a tensor group's ranks each hold their share)
        std::iter::once(&mut model.engine)
            .chain(model.stages.iter_mut())
            .flat_map(|card| match card {
                crate::plugin::resident::ResidentEngine::Mixed(engine) => engine
                    .stream_record_for_a_test(index, positions)
                    .expect("the record read back"),
                _ => panic!("a routed stream runs on the mixed engine"),
            })
            .collect()
    }

    /// The blocks `seat` may map now on each card of its model (rank order).
    #[cfg(test)]
    pub(crate) fn mapping_room_for_a_test(&mut self, seat: &SeatContextRepr) -> Vec<usize> {
        let model = self
            .resident_model(seat.model.0.raw)
            .expect("the seat's resident model");
        let index = model.seat_of(seat.slot).expect("the seat").index();
        std::iter::once(&model.engine)
            .chain(model.stages.iter())
            .map(|card| match card {
                crate::plugin::resident::ResidentEngine::Mixed(engine) => {
                    engine.mapping_room_for_a_test(index)
                }
                _ => panic!("a routed stream runs on the mixed engine"),
            })
            .collect()
    }

    /// The widths of the sequence prompt passes each card of `seat`'s model dispatched since the last call (rank order),
    /// taken.
    #[cfg(test)]
    pub(crate) fn prompt_widths_for_a_test(&mut self, seat: &SeatContextRepr) -> Vec<Vec<usize>> {
        let model = self
            .resident_model(seat.model.0.raw)
            .expect("the seat's resident model");
        std::iter::once(&mut model.engine)
            .chain(model.stages.iter_mut())
            .map(|card| match card {
                crate::plugin::resident::ResidentEngine::Mixed(engine) => {
                    engine.take_prompt_widths_for_a_test()
                }
                _ => panic!("a routed stream runs on the mixed engine"),
            })
            .collect()
    }

    /// Every free place for the inputs of the prediction head of `seat`'s model, as its runs. They go back with the answer.
    #[cfg(test)]
    pub(crate) fn every_readout_for_a_test(
        &mut self,
        seat: &SeatContextRepr,
    ) -> Vec<crate::kernels::nemochonk::Readouts> {
        let model = self
            .resident_model(seat.model.0.raw)
            .expect("the seat's resident model");
        match &model.engine {
            crate::plugin::resident::ResidentEngine::Nano(pair) => pair.every_readout_for_a_test(),
            _ => panic!("another engine's model"),
        }
    }

    #[cfg(test)]
    pub(crate) fn peer_context_count(&self) -> usize {
        self.peer_contexts.len()
    }

    /// [`Self::opened_for_a_test`], on the backend whose raw handle is `backend`.
    #[cfg(test)]
    pub(crate) fn opened_on_a_test_backend(
        &mut self,
        backend: u64,
        physical: u64,
        security: SecurityEnvelope,
    ) -> DeviceHandle {
        let (raw, generation) = self.raw();
        self.devices.insert(
            raw,
            OpenDevice {
                physical,
                security,
                backend,
                last_refusal: tenta_device::plugin::refusal::DeviceRefusalRecord::new(),
            },
        );
        DeviceHandle::new(raw, generation)
    }

    /// **A workspace record on `device` naming the model `model`**, with no sealed model behind it:
    /// what a host test of the group 39 routing needs (a word naming the model resolves its device
    /// through the record, then refuses the model by name, `NoResidentModel`).
    #[cfg(test)]
    pub(crate) fn workspace_for_a_test(
        &mut self,
        device: DeviceHandle,
        model: u64,
        security: SecurityEnvelope,
        policy: WorkspacePolicyRepr,
    ) -> WorkspaceHandle {
        let (raw, generation) = self.raw();
        self.workspaces.insert(
            raw,
            WorkspaceRecord {
                device: device.0.raw,
                security,
                model: Some(model),
                policy,
                released: false,
            },
        );
        WorkspaceHandle::new(raw, generation)
    }

    /// The device's group 39 record now, read without the draining gate (a host test's).
    #[cfg(test)]
    pub(crate) fn last_refusal_for_a_test(
        &self,
        device: DeviceHandle,
    ) -> tenta_device::plugin::repr::RefusalReasonRepr {
        self.devices
            .get(&device.0.raw)
            .map(|open| open.last_refusal.last())
            .expect("an open device")
    }

    /// Associates an executable with a `(model, workspace)` pair directly, for the rules about
    /// when an association goes away; `bind_model` itself needs a sealed model, which needs a card.
    #[cfg(test)]
    pub(crate) fn bind_model_for_a_test(
        &mut self,
        executable: ExecutableHandle,
        model: u64,
        workspace: u64,
    ) {
        self.model_bindings
            .insert(executable.0.raw, (model, workspace));
    }

    /// The pair an executable is associated with, if any.
    #[cfg(test)]
    pub(crate) fn model_binding_of(&self, executable: ExecutableHandle) -> Option<(u64, u64)> {
        self.model_bindings.get(&executable.0.raw).copied()
    }

    /// Whether a native context is retained, read without opening one.
    ///
    /// For the opened identity tests: asking the identity of a handle on a state with no context
    /// must leave it without one.
    #[cfg(test)]
    pub(crate) const fn has_retained_context(&self) -> bool {
        self.context.is_some()
    }

    /// A state of its own, for a test that has to move a lifecycle.
    ///
    /// The process holds exactly one of these behind [`backend`], and a test that drained it would
    /// drain it for every other test in the binary. This constructor exists so the draining gate can
    /// be exercised on a state nobody else is looking at; it is not compiled into the library.
    #[cfg(test)]
    pub(crate) fn isolated() -> Self {
        Self::new()
    }

    fn raw(&mut self) -> (u64, u64) {
        let raw = self.next_raw;
        self.next_raw = self.next_raw.saturating_add(1);
        (raw, self.generation)
    }

    /// Whether this phase serves a call of this function's kind.
    ///
    /// The classification is the ABI's own and is not restated here.
    fn admit_call(&self, function: GroupFunction) -> AmdPluginResult<()> {
        if self.lifecycle.phase().admits(function.draining_admission()) {
            return Ok(());
        }
        Err(AmdPluginRefusal::NotAcceptingWork(self.lifecycle.phase()))
    }

    fn admit(&mut self, kind: ActiveResource) -> AmdPluginResult<()> {
        self.lifecycle
            .admit(kind)
            .map_err(|_| AmdPluginRefusal::NotAcceptingWork(self.lifecycle.phase()))
    }

    fn retire(&mut self, kind: ActiveResource) {
        // Retiring what was never admitted is a defect in this file rather than a condition to
        // report through C, and this crate's own tests are what catch it.
        let _ = self.lifecycle.retire(kind);
    }

    fn resolve_backend(&self, handle: BackendHandle) -> AmdPluginResult<()> {
        self.fence(handle.generation())?;
        match self.backends.get(&handle.0.raw) {
            Some(known) if *known == handle => Ok(()),
            _ => Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Backend)),
        }
    }

    fn fence(&self, generation: u64) -> AmdPluginResult<()> {
        if generation == self.generation {
            return Ok(());
        }
        Err(AmdPluginRefusal::StaleGeneration {
            expected: self.generation,
            observed: generation,
        })
    }

    fn device_raw(&self, handle: DeviceHandle) -> AmdPluginResult<u64> {
        self.fence(handle.generation())?;
        if self.devices.contains_key(&handle.0.raw) {
            return Ok(handle.0.raw);
        }
        Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device))
    }

    // ---- why a device refused (ABI 42 group 39) ------------------------------------------------

    /// **`get_refusal_reason`**: the record of the last load, open or execution `device` refused,
    /// `NONE` when it has refused nothing since it opened. A read: it changes nothing, and the
    /// draining gate admits it as an observation.
    pub fn refusal_reason(
        &self,
        device: DeviceHandle,
    ) -> AmdPluginResult<tenta_device::plugin::repr::RefusalReasonRepr> {
        self.admit_call(GroupFunction::GetRefusalReason)?;
        let raw = self.device_raw(device)?;
        self.devices
            .get(&raw)
            .map(|open| open.last_refusal.last())
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device))
    }

    /// **Records `refusal` as the last reason of the device `device` names** (the raw of its
    /// handle), overwriting the one before: a caller's error (the shared `record_of` answers
    /// `None`) sets it to none, a refusal that keeps the standing record (a poisoned load) leaves
    /// it, and a device that is not open or a word that names no device touches no record. Nothing
    /// is allocated: the record is the device entry's own fixed buffer.
    pub(crate) fn note_refusal(&mut self, device: Option<u64>, refusal: &AmdPluginRefusal) {
        let Some(open) = device.and_then(|raw| self.devices.get_mut(&raw)) else {
            return;
        };
        open.last_refusal.note(refusal);
        self.refusal_notes = self.refusal_notes.wrapping_add(1);
    }

    /// **Sets the device's record to none** for a refusal that crosses as a bare status with no
    /// [`AmdPluginRefusal`] behind it (a ticket the book does not hold, a request the voice's
    /// description refuses) and for an answer the host reads as a refusal with no record of its
    /// own (an acquire exhausted by its id range or by a state pool with no free slot): the
    /// record is always the last refused word's, so an older word's is never read for it.
    pub(crate) fn note_no_record(&mut self, device: Option<u64>) {
        if let Some(open) = device.and_then(|raw| self.devices.get_mut(&raw)) {
            open.last_refusal.clear();
            self.refusal_notes = self.refusal_notes.wrapping_add(1);
        }
    }

    /// **The open device a word names**, if its handle resolves to one ([`DeviceNamedBy`]).
    pub(crate) fn device_named(&self, names: DeviceNamedBy) -> Option<u64> {
        match names {
            // a workspace that names the model holds its device too: a word naming a model no
            // longer resident still sets the record of the device its workspace was attached on
            DeviceNamedBy::Model(raw) => self
                .device_of_model(raw)
                .or_else(|| self.graphs.device_of_model(raw))
                .or_else(|| {
                    self.workspaces
                        .values()
                        .find(|record| record.model == Some(raw))
                        .map(|record| record.device)
                }),
            DeviceNamedBy::Device(device) => self.open_device_raw(device),
            DeviceNamedBy::Executable(executable) => self.device_of_executable(executable),
            DeviceNamedBy::Workspace(workspace) => self
                .workspaces
                .get(&workspace.0.raw)
                .map(|record| record.device)
                .or_else(|| self.graphs.device_of_workspace(workspace.0.raw)),
            DeviceNamedBy::Queue(queue) => {
                self.queues.get(&queue.0.raw).map(|record| record.device)
            }
        }
    }

    /// **Runs one word and sets its device's group 39 record from its outcome** (ABI 42, the
    /// coordinator's routing rule of 2026-11-19): the device the word names is resolved before the
    /// word (a release still finds the device of what it releases) and again after where it was
    /// not yet known; a refusal the word did not note itself is noted there, its own record or
    /// none ([`DeviceRefusalRecord::note`](tenta_device::plugin::refusal::DeviceRefusalRecord::note)),
    /// and a word that chose its record (a miss answered `OK`, a worded `UNSUPPORTED`) keeps it.
    /// An answer is unchanged. Every table word that reaches the executor and names a device goes
    /// through this ([`super::tables`]' `on_model` and `on_state`, held by
    /// `every_table_word_that_names_a_device_notes_its_refusal`).
    pub(crate) fn word_noted<T>(
        &mut self,
        names: DeviceNamedBy,
        word: impl FnOnce(&mut Self) -> AmdPluginResult<T>,
    ) -> AmdPluginResult<T> {
        let before = self.device_named(names);
        let notes = self.refusal_notes;
        let result = word(self);
        if let Err(refusal) = &result
            && self.refusal_notes == notes
        {
            let device = before.or_else(|| self.device_named(names));
            self.note_refusal(device, refusal);
        }
        result
    }

    /// [`Self::note_refusal`] for a word's whole result: a refusal is noted, and the result is
    /// answered unchanged.
    pub(crate) fn noted<T>(
        &mut self,
        device: Option<u64>,
        result: AmdPluginResult<T>,
    ) -> AmdPluginResult<T> {
        if let Err(refusal) = &result {
            self.note_refusal(device, refusal);
        }
        result
    }

    /// Records a refusal that crosses as `UNSUPPORTED` without an [`AmdPluginRefusal`] (a
    /// precision plan's or a tensor placement's required entry this backend does not compute):
    /// the code its words name, else `fallback`.
    pub(crate) fn note_unsupported(
        &mut self,
        device: Option<u64>,
        fallback: u32,
        why: &dyn std::fmt::Display,
    ) {
        if let Some(open) = device.and_then(|raw| self.devices.get_mut(&raw)) {
            open.last_refusal.note_text(fallback, why);
            self.refusal_notes = self.refusal_notes.wrapping_add(1);
        }
    }

    /// **An import word's outcome on its model's device** (ABI 42 group 39, groups 28, 30, 43 and 44):
    /// a refusal is noted as every word's is, a miss answered `OK` notes the record it carries
    /// ([`super::import_miss`]), and a word that lands, hits or answers nothing yet leaves the record
    /// as it was. The host reads the record right after an import misses, so a miss never leaves an
    /// earlier word's record standing for its own.
    pub(crate) fn noted_import<T>(
        &mut self,
        raw: u64,
        answered: AmdPluginResult<(T, Option<AmdPluginRefusal>)>,
    ) -> AmdPluginResult<T> {
        let device = self.device_of_model(raw);
        match answered {
            Ok((answer, miss)) => {
                if let Some(miss) = &miss {
                    self.note_refusal(device, miss);
                }
                Ok(answer)
            }
            Err(refusal) => {
                self.note_refusal(device, &refusal);
                Err(refusal)
            }
        }
    }

    /// The raw device handle a model load belongs to, a decoder's or a tensor graph's, if the
    /// handle names one.
    pub(crate) fn device_of_load(&self, load: ModelLoadHandle) -> Option<u64> {
        self.loads
            .get(&load.0.raw)
            .map(|pending| pending.device)
            .or_else(|| self.graphs.device_of_load(load))
    }

    /// [`Self::noted`] for a tensor-graph word's result (`plugin::graph`'s own refusal type, whose
    /// facts `plugin::reason` gives the shared record).
    pub(crate) fn noted_graph<T>(
        &mut self,
        device: Option<u64>,
        result: Result<T, super::graph::CardGraphError>,
    ) -> Result<T, super::graph::CardGraphError> {
        if let Err(error) = &result
            && let Some(open) = device.and_then(|raw| self.devices.get_mut(&raw))
        {
            open.last_refusal.note(error);
            self.refusal_notes = self.refusal_notes.wrapping_add(1);
        }
        result
    }

    /// The raw device handle a resident model, drafter, voice or workspace's model belongs to.
    pub(crate) fn device_of_model(&self, model: u64) -> Option<u64> {
        self.models
            .get(&model)
            .map(|loaded| loaded.device)
            .or_else(|| self.drafters.get(&model).map(|drafter| drafter.device))
            .or_else(|| self.voices.get(&model).map(|voice| voice.device))
    }

    /// The raw device handle an executable was compiled on.
    pub(crate) fn device_of_executable(&self, executable: ExecutableHandle) -> Option<u64> {
        self.executables
            .get(&executable.0.raw)
            .map(|record| record.device)
    }

    /// The raw of `device` when it is an open device of this incarnation.
    pub(crate) fn open_device_raw(&self, device: DeviceHandle) -> Option<u64> {
        self.device_raw(device).ok()
    }

    // ---- tensor graphs (TF-P02-080 S6-AMD-2): what `plugin::graph` reads -----------------------

    /// The draining gate, for a graph word.
    pub(crate) fn graph_admit(&self, function: GroupFunction) -> AmdPluginResult<()> {
        self.admit_call(function)
    }

    /// The raw handle and the security envelope of an open device, fenced.
    pub(crate) fn graph_device(
        &self,
        device: DeviceHandle,
    ) -> AmdPluginResult<(u64, SecurityEnvelope)> {
        let raw = self.device_raw(device)?;
        let opened = self
            .devices
            .get(&raw)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device))?;
        Ok((raw, opened.security))
    }

    /// The card's context, opened on first use, as an owned clone a graph load allocates through.
    pub(crate) fn graph_context(&mut self) -> AmdPluginResult<NativeContext> {
        self.context().cloned()
    }

    /// **The checks `begin_model_load` makes before its first allocation, for a graph load**: the
    /// card the device record names is the card the context is open on (ADR-0034 D-4), and the
    /// process's event page is on it (ADR-0033).
    pub(crate) fn graph_admit_card(
        &mut self,
        device: u64,
        context: &NativeContext,
    ) -> AmdPluginResult<()> {
        let asked = self
            .devices
            .get(&device)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device))?
            .physical;
        Self::admit_model_card(asked, u64::from(context.gpu_id()), &context.profile().bdf)?;
        Self::admit_event_page(context)
    }

    /// A fresh raw handle number and this incarnation's generation.
    pub(crate) fn graph_raw(&mut self) -> (u64, u64) {
        self.raw()
    }

    /// The graph loads.
    pub(crate) const fn graphs(&self) -> &crate::plugin::graph::CardGraphs {
        &self.graphs
    }

    /// The graph loads, to change.
    pub(crate) fn graphs_mut(&mut self) -> &mut crate::plugin::graph::CardGraphs {
        &mut self.graphs
    }

    // ---- lifecycle ---------------------------------------------------------------------------

    /// Moves the backend to a phase the core named, through the ABI.
    ///
    /// **One function, four transitions, and it is what closed `abi-gaps.md` G3.** The four
    /// transitions existed and none of them crossed: the phase was core-side state a plugin was
    /// never told about, so it could not refuse work "because it is draining" — it did not know.
    ///
    /// `Active` is refused: it is where a backend starts and there is no way back to it. A phase
    /// out of order is refused by the lifecycle itself, which is where that rule already lived.
    pub fn set_lifecycle_phase(
        &mut self,
        backend: BackendHandle,
        phase: LifecyclePhase,
    ) -> AmdPluginResult<()> {
        self.resolve_backend(backend)?;
        // **The phase is the incarnation's, and so is what `Released` takes.** One backend of
        // several cannot drain, quiesce or release the others' devices on their behalf, so a
        // transition is refused until it is the only backend left.
        if self.backends.len() > 1 {
            return Err(AmdPluginRefusal::StillHeld(AmdHandleKind::Backend));
        }
        match phase {
            LifecyclePhase::Active => Err(AmdPluginRefusal::LifecycleOutOfOrder),
            LifecyclePhase::Draining => self.begin_draining(),
            LifecyclePhase::Quiesced => self.quiesce(),
            LifecyclePhase::Released => self.release_devices(),
            LifecyclePhase::Detached => self.detach(),
            // `LifecyclePhase` is `#[non_exhaustive]`, so a phase added to the ABI reaches a
            // backend built against an older one. Refusing is the only honest answer: this build
            // cannot know what it would owe.
            _ => Err(AmdPluginRefusal::LifecycleOutOfOrder),
        }
    }

    /// Where the backend is in its life.
    #[must_use]
    pub fn phase(&self) -> LifecyclePhase {
        self.lifecycle.phase()
    }

    /// The generation every handle this backend issues carries.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Marks the backend draining. Nothing new is admitted from here.
    pub fn begin_draining(&mut self) -> AmdPluginResult<()> {
        self.lifecycle
            .begin_draining()
            .map_err(|_| AmdPluginRefusal::LifecycleOutOfOrder)
    }

    /// Declares the backend quiesced, which is only true when nothing is outstanding.
    pub fn quiesce(&mut self) -> AmdPluginResult<()> {
        if let Some((held, _)) = self.lifecycle.held().first_held() {
            return Err(AmdPluginRefusal::StillHeld(match held {
                ActiveResource::Request => AmdHandleKind::Backend,
                _ => AmdHandleKind::Allocation,
            }));
        }
        self.lifecycle
            .quiesce()
            .map_err(|_| AmdPluginRefusal::LifecycleOutOfOrder)
    }

    /// Releases the devices this backend opened.
    ///
    /// The allocations go with them, and they go first. Dropping a `MemoryBuffer` makes no syscall:
    /// it parks the allocation with the card's retention owner (ADR-0032). So the context is taken
    /// after the map is cleared and the owner is asked to retire what is parked, now, rather than at
    /// the next allocation on the card. Every drain outcome continues: a card that is not quiescent,
    /// or a unit quarantined on an uncertain reply, keeps its memory retained and charged in the
    /// owner, which is where the retention report reads it.
    ///
    /// **The `Ok` is a lifecycle transition and nothing more.** It is not retirement evidence; only
    /// a completed drain that counts a unit is.
    pub fn release_devices(&mut self) -> AmdPluginResult<()> {
        if self
            .source_registrations
            .iter()
            .flatten()
            .any(|original| original.native_borrow)
        {
            return Err(AmdPluginRefusal::StillHeld(AmdHandleKind::Device));
        }
        self.lifecycle
            .release_devices()
            .map_err(|_| AmdPluginRefusal::LifecycleOutOfOrder)?;
        self.allocations.clear();
        // A graph load's buffers and queue park with the retention owner like every allocation.
        self.graphs = crate::plugin::graph::CardGraphs::default();
        if let Some(context) = self.context.take() {
            match context.retention().retire_parked() {
                DrainOutcome::NothingParked
                | DrainOutcome::NotQuiescent { .. }
                | DrainOutcome::Completed { .. } => {}
            }
        }
        self.outstanding_bytes = 0;
        self.devices.clear();
        self.executables.clear();
        self.live_executions.clear();
        Ok(())
    }

    /// Detaches. The library may be unloaded after this and not before.
    pub fn detach(&mut self) -> AmdPluginResult<()> {
        if self.outstanding_device_lists > 0 {
            return Err(AmdPluginRefusal::StillHeld(AmdHandleKind::Device));
        }
        self.lifecycle
            .detach()
            .map_err(|_| AmdPluginRefusal::LifecycleOutOfOrder)
    }

    /// Whether the library may be unloaded now.
    #[must_use]
    pub const fn may_unload(&self) -> bool {
        self.lifecycle.may_unload()
    }

    /// How many resources of one kind are still outstanding.
    #[must_use]
    pub fn held(&self, kind: ActiveResource) -> usize {
        self.lifecycle.held().count(kind)
    }

    // ---- core --------------------------------------------------------------------------------

    /// Creates the backend, or refuses the create info.
    pub fn create(&mut self, info: &BackendCreateInfo) -> AmdPluginResult<BackendHandle> {
        self.admit_call(GroupFunction::Create)?;
        // **Several backends, one generation.** This plugin's device context is a process-global,
        // and a create that re-stamped the generation would fence every handle a live backend
        // still holds — including the `free` that gives its memory back, so the drain could never
        // finish. So a create naming another generation while a backend is live is refused, and one
        // naming the live generation joins it: each execution resource bundle owns its own backend
        // and device over the one card (ADR-0026 gives every bundle its parents exactly once), which
        // is how one process holds one serving executor per resident model.
        if !self.backends.is_empty() && u64::from(info.generation) != self.generation {
            return Err(AmdPluginRefusal::StillHeld(AmdHandleKind::Backend));
        }
        if info.struct_size != std::mem::size_of::<BackendCreateInfo>() {
            return Err(AmdPluginRefusal::MalformedStruct("BackendCreateInfo"));
        }
        if info.abi_version != tenta_device::plugin::version::PLUGIN_ABI_VERSION {
            return Err(AmdPluginRefusal::MalformedStruct(
                "BackendCreateInfo.abi_version",
            ));
        }
        if info.security.security_context == 0 || info.security.tenant == 0 {
            return Err(AmdPluginRefusal::MissingIdentity);
        }
        self.generation = u64::from(info.generation);
        let (raw, generation) = self.raw();
        let handle = BackendHandle::new(raw, generation);
        self.backends.insert(raw, handle);
        Ok(handle)
    }

    /// Gives the backend handle back.
    pub fn destroy(&mut self, backend: BackendHandle) -> AmdPluginResult<()> {
        self.resolve_backend(backend)?;
        // Only what this backend opened holds it up; another live backend's devices and
        // executables are neither in its way nor taken with it.
        let raw = backend.0.raw;
        if self.devices.values().any(|open| open.backend == raw) {
            return Err(AmdPluginRefusal::StillHeld(AmdHandleKind::Device));
        }
        if self
            .executables
            .values()
            .any(|executable| executable.backend == raw)
        {
            return Err(AmdPluginRefusal::StillHeld(AmdHandleKind::Executable));
        }
        self.backends.remove(&raw);
        Ok(())
    }

    /// Enumerates the devices of this host, as this backend's discovery reads them.
    ///
    /// The descriptor handed back points into `probe_list`, which is not resized while a descriptor
    /// is outstanding — the ABI's ownership rule is that the buffer stays valid until
    /// `free_device_list`.
    pub fn probe(&mut self, backend: BackendHandle) -> AmdPluginResult<&[DeviceEntryRepr]> {
        self.admit_call(GroupFunction::Probe)?;
        self.resolve_backend(backend)?;
        if self.outstanding_device_lists == 0 {
            // Enumerating a card the environment did not name would be answering a question about
            // silicon this process was never told about, so an unreadable selector is refused here
            // as well. The environment names the card by PCI address; its `gpu_id` is what the KFD
            // topology reports for that address now (ADR-0030 point 6). A host whose topology has
            // no node at that address has no such device, and the list is empty rather than an id
            // nobody read; a topology that cannot be read is refused.
            let card = running_card();
            self.probe_list = match crate::discovery::locate(card) {
                Ok(node) => vec![Self::entry(u64::from(node.gpu_id))],
                Err(
                    crate::discovery::DiscoveryError::CardNotFound { .. }
                    | crate::discovery::DiscoveryError::CardAbsent { .. },
                ) => Vec::new(),
                Err(error) => return Err(AmdPluginRefusal::Device(error.to_string())),
            };
        }
        self.outstanding_device_lists = self.outstanding_device_lists.saturating_add(1);
        Ok(&self.probe_list)
    }

    /// Gives one device list back.
    pub fn free_device_list(&mut self, backend: BackendHandle) -> AmdPluginResult<()> {
        self.admit_call(GroupFunction::FreeDeviceList)?;
        self.resolve_backend(backend)?;
        if self.outstanding_device_lists == 0 {
            return Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device));
        }
        self.outstanding_device_lists -= 1;
        Ok(())
    }

    /// One device entry, as it crosses.
    fn entry(physical: u64) -> DeviceEntryRepr {
        let mut kind = [0_u8; 32];
        if let Some(slot) = kind.get_mut(..AMD_ADAPTER_PATH_KIND.len()) {
            slot.copy_from_slice(AMD_ADAPTER_PATH_KIND);
        }
        DeviceEntryRepr {
            physical_device: physical,
            adapter_instance: 1,
            adapter_path_kind: kind,
            adapter_path_kind_len: u32::try_from(AMD_ADAPTER_PATH_KIND.len()).unwrap_or(0),
            adapter_path_version: AMD_ADAPTER_PATH_VERSION,
        }
    }

    /// Opens the device this process runs work on.
    ///
    /// The `physical` argument is checked rather than obeyed. `ADR-0003` records with seventeen
    /// interleaved runs that the first R9700 of this host faults and the second does not, and the
    /// environment — not the caller — names which one this process acquired. A caller asking for the
    /// other one is refused; serving it on the card the environment chose would be a fallback, and
    /// serving it on the card it asked for would be work on silicon this process never admitted.
    ///
    /// That resolution is [`running_card`], which refuses a selector it cannot read. It matters most
    /// on the no-context path below, where the environment is the only thing still saying which card
    /// this process is about: defaulting there would open a device on a guess.
    pub fn open_device(
        &mut self,
        backend: BackendHandle,
        physical: u64,
        security: SecurityEnvelope,
    ) -> AmdPluginResult<DeviceHandle> {
        self.admit_call(GroupFunction::OpenDevice)?;
        self.resolve_backend(backend)?;
        if security.security_context == 0 || security.tenant == 0 {
            return Err(AmdPluginRefusal::MissingIdentity);
        }
        Self::admit_single_context(self.devices.values().map(|open| &open.security), security)?;
        let running = match self.context() {
            Ok(context) => u64::from(context.gpu_id()),
            // No context is open, so the environment is asked in the shape that refuses rather than
            // the shape that defaults: a default here is a device opened on a guess about silicon.
            // The card's `gpu_id` is the one the topology reports for its PCI address now.
            Err(_) => u64::from(
                crate::discovery::locate(running_card())
                    .map_err(|error| AmdPluginRefusal::Device(error.to_string()))?
                    .gpu_id,
            ),
        };
        // **Either card of this machine may be opened** (ADR-0034 group 23): a model spanned
        // across both runs a stage on each. A `physical` that names neither is still refused.
        if physical != running && Self::located_card(physical).is_none() {
            return Err(AmdPluginRefusal::WrongPhysicalDevice {
                asked: physical,
                running,
            });
        }
        self.admit(ActiveResource::Lease)?;
        let (raw, generation) = self.raw();
        self.devices.insert(
            raw,
            OpenDevice {
                physical,
                security,
                backend: backend.0.raw,
                last_refusal: tenta_device::plugin::refusal::DeviceRefusalRecord::new(),
            },
        );
        Ok(DeviceHandle::new(raw, generation))
    }

    /// Refuses a device asked for by a security context this process is not already holding for.
    ///
    /// A free function over the envelopes rather than a line inside [`AmdBackend::open_device`],
    /// because the isolation rule is the thing a test has to be able to reach without a card in the
    /// machine.
    pub fn admit_single_context<'envelope>(
        open: impl Iterator<Item = &'envelope SecurityEnvelope>,
        asked: SecurityEnvelope,
    ) -> AmdPluginResult<()> {
        for held in open {
            if held.security_context != asked.security_context {
                return Err(AmdPluginRefusal::CrossContext {
                    open: held.security_context,
                    asked: asked.security_context,
                });
            }
        }
        Ok(())
    }

    /// The security envelope a device was opened under.
    ///
    /// Invariant 18 says the context and the tenant survive every handle resolution; this is what
    /// makes "survive" something a caller can compare rather than a sentence in a doc comment.
    pub fn device_security(&self, device: DeviceHandle) -> AmdPluginResult<SecurityEnvelope> {
        let raw = self.device_raw(device)?;
        self.devices
            .get(&raw)
            .map(|open| open.security)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device))
    }

    pub fn install_source_parent(
        &mut self,
        device: DeviceHandle,
        endpoint: &tenta_device::plugin::repr::SourceParentEndpoint,
        context: &tenta_device::plugin::repr::SourceOperationContext,
    ) -> AmdPluginResult<()> {
        let function = GroupFunction::InstallSourceParent;
        self.admit_call(function)?;
        self.device_raw(device)?;
        if self
            .source_registrations
            .iter()
            .flatten()
            .any(|original| original.device == device)
        {
            return Err(AmdPluginRefusal::StillHeld(AmdHandleKind::Device));
        }
        let index = self
            .source_registrations
            .iter()
            .position(Option::is_none)
            .ok_or(AmdPluginRefusal::StillHeld(AmdHandleKind::Device))?;
        let mut original = NativeSourceRegistration {
            device,
            context: std::sync::atomic::AtomicPtr::new(endpoint.context),
            callback: endpoint.callback,
            installation: *context,
            native_borrow: false,
            first_cause: None,
        };
        let validation = endpoint.admit_for_installation(context, function);
        let refused = validation.is_err();
        match validation {
            Ok(()) => original.native_borrow = true,
            Err(cause) => original.first_cause = Some(cause),
        }
        self.source_registrations[index] = Some(original);
        if refused {
            return Err(AmdPluginRefusal::MalformedStruct("SourceParentEndpoint"));
        }
        Ok(())
    }

    /// Closes a device, refusing while it still owns memory.
    ///
    /// A freed allocation has been given back and does not count as ownership, which is the rule the
    /// CPU backend's `close_device` states with the same filter — so a device whose only remaining
    /// records are freed ones closes cleanly. Those records are still resident (see
    /// [`Self::free`]); they are parked with the backend's [`Self::release_devices`], not with the
    /// device, and retired only by the drain that call runs or a later allocation on the card.
    pub fn close_device(&mut self, device: DeviceHandle) -> AmdPluginResult<()> {
        self.admit_call(GroupFunction::CloseDevice)?;
        let raw = self.device_raw(device)?;
        if self
            .allocations
            .values()
            .any(|allocation| allocation.device == raw && !allocation.freed)
        {
            return Err(AmdPluginRefusal::StillHeld(AmdHandleKind::Allocation));
        }
        // A graph load holds the device until both its handles are released (S6-AMD-2).
        if self.graphs.device_holds_loads(raw) {
            return Err(AmdPluginRefusal::StillHeld(AmdHandleKind::Device));
        }
        // **Closing the device retires its native source borrow** (proposed 2026-10-03 ADR-0035
        // amendment). This backend enters the installed endpoint only inside a host-entered
        // synchronous model call, and this close is itself host-entered under the plugin lock, so
        // no callback through the borrowed endpoint can be active here; the record is dropped with
        // the device it named, and the borrowed pointer is never read again.
        for original in &mut self.source_registrations {
            if original
                .as_ref()
                .is_some_and(|original| original.device == device)
            {
                *original = None;
            }
        }
        self.devices.remove(&raw);
        self.retire(ActiveResource::Lease);
        Ok(())
    }

    /// The descriptor of an open device.
    pub fn descriptor(&mut self, device: DeviceHandle) -> AmdPluginResult<DeviceEntryRepr> {
        self.admit_call(GroupFunction::GetDescriptor)?;
        let raw = self.device_raw(device)?;
        let physical = self
            .devices
            .get(&raw)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device))?
            .physical;
        Ok(Self::entry(physical))
    }

    /// The PCI address of the retained native context an open device handle belongs to (ADR-0031).
    ///
    /// **It reads the retained context and nothing else.** It never calls [`Self::context`], which
    /// opens a context on first use, nor [`NativeContext::open_primary`], `discovery::probe`,
    /// `discovery::locate` or [`running_card`]. The receiver is `&self`, so opening a
    /// context here does not compile.
    ///
    /// The handle is validated before the context is looked at, so a stale or unknown handle is
    /// never reported as "no identity". With no retained context the answer is
    /// [`IdentityUnavailable::NoRetainedContext`] (`INVALID`, unfenced); a later call on the same
    /// handle may succeed once a context exists. A retained context whose `gpu_id` is not the one
    /// the handle was opened on — for example one opened lazily by `alloc` after a driver rebind
    /// renumbered the topology — is an invariant break (`DEVICE_LOST`), not a missing identity; see
    /// [`identity::report_from_profile`] for every check and its order.
    pub fn opened_device_identity(
        &self,
        device: DeviceHandle,
    ) -> AmdPluginResult<OpenedDeviceIdentityReport> {
        self.admit_call(GroupFunction::GetOpenedDeviceIdentity)?;
        let raw = self.device_raw(device)?;
        let opened = self
            .devices
            .get(&raw)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device))?;
        let Some(primary) = self.context.as_ref() else {
            return Err(AmdPluginRefusal::OpenedIdentityUnavailable(
                IdentityUnavailable::NoRetainedContext,
            ));
        };
        // **The retained context of the card the device names** (ADR-0061 prerequisite P1): the
        // primary one, or another card's that a load, a span or a placement reading opened and
        // retained. A device of a card no retained context is open on answers the primary card's
        // profile, which `report_from_profile` refuses as the mismatch it is.
        let context = self
            .peer_contexts
            .get(&opened.physical)
            .filter(|_| u64::from(primary.gpu_id()) != opened.physical)
            .unwrap_or(primary);
        identity::report_from_profile(context.profile(), opened.physical)
    }

    // ---- placement capabilities (ADR-0039, group 18) ------------------------------------------

    /// **What the card is, for placement** — its two tiers, the granule, the page and the headroom
    /// the engines' fits read, and a pool block's positions. See `plugin::placement`.
    ///
    /// Opens the card's context on first use, as `alloc` does: the reading is of the card this
    /// process serves on, before any model is loaded on it. The handle is validated first, so an
    /// unknown handle is never answered with a figure.
    pub fn placement_capabilities(
        &mut self,
        device: DeviceHandle,
    ) -> AmdPluginResult<tenta_device::plugin::repr::PlacementCapabilitiesRepr> {
        self.admit_call(GroupFunction::GetPlacementCapabilities)?;
        let physical = self.device_physical(device)?;
        // The card this device names, which is not the primary one for a span's later stages.
        let card = self.context_for(physical)?;
        // what this process released reaches the card before the host plans against it
        crate::kernels::chunk::settle_card(&card);
        crate::plugin::placement::capabilities(&card)
    }

    /// **ABI 19: which key and value cache pairs this board computes** — its catalogue's. Reads
    /// no card.
    pub fn cache_encodings(
        &mut self,
        device: DeviceHandle,
    ) -> AmdPluginResult<tenta_device::plugin::repr::CacheEncodingRowRepr> {
        self.admit_call(GroupFunction::GetCacheEncodings)?;
        self.device_raw(device)?;
        Ok(crate::plugin::placement::cache_encodings())
    }

    /// **What one pool block costs in an encoding pair, for a shape.** A pure function of the
    /// shape and the pair: it reads no card, so it opens no context.
    pub fn kv_block_bytes(
        &mut self,
        device: DeviceHandle,
        shape: &tenta_device::plugin::repr::ModelShapeRepr,
        key_encoding: u32,
        value_encoding: u32,
    ) -> AmdPluginResult<tenta_device::plugin::repr::KvBlockBytesRepr> {
        self.admit_call(GroupFunction::GetKvBlockBytes)?;
        self.device_raw(device)?;
        crate::plugin::placement::kv_block_bytes(shape, key_encoding, value_encoding)
    }

    /// **The working set the engine that runs `shape` opens on this card.** It reads the card's
    /// memory total off the retained context, which a bidirectional encoder's pass is held to an
    /// eighth of (`kernels::schedule::pass_tokens`), so it opens the context on first use.
    pub fn working_set_bytes(
        &mut self,
        device: DeviceHandle,
        shape: &tenta_device::plugin::repr::ModelShapeRepr,
        seats: u64,
        positions: u64,
        chunk_tokens: u64,
    ) -> AmdPluginResult<tenta_device::plugin::repr::WorkingSetRepr> {
        self.admit_call(GroupFunction::WorkingSetBytes)?;
        let physical = self.device_physical(device)?;
        let context = &self.context_for(physical)?;
        let card_total = context.memory_totals().device_total;
        crate::plugin::placement::working_set(shape, seats, positions, chunk_tokens, card_total)
    }

    /// **What a window of `slots` staging slots costs for `shape`, and what of `manifest`'s arena
    /// never streams** (ADR-0040): arithmetic over the shape and this backend's row formats and
    /// granule, and the manifest's tail. It reads no device, so it is answered in every phase, and
    /// it opens no context.
    pub fn streaming_window_bytes(
        &mut self,
        device: DeviceHandle,
        shape: &tenta_device::plugin::repr::ModelShapeRepr,
        manifest: &[u8],
        manifest_hash: ContentHashRepr,
        slots: u64,
    ) -> AmdPluginResult<tenta_device::plugin::repr::StreamingWindowRepr> {
        self.admit_call(GroupFunction::StreamingWindowBytes)?;
        self.device_raw(device)?;
        if shape
            .admit_nemochonk(GroupFunction::StreamingWindowBytes)
            .is_ok()
        {
            return Err(AmdPluginRefusal::PlacementUnanswered(
                "NemoChonk Nano holds every weight on its two cards and streams none".to_owned(),
            ));
        }
        let resident =
            crate::plugin::resident::resident_bytes_of_manifest(manifest, manifest_hash)?;
        crate::plugin::placement::streaming_window(shape, slots, resident)
    }

    /// What this device declares, as the blob the registry compares against the tables.
    pub fn capabilities(
        &mut self,
        device: DeviceHandle,
        predicates: u128,
        scopes: u32,
    ) -> AmdPluginResult<CapabilityBlobRepr> {
        self.admit_call(GroupFunction::GetCapabilities)?;
        self.device_raw(device)?;
        Ok(CapabilityBlobRepr::new(predicates, scopes))
    }

    // ---- memory ------------------------------------------------------------------------------

    /// Whether an allocation of this size fits the limits this backend declared.
    ///
    /// A free function of the state rather than a line inside [`AmdBackend::alloc`], because the
    /// declared limits are the thing a test has to be able to reach without a card in the machine.
    pub fn admit_allocation_bytes(&self, bytes: u64) -> AmdPluginResult<()> {
        if bytes == 0 || bytes > AMD_MAX_ALLOCATION_BYTES {
            return Err(AmdPluginRefusal::BeyondDeclaredLimit {
                asked: bytes,
                limit: AMD_MAX_ALLOCATION_BYTES,
            });
        }
        let total = self.outstanding_bytes.saturating_add(bytes);
        if total > AMD_TOTAL_MEMORY_BYTES {
            return Err(AmdPluginRefusal::BeyondDeclaredLimit {
                asked: total,
                limit: AMD_TOTAL_MEMORY_BYTES,
            });
        }
        Ok(())
    }

    /// Allocates an ABI allocation through KFD, **in host memory** (or plain host memory if
    /// headless).
    ///
    /// **Host memory, because nothing on the card ever reads or writes one.** Every access this
    /// backend makes to an ABI allocation is a host copy: `copy_from_host`, `copy_to_host`,
    /// `copy`, `read_inputs` of an execute's payload, and the logits rows `execute` and
    /// `decode_batched` write. No kernel is ever handed an allocation's address — the engines own
    /// their weights, caches and logits buffers themselves. So `MemoryKind::HostData` (GTT) is the
    /// fact about this backend and not a placement guess, and it is the kind the engines' own
    /// decode logits already live in. It was `DeviceData` (VRAM behind the BAR), and a host read of
    /// that runs at 22–43 MB/s: the logits read-back of one decode step cost 2.6 ms (Bielik) to
    /// 80 ms (Qwen, eight rows), which was the whole of the adapter's decode gap (ADR-0034 Stage 3
    /// S1). The card's resident ledger charges each allocation to the side its kind names, so these
    /// count as host memory there and never as card memory; `AMD_TOTAL_MEMORY_BYTES` bounds what
    /// this exposure holds outstanding, which is now host memory pinned for the card.
    ///
    /// **The host-backed arm does not tell apart the causes of a failed `context()`.** A host with no
    /// card, which is what it is written for, and a card that will not open both land here, on host
    /// memory, with no refusal and no record of which cause it was. This arm is reached only with a
    /// device handle, and [`AmdBackend::open_device`] is the only production writer of one. So what
    /// is left is a conflation
    /// worth naming and a behaviour change to separate it, which is why it is named here rather than
    /// made.
    pub fn alloc(&mut self, device: DeviceHandle, bytes: u64) -> AmdPluginResult<u64> {
        self.admit_call(GroupFunction::Alloc)?;
        let owner = self.device_raw(device)?;
        let physical = self.device_physical(device)?;
        self.admit_allocation_bytes(bytes)?;
        let held = self.outstanding_bytes;
        // **On the card the device names** (ADR-0034 group 23): the primary card's context, or
        // the other card's — and a device naming no card of this machine is refused.
        let (buffer, host_buffer) = if self.context().is_ok() {
            let card = self.context_for(physical)?;
            // the memory API's class on the card's ledger (ADR-0069 step 2a): host memory, so no
            // card byte moves
            let buf = MemoryBuffer::allocate(&card, bytes, MemoryKind::HostData)
                .map_err(|error| allocation_refusal(&error, held, bytes))?
                .held_as(crate::memory::ChargedAs::Ordinary);
            (Some(buf), None)
        } else {
            let len =
                usize::try_from(bytes).map_err(|_| AmdPluginRefusal::BeyondDeclaredLimit {
                    asked: bytes,
                    limit: AMD_MAX_ALLOCATION_BYTES,
                })?;
            (None, Some(vec![0_u8; len]))
        };
        self.admit(ActiveResource::Lease)?;
        let (raw, _) = self.raw();
        self.outstanding_bytes = self.outstanding_bytes.saturating_add(bytes);
        self.allocations.insert(
            raw,
            SharedAllocation {
                buffer,
                host_buffer,
                device: owner,
                bytes,
                freed: false,
            },
        );
        Ok(raw)
    }

    /// Frees one allocation, zeroing it so nothing that comes later can read what it held.
    ///
    /// The record stays in the map, marked freed, and that is deliberately the shape the CPU
    /// backend's `free` has. The rule is about *bytes* — nothing that comes later can read what the
    /// allocation held — so bytes are what [`Self::freed_allocation_bytes`] reads back to check it,
    /// and a record that vanished at free time would leave the rule with a `freed: true` flag as its
    /// only witness.
    ///
    /// Two things follow, and both are the price of that observability rather than an oversight.
    /// Retention: the bytes stay resident until [`Self::release_devices`] clears this map, which
    /// parks every record with the card's retention owner and then asks it to retire them, so on a
    /// carded host a freed allocation holds its mapping for the life of the device and not for the
    /// life of the allocation. Returning `OK` here is not retirement evidence (ADR-0032). Accounting: `outstanding_bytes` falls
    /// by the freed size, so what [`Self::admit_allocation_bytes`] bounds against
    /// `AMD_TOTAL_MEMORY_BYTES` is what has *not been given back* — the same separation the CPU
    /// backend keeps between `live_allocation_bytes` and its retained records, and the reason the
    /// cap stays honest while the records stay readable.
    pub fn free(&mut self, device: DeviceHandle, allocation: u64) -> AmdPluginResult<()> {
        self.admit_call(GroupFunction::Free)?;
        let owner = self.device_raw(device)?;
        let record = self
            .allocations
            .get_mut(&allocation)
            .filter(|record| record.device == owner && !record.freed)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Allocation))?;
        if let Some(host) = &mut record.host_buffer {
            host.fill(0);
        }
        if let Some(buffer) = &mut record.buffer {
            // The mapping is still live, so the zeroing is a plain write over it, a mebibyte at a
            // time rather than a buffer the size of the whole allocation.
            const CHUNK: u64 = 1024 * 1024;
            let zeros = vec![0_u8; CHUNK as usize];
            let mut at = 0_u64;
            while at < record.bytes {
                let len = CHUNK.min(record.bytes - at) as usize;
                buffer
                    .write(at as usize, &zeros[..len])
                    .map_err(|error| device_refusal(&error))?;
                at += len as u64;
            }
        }
        record.freed = true;
        self.outstanding_bytes = self.outstanding_bytes.saturating_sub(record.bytes);
        self.retire(ActiveResource::Lease);
        Ok(())
    }

    /// The bytes one allocation record holds right now, freed or not.
    ///
    /// The observation the CPU backend's `host::allocation_bytes` makes, made here for a record
    /// that may be backed by either kind of memory: the zeroization a freed allocation's
    /// requirement names cannot be checked through the boundary, because a freed allocation is
    /// refused by design, so the record is read directly. A host-backed record is its own bytes; a
    /// device-backed one is read back over the mapping `free` wrote through. `None` is *no such
    /// record*, and a read that fails answers `None` too rather than an empty vector, so a caller
    /// cannot mistake an unreadable allocation for a zeroed one.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn freed_allocation_bytes(&self, allocation: u64) -> Option<Vec<u8>> {
        let record = self.allocations.get(&allocation)?;
        if let Some(host) = &record.host_buffer {
            return Some(host.clone());
        }
        let buffer = record.buffer.as_ref()?;
        let mut bytes = vec![0_u8; usize::try_from(record.bytes).ok()?];
        buffer.read(0, &mut bytes).ok()?;
        Some(bytes)
    }

    /// Copies bytes from one allocation of this device into another.
    ///
    /// Host-mediated, through the two mapped ranges, and complete when the call returns. This is
    /// exactly why [`crate::plugin::capability::amd_capabilities`] leaves `async_copy` false: there
    /// is no asynchronous copy here to declare, and declaring one to reach the queues group would be
    /// a claim about a kernel this card is not allowed to write.
    pub fn copy(
        &mut self,
        device: DeviceHandle,
        from: u64,
        to: u64,
        bytes: u64,
    ) -> AmdPluginResult<EventHandle> {
        self.admit_call(GroupFunction::Copy)?;
        let owner = self.device_raw(device)?;
        let length = usize::try_from(bytes).map_err(|_| AmdPluginRefusal::BeyondDeclaredLimit {
            asked: bytes,
            limit: AMD_MAX_ALLOCATION_BYTES,
        })?;
        let mut staged = vec![0_u8; length];
        {
            let source = self.allocation(from, owner)?;
            Self::admit_range(0, bytes, source.bytes)?;
            if let Some(buf) = &source.buffer {
                buf.read(0, &mut staged)
                    .map_err(|error| device_refusal(&error))?;
            } else if let Some(host) = &source.host_buffer {
                staged.copy_from_slice(&host[..length]);
            }
        }
        let target = self.allocation_mut(to, owner)?;
        Self::admit_range(0, bytes, target.bytes)?;
        if let Some(buf) = &mut target.buffer {
            buf.write(0, &staged)
                .map_err(|error| device_refusal(&error))?;
        } else if let Some(host) = &mut target.host_buffer {
            host[..length].copy_from_slice(&staged);
        }
        Ok(self.completed_event())
    }

    /// The residency transition of an allocation.
    ///
    /// An allocation of this exposure is mapped when it is made and stays mapped until it is freed,
    /// so `make resident` is already true and an eviction has nothing here that could honestly
    /// perform it. A code this build does not define is a refusal, never a default.
    pub fn residency(
        &mut self,
        device: DeviceHandle,
        allocation: u64,
        kind: u32,
    ) -> AmdPluginResult<EventHandle> {
        self.admit_call(GroupFunction::Residency)?;
        let owner = self.device_raw(device)?;
        self.allocation(allocation, owner)?;
        match kind {
            RESIDENCY_MAKE_RESIDENT => Ok(self.completed_event()),
            RESIDENCY_EVICT => Err(AmdPluginRefusal::UnknownRequestKind {
                subject: "residency of an allocation this exposure never evicts",
                raw: kind,
            }),
            other => Err(AmdPluginRefusal::UnknownRequestKind {
                subject: "residency",
                raw: other,
            }),
        }
    }

    /// Imports another path's memory: refused, because there is no import surface here.
    pub fn import_external_memory(
        &mut self,
        device: DeviceHandle,
        _external: u64,
    ) -> AmdPluginResult<u64> {
        self.admit_call(GroupFunction::ImportExternalMemory)?;
        self.device_raw(device)?;
        Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Allocation))
    }

    /// Copies host bytes into an allocation.
    pub fn copy_from_host(
        &mut self,
        device: DeviceHandle,
        allocation: u64,
        offset: u64,
        bytes: &[u8],
    ) -> AmdPluginResult<EventHandle> {
        let whole = tenta_device::hot_trace::Span::inner();
        self.admit_call(GroupFunction::CopyFromHost)?;
        let owner = self.device_raw(device)?;
        let length = bytes.len() as u64;
        let start =
            usize::try_from(offset).map_err(|_| AmdPluginRefusal::RangeOutsideAllocation {
                offset,
                length,
                size: 0,
            })?;
        {
            let target = self.allocation_mut(allocation, owner)?;
            let size = target.bytes;
            Self::admit_range(offset, length, size)?;
            if let Some(buf) = &mut target.buffer {
                buf.write(start, bytes)
                    .map_err(|error| device_refusal(&error))?;
            } else if let Some(host) = &mut target.host_buffer {
                host[start..start + bytes.len()].copy_from_slice(bytes);
            }
        }
        let event = self.completed_event();
        whole.stop(tenta_device::hot_trace::Point::AmdCopyFromHost);
        Ok(event)
    }

    /// Copies bytes of an allocation back to the host.
    pub fn copy_to_host(
        &mut self,
        device: DeviceHandle,
        allocation: u64,
        offset: u64,
        into: &mut [u8],
    ) -> AmdPluginResult<EventHandle> {
        let whole = tenta_device::hot_trace::Span::inner();
        self.admit_call(GroupFunction::CopyToHost)?;
        let owner = self.device_raw(device)?;
        let length = into.len() as u64;
        let start =
            usize::try_from(offset).map_err(|_| AmdPluginRefusal::RangeOutsideAllocation {
                offset,
                length,
                size: 0,
            })?;
        {
            let source = self.allocation(allocation, owner)?;
            let size = source.bytes;
            Self::admit_range(offset, length, size)?;
            // The row copy itself, timed apart from the admission that precedes it: the whole
            // question H2 asks is how much of the ABI path's extra step time is this `memcpy`.
            let bytes = tenta_device::hot_trace::Span::inner();
            if let Some(buf) = &source.buffer {
                buf.read(start, into)
                    .map_err(|error| device_refusal(&error))?;
            } else if let Some(host) = &source.host_buffer {
                into.copy_from_slice(&host[start..start + into.len()]);
            }
            bytes.stop_leg(
                tenta_device::hot_trace::Point::AmdCopyToHostBytes,
                tenta_device::hot_trace::Point::BatchedAmdCopyToHostBytes,
            );
        }
        let event = self.completed_event();
        whole.stop_leg(
            tenta_device::hot_trace::Point::AmdCopyToHost,
            tenta_device::hot_trace::Point::BatchedAmdCopyToHost,
        );
        Ok(event)
    }

    // ---- telemetry and health ----------------------------------------------------------------

    /// The health of an open device.
    pub fn health(&mut self, device: DeviceHandle) -> AmdPluginResult<HealthRepr> {
        self.admit_call(GroupFunction::Health)?;
        self.device_raw(device)?;
        Ok(HealthRepr {
            struct_size: std::mem::size_of::<HealthRepr>(),
            healthy: u32::from(self.lifecycle.phase().accepts_work()),
            incarnation: self.generation,
            reset_count: 0,
        })
    }

    /// **What this backend was told to do to its own answers** (the ABI's wrong-answer
    /// declaration): nothing. No switch of this backend makes an answer wrong on purpose, so the
    /// declaration is `false` and names no probe.
    pub fn wrong_answer_declaration(
        &mut self,
        device: DeviceHandle,
    ) -> AmdPluginResult<(bool, Vec<&'static str>)> {
        self.admit_call(GroupFunction::WrongAnswerProbes)?;
        self.device_raw(device)?;
        Ok(Self::admitted_wrong_answers())
    }

    /// The declaration [`Self::wrong_answer_declaration`] answers, without a device.
    #[must_use]
    pub fn admitted_wrong_answers() -> (bool, Vec<&'static str>) {
        (false, Vec::new())
    }

    /// Accepts a subscription to this device's events.
    ///
    /// This exposure publishes no lifecycle events of its own — every operation it offers completes
    /// inside the call that asked for it — so a subscriber would never be woken. The subscription is
    /// accepted for a device that exists, refused for one that does not and refused while draining,
    /// because the ABI classes `subscribe_events` as new work and a subscription is a callback. That
    /// the ABI gives a backend which publishes no events no way to *say* so is a gap; it is reported
    /// in the card's evidence rather than answered here with a fabricated `OK` on a dead callback.
    pub fn subscribe_events(&mut self, device: DeviceHandle) -> AmdPluginResult<()> {
        self.admit_call(GroupFunction::SubscribeEvents)?;
        self.device_raw(device).map(|_| ())
    }

    // ---- shared ------------------------------------------------------------------------------

    /// The device context this process runs work on, opened on first use.
    fn context(&mut self) -> AmdPluginResult<&NativeContext> {
        if self.context.is_none() {
            let opened = NativeContext::open_primary().map_err(|error| device_refusal(&error))?;
            self.context = Some(opened);
        }
        self.context
            .as_ref()
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device))
    }

    /// The `gpu_id` of the card an open device names.
    fn device_physical(&self, device: DeviceHandle) -> AmdPluginResult<u64> {
        let raw = self.device_raw(device)?;
        self.devices
            .get(&raw)
            .map(|open| open.physical)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device))
    }

    /// **The card a `gpu_id` names on this machine**, as the topology reports it now.
    fn located_card(physical: u64) -> Option<crate::discovery::Device> {
        crate::discovery::Device::ALL.into_iter().find(|device| {
            crate::discovery::locate(*device).is_ok_and(|node| u64::from(node.gpu_id) == physical)
        })
    }

    /// **The context of the card `physical` names**: the primary one when it is that card, and
    /// otherwise the other card's, opened on first use and cached (ADR-0034 group 23).
    pub(crate) fn context_for(&mut self, physical: u64) -> AmdPluginResult<NativeContext> {
        let (context, fresh) = self.context_uncached(physical)?;
        if fresh {
            self.peer_contexts.insert(physical, context.clone());
        }
        Ok(context)
    }

    /// [`Self::context_for`] without caching what it opens: the context, and whether it was
    /// opened by this call (so the caller decides whether to keep it).
    fn context_uncached(&mut self, physical: u64) -> AmdPluginResult<(NativeContext, bool)> {
        let primary = self.context()?.clone();
        if u64::from(primary.gpu_id()) == physical {
            return Ok((primary, false));
        }
        if let Some(context) = self.peer_contexts.get(&physical) {
            return Ok((context.clone(), false));
        }
        let device = Self::located_card(physical).ok_or(AmdPluginRefusal::WrongPhysicalDevice {
            asked: physical,
            running: u64::from(primary.gpu_id()),
        })?;
        let context = NativeContext::open(device).map_err(|error| device_refusal(&error))?;
        if u64::from(context.gpu_id()) != physical {
            return Err(AmdPluginRefusal::WrongPhysicalDevice {
                asked: physical,
                running: u64::from(context.gpu_id()),
            });
        }
        Ok((context, true))
    }

    fn allocation(&self, raw: u64, owner: u64) -> AmdPluginResult<&SharedAllocation> {
        self.allocations
            .get(&raw)
            .filter(|record| record.device == owner && !record.freed)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Allocation))
    }

    fn allocation_mut(&mut self, raw: u64, owner: u64) -> AmdPluginResult<&mut SharedAllocation> {
        self.allocations
            .get_mut(&raw)
            .filter(|record| record.device == owner && !record.freed)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Allocation))
    }

    /// Refuses a range that does not lie inside the allocation it names.
    ///
    /// Public so a test can reach it without a card: the range check is what stands between a
    /// caller's arithmetic and a write through a mapped device pointer, and it is not something to
    /// leave exercised only by the probe.
    pub fn admit_range(offset: u64, length: u64, size: u64) -> AmdPluginResult<()> {
        let end = offset.checked_add(length);
        match end {
            Some(end) if end <= size && length > 0 => Ok(()),
            _ => Err(AmdPluginRefusal::RangeOutsideAllocation {
                offset,
                length,
                size,
            }),
        }
    }

    /// An event that is already complete.
    ///
    /// Every operation this exposure performs finishes inside its own call, so the handle names a
    /// completion that has already happened.
    ///
    /// **It is recorded, not only minted.** Until the queues/events group was offered there was no
    /// `query_event` to ask about one, so `copy`, `residency`, `copy_from_host` and `copy_to_host`
    /// handed out handles nothing could look at — `evidence/TF-P02-028/abi-gaps.md` G11 named that
    /// as the sharpest consequence of the gate it describes. Now every event this backend produces
    /// is one the group can answer for.
    fn completed_event(&mut self) -> EventHandle {
        let (raw, generation) = self.raw();
        // Retired when it is made: these come from operations that admitted no request. Only a
        // submission admits one, and only its event has a retirement to make.
        self.events.retire(raw);
        EventHandle::new(raw, generation)
    }

    /// How many execute events still hold a replay record, over every executable.
    #[cfg(test)]
    pub(crate) fn live_execution_entries(&self) -> usize {
        self.live_executions.len()
    }

    /// How many records the event and replay bookkeeping holds right now: event-ledger entries,
    /// live execute events, and replay records plus watermarks over every executable.
    ///
    /// The figure a long run is bounded by. A test drives thousands of steps and asserts it stays
    /// flat; before ADR-0034 Stage 3 S2a it grew by about four a step.
    #[cfg(test)]
    pub(crate) fn step_bookkeeping_entries(&self) -> usize {
        self.events.entries()
            + self.live_executions.len()
            + self
                .executables
                .values()
                .map(|record| record.executed.len() + record.observed.len())
                .sum::<usize>()
    }

    // ---- queues and events -------------------------------------------------------------------

    /// Opens a queue on a device.
    pub fn create_queue(
        &mut self,
        device: DeviceHandle,
        kind: u32,
    ) -> AmdPluginResult<QueueHandle> {
        self.admit_call(GroupFunction::CreateQueue)?;
        let owner = self.device_raw(device)?;
        let (raw, generation) = self.raw();
        self.queues.insert(
            raw,
            QueueRecord {
                device: owner,
                kind,
            },
        );
        Ok(QueueHandle::new(raw, generation))
    }

    /// Closes a queue.
    pub fn destroy_queue(&mut self, queue: QueueHandle) -> AmdPluginResult<()> {
        let raw = self.queue_raw(queue)?;
        self.queues.remove(&raw);
        Ok(())
    }

    /// What a queue was created for.
    ///
    /// The ABI's `kind` is an opaque number this backend does not interpret — there is one kind of
    /// work here and it runs inside the call. It is kept rather than dropped so that a caller can
    /// read back what it asked for, which is what makes the field a record instead of a parameter
    /// nobody looked at.
    pub fn queue_kind(&self, queue: QueueHandle) -> AmdPluginResult<u32> {
        let raw = self.queue_raw(queue)?;
        self.queues
            .get(&raw)
            .map(|record| record.kind)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Queue))
    }

    fn queue_raw(&self, queue: QueueHandle) -> AmdPluginResult<u64> {
        self.fence(queue.generation())?;
        if self.queues.contains_key(&queue.0.raw) {
            return Ok(queue.0.raw);
        }
        Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Queue))
    }

    /// Admits one submission on a queue and answers with the event it completed under.
    ///
    /// **This does not deduplicate, and that is a declaration rather than an omission.** The CPU
    /// backend's `submit` answers a repeated identity with the event it gave the first time,
    /// because it declares an attempt-recovery dedupe level and owes idempotence. This exposure
    /// declares `AttemptRecoveryCapabilities::None` for both query and dedupe — there is no durable
    /// store here to deduplicate against — so `dispatch_deduplicated` is not one of its functions
    /// and a repeated submission is a second submission. Answering the first event again would be
    /// claiming a durability this backend does not have.
    pub fn submit(
        &mut self,
        queue: QueueHandle,
        identity: &BackendSubmitIdentity,
        state_read_leases: &[u64],
    ) -> AmdPluginResult<EventHandle> {
        self.admit_call(GroupFunction::Submit)?;
        let queue_raw = self.queue_raw(queue)?;
        let device = self
            .queues
            .get(&queue_raw)
            .map(|record| record.device)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Queue))?;
        self.admit_identity(device, identity)?;
        // Every lease the submission pins is held for the duration of the request. Chapter 34
        // refuses an unload while a lease is held, and this is where they are counted.
        for _ in state_read_leases {
            self.admit(ActiveResource::Lease)?;
        }
        self.admit(ActiveResource::Request)?;
        let (raw, generation) = self.raw();
        self.events.outstanding.insert(raw);
        for _ in state_read_leases {
            self.retire(ActiveResource::Lease);
        }
        self.schedule_delivery();
        Ok(EventHandle::new(raw, generation))
    }

    /// Whether the submission's envelope is the one this device was opened under.
    ///
    /// An equality rather than a membership test, because this exposure declares
    /// `single_context`: one security context holds the process, so there is exactly one envelope a
    /// submission may carry.
    fn admit_identity(&self, device: u64, identity: &BackendSubmitIdentity) -> AmdPluginResult<()> {
        if identity.struct_size != std::mem::size_of::<BackendSubmitIdentity>() {
            return Err(AmdPluginRefusal::SubmissionIdentity(
                SubmissionDefect::StructSize,
            ));
        }
        if identity.submission_intent == 0 {
            return Err(AmdPluginRefusal::SubmissionIdentity(
                SubmissionDefect::MissingIntent,
            ));
        }
        let expected = self
            .devices
            .get(&device)
            .map(|open| open.security)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device))?;
        if expected.security_context != identity.security.security_context {
            return Err(AmdPluginRefusal::SubmissionIdentity(
                SubmissionDefect::SecurityContext,
            ));
        }
        if expected.tenant != identity.security.tenant {
            return Err(AmdPluginRefusal::SubmissionIdentity(
                SubmissionDefect::Tenant,
            ));
        }
        Ok(())
    }

    /// Schedules the completion callback rather than calling it.
    ///
    /// A reentrancy rule, not a convenience: the core's handler runs on this thread and may call
    /// back into the ABI, which would deadlock on this backend's own lock. The `extern "C"` layer
    /// takes it with [`Self::take_pending_delivery`] once the guard is dropped.
    fn schedule_delivery(&mut self) {
        if let Some(callback) = self.callback {
            let context = u32::try_from(self.callback_context & 0xffff_ffff).unwrap_or(0);
            self.pending = Some((callback, context));
        }
    }

    /// Takes the delivery that is owed, if one is.
    pub fn take_pending_delivery(&mut self) -> Option<(CoreCompletionCallback, u32)> {
        self.pending.take()
    }

    /// Records what the core's handler answered, and retires a handler that unwound.
    ///
    /// A handler that answered `PANIC` unwound and was caught at the boundary; handing it the next
    /// completion would be handing work to something known to be broken. Retiring it is also what
    /// unblocks `close_device`, which refuses while a callback is registered.
    pub fn record_callback_status(&mut self, status: Status) {
        if status == Status::PANIC {
            self.unregister_callback_now();
        }
    }

    /// Whether an event has completed. One for complete, zero for not — and every event this
    /// backend knows is complete, because its work finished inside the call that made it.
    pub fn query_event(&self, event: EventHandle) -> AmdPluginResult<u32> {
        self.event_raw(event)?;
        Ok(1)
    }

    /// Waits for an event, retires the request it belonged to, and drops the replay record of the
    /// execution it completed.
    ///
    /// The wait is the caller's confirmation that it observed the completion, so it is where the
    /// bookkeeping of that completion is given back: a submission's outstanding request, and an
    /// execute's replay record (see [`ExecutableRecord::executed`]). A second wait finds nothing
    /// left to give back and returns `Ok` again.
    pub fn wait_event(&mut self, event: EventHandle) -> AmdPluginResult<()> {
        let whole = tenta_device::hot_trace::Span::inner();
        let raw = self.event_raw(event)?;
        if self.events.outstanding.remove(&raw) {
            self.events.retire(raw);
            self.retire(ActiveResource::Request);
        }
        if let Some((executable, key)) = self.live_executions.remove(&raw)
            && let Some(record) = self.executables.get_mut(&executable)
        {
            record.observe(key);
        }
        whole.stop_leg(
            tenta_device::hot_trace::Point::AmdWaitEvent,
            tenta_device::hot_trace::Point::BatchedAmdWaitEvent,
        );
        Ok(())
    }

    /// Cancels an event, which this backend never can.
    ///
    /// Every operation of this exposure completes inside its own call, so there is no window in
    /// which one could be stopped. The refusal is the honest answer; `Ok` would tell a caller that
    /// work it can still observe was cancelled.
    pub fn cancel_event(&mut self, event: EventHandle) -> AmdPluginResult<()> {
        self.event_raw(event)?;
        Err(AmdPluginRefusal::NothingToCancel)
    }

    fn event_raw(&self, event: EventHandle) -> AmdPluginResult<u64> {
        self.fence(event.generation())?;
        if self.events.knows(event.0.raw) {
            return Ok(event.0.raw);
        }
        Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Event))
    }

    /// Registers the handler completions are delivered through.
    pub fn register_callback(
        &mut self,
        device: DeviceHandle,
        callback: CoreCompletionCallback,
        context: u64,
    ) -> AmdPluginResult<()> {
        self.admit_call(GroupFunction::RegisterCallback)?;
        self.device_raw(device)?;
        if self.callback.is_none() {
            self.admit(ActiveResource::Callback)?;
        }
        self.callback = Some(callback);
        self.callback_context = context;
        Ok(())
    }

    /// Takes the handler back, so an unload the ABI refuses while one is registered can proceed.
    pub fn unregister_callback(
        &mut self,
        device: DeviceHandle,
        context: u64,
    ) -> AmdPluginResult<()> {
        self.admit_call(GroupFunction::UnregisterCallback)?;
        self.device_raw(device)?;
        if self.callback_context != context {
            return Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device));
        }
        self.unregister_callback_now();
        Ok(())
    }

    fn unregister_callback_now(&mut self) {
        if self.callback.take().is_some() {
            self.callback_context = 0;
            self.retire(ActiveResource::Callback);
        }
    }

    // ---- executable --------------------------------------------------------------------------

    /// Turns an artifact into an executable region.
    pub fn compile_region(
        &mut self,
        device: DeviceHandle,
        artifact: &ArtifactRepr,
    ) -> AmdPluginResult<ExecutableHandle> {
        self.admit_call(GroupFunction::CompileRegion)?;
        let owner = self.device_raw(device)?;
        if artifact.len > 0 {
            let bytes = tenta_device::plugin::ffi::read_artifact_bytes(
                GroupFunction::CompileRegion,
                artifact,
            )
            .map_err(|_| AmdPluginRefusal::MalformedStruct("artifact.bytes"))?;
            let digest: [u8; 32] = Sha256::digest(bytes).into();
            if digest != artifact.hash.digest {
                return Err(AmdPluginRefusal::ArtifactHashMismatch);
            }
        } else if artifact.hash != ContentHashRepr::ZERO {
            return Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable));
        }
        let backend = self
            .devices
            .get(&owner)
            .map(|open| open.backend)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device))?;
        let (raw, generation) = self.raw();
        self.executables.insert(
            raw,
            ExecutableRecord {
                device: owner,
                backend,
                artifact_hash: artifact.hash,
                constraint: None,
                allocations: Vec::new(),
                rebind_candidate: false,
                invalidated: false,
                executed: BTreeMap::new(),
                observed: BTreeMap::new(),
            },
        );
        Ok(ExecutableHandle::new(raw, generation))
    }

    /// Loads a region: identical to `compile_region`.
    pub fn load_region(
        &mut self,
        device: DeviceHandle,
        artifact: &ArtifactRepr,
    ) -> AmdPluginResult<ExecutableHandle> {
        self.compile_region(device, artifact)
    }

    /// Unloads an executable region.
    pub fn unload_region(&mut self, executable: ExecutableHandle) -> AmdPluginResult<()> {
        let raw = self.executable_raw(executable)?;
        self.executables.remove(&raw);
        // The association goes with the executable: a binding left behind would name a model for a
        // handle nothing holds any more. So do its live replay records' event entries.
        self.model_bindings.remove(&raw);
        self.forget_executions_of(raw);
        Ok(())
    }

    /// Drops the live-execution entries of an executable that is gone.
    fn forget_executions_of(&mut self, executable: u64) {
        self.live_executions
            .retain(|_, (owner, _)| *owner != executable);
    }

    /// Returns the binding schema hash for an executable.
    pub fn binding_schema(&self, executable: ExecutableHandle) -> AmdPluginResult<ContentHashRepr> {
        let raw = self.executable_raw(executable)?;
        let record = self
            .executables
            .get(&raw)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))?;
        let mut hasher = Sha256::new();
        hasher.update(record.artifact_hash.digest);
        hasher.update(b"binding-schema");
        let digest: [u8; 32] = hasher.finalize().into();
        let mut address = record.artifact_hash;
        address.digest = digest;
        Ok(address)
    }

    /// Binds an executable to its constraint profile.
    pub fn bind(
        &mut self,
        executable: ExecutableHandle,
        info: &BindInfoRepr,
        allocations: &[ExecutionBufferRepr],
    ) -> AmdPluginResult<()> {
        self.admit_call(GroupFunction::Bind)?;
        if info.struct_size != std::mem::size_of::<BindInfoRepr>() {
            return Err(AmdPluginRefusal::MalformedStruct("BindInfoRepr"));
        }
        if info.carries_exact_requirement != 0 {
            return Err(AmdPluginRefusal::BindCarriesExactRequirement);
        }
        let raw = self.executable_raw(executable)?;
        let device = self
            .executables
            .get(&raw)
            .map(|record| record.device)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))?;
        let expected = self
            .devices
            .get(&device)
            .map(|open| open.security)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device))?;
        if expected.security_context != info.security.security_context {
            return Err(AmdPluginRefusal::SubmissionIdentity(
                SubmissionDefect::SecurityContext,
            ));
        }
        if expected.tenant != info.security.tenant {
            return Err(AmdPluginRefusal::SubmissionIdentity(
                SubmissionDefect::Tenant,
            ));
        }
        for buffer in allocations {
            self.admit_buffer(device, *buffer)?;
        }
        if let Some(record) = self.executables.get_mut(&raw) {
            record.constraint = Some(info.constraint_profile);
            record.allocations = allocations.to_vec();
        }
        Ok(())
    }

    /// Prepares a rebind candidate executable.
    pub fn prepare_rebind(
        &mut self,
        executable: ExecutableHandle,
        info: &BindInfoRepr,
    ) -> AmdPluginResult<ExecutableHandle> {
        self.admit_call(GroupFunction::PrepareRebind)?;
        if info.carries_exact_requirement != 0 {
            return Err(AmdPluginRefusal::BindCarriesExactRequirement);
        }
        let raw = self.executable_raw(executable)?;
        let mut candidate = self
            .executables
            .get(&raw)
            .cloned()
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))?;
        candidate.constraint = Some(info.constraint_profile);
        candidate.rebind_candidate = true;
        candidate.executed = BTreeMap::new();
        candidate.observed = BTreeMap::new();
        let (new_raw, generation) = self.raw();
        self.executables.insert(new_raw, candidate);
        Ok(ExecutableHandle::new(new_raw, generation))
    }

    /// Publishes a prepared candidate onto the target executable.
    pub fn publish_rebind(
        &mut self,
        executable: ExecutableHandle,
        candidate: ExecutableHandle,
    ) -> AmdPluginResult<()> {
        self.admit_call(GroupFunction::PublishRebind)?;
        let target = self.executable_raw(executable)?;
        let source = self.executable_raw(candidate)?;
        let prepared = self
            .executables
            .get(&source)
            .filter(|record| record.rebind_candidate)
            .cloned()
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))?;
        if let Some(record) = self.executables.get_mut(&target) {
            record.constraint = prepared.constraint;
        }
        self.executables.remove(&source);
        // The candidate is consumed by the publication; any model it was bound to is not the
        // target's, which keeps its own binding.
        self.model_bindings.remove(&source);
        self.forget_executions_of(source);
        Ok(())
    }

    /// Aborts a prepared rebind candidate.
    pub fn abort_rebind(&mut self, candidate: ExecutableHandle) -> AmdPluginResult<()> {
        let raw = self.executable_raw(candidate)?;
        self.executables
            .get(&raw)
            .filter(|record| record.rebind_candidate)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))?;
        self.executables.remove(&raw);
        self.model_bindings.remove(&raw);
        self.forget_executions_of(raw);
        Ok(())
    }

    /// Invalidates an executable region.
    pub fn invalidate(&mut self, executable: ExecutableHandle) -> AmdPluginResult<()> {
        let raw = self.executable_raw(executable)?;
        if let Some(record) = self.executables.get_mut(&raw) {
            record.invalidated = true;
        }
        Ok(())
    }

    fn executable_raw(&self, executable: ExecutableHandle) -> AmdPluginResult<u64> {
        self.fence(executable.generation())?;
        if self.executables.contains_key(&executable.0.raw) {
            return Ok(executable.0.raw);
        }
        Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))
    }

    /// Every declared input buffer's bytes, in order, read off the card or the host mirror.
    fn read_inputs(&self, owner: u64, buffers: &ExecutionBuffers<'_>) -> AmdPluginResult<Vec<u8>> {
        let mut bytes = Vec::new();
        for buffer in buffers.inputs {
            let (_, start, length) = self.admit_buffer(owner, *buffer)?;
            let allocation = self.allocation(buffer.allocation, owner)?;
            let mut staged = vec![0_u8; length];
            if let Some(buf) = &allocation.buffer {
                buf.read(start, &mut staged)
                    .map_err(|error| device_refusal(&error))?;
            } else if let Some(host) = &allocation.host_buffer {
                staged.copy_from_slice(host.get(start..start.saturating_add(length)).ok_or(
                    AmdPluginRefusal::RangeOutsideAllocation {
                        offset: buffer.offset,
                        length: buffer.length,
                        size: allocation.bytes,
                    },
                )?);
            }
            bytes.extend_from_slice(&staged);
        }
        Ok(bytes)
    }

    /// Writes `values` at the start of one declared output window.
    fn place_output(
        &mut self,
        owner: u64,
        buffer: ExecutionBufferRepr,
        values: &[u8],
    ) -> AmdPluginResult<()> {
        let (_, start, length) = self.admit_buffer(owner, buffer)?;
        if values.len() > length {
            return Err(AmdPluginRefusal::RangeOutsideAllocation {
                offset: buffer.offset,
                length: values.len() as u64,
                size: length as u64,
            });
        }
        let allocation = self.allocation_mut(buffer.allocation, owner)?;
        if let Some(buf) = &mut allocation.buffer {
            buf.write(start, values)
                .map_err(|error| device_refusal(&error))?;
        } else if let Some(host) = &mut allocation.host_buffer {
            let end = start.saturating_add(values.len());
            host.get_mut(start..end)
                .ok_or(AmdPluginRefusal::RangeOutsideAllocation {
                    offset: buffer.offset,
                    length: buffer.length,
                    size: buffer.length,
                })?
                .copy_from_slice(values);
        }
        Ok(())
    }

    // ---- the model group (ABI 9) ---------------------------------------------------------------

    /// The destination encodings this backend's plan builder admits: ADR-0016 codes 0 to 8, as a
    /// bit per code. Code 5 is NVFP4, kept as NVFP4 by the `amd-qwen36-nvfp4` profile and read by
    /// the NVFP4 products (TF-P02-068 phase C item 3). Code 2, half precision row-major, is the
    /// Whisper profile's planes (`whisper-encoder-decoder`, schedule class 2), read as stored by the
    /// Whisper engine's products (TF-P02-129). Code 1, `BF16` row-major, is the vision tower
    /// profile's planes (`qwen3vl-vision-tower`, ADR-0065 S3), read by its seal, which converts them
    /// to half precision for the tower's products.
    ///
    /// Not a superset and not `KNOWN_ENCODINGS`: a declared encoding nothing places is the false
    /// support the conformance table's first row exists to refuse.
    pub const AMD_SUPPORTED_ENCODINGS: u64 = (1 << 0)
        | (1 << 1)
        | (1 << 2)
        | (1 << 3)
        | (1 << 4)
        | (1 << 5)
        | (1 << 6)
        | (1 << 7)
        | (1 << 8);

    /// **The registry destinations this backend computes** (ABI 18): `Q5_K` resident interleaved,
    /// code 121, which the mixed engine's `Q5_K` products read under `amd-qwen3-dense`
    /// (TF-P02-079) — bit `121 - 64` of the first word — and MLX affine resident, code 185, which
    /// its `mlx-affine` products and gather read under `amd-qwen3-dense` version 3 (ADR-0016
    /// amendment of 2026-10-07, MLX serving) — bit `185 - 128` of the second — and the Quark W4A4
    /// profile's two (`amd-qwen38-mxfp4`, ADR-0016 amendment of 2026-10-16): MXFP4 resident, code
    /// 95, which the MXFP4 products read, and BF16 resident, code 71, which the BF16 head product
    /// and gather read, and the NVFP4 profile's FP8 channel matrices, code 199 (TF-P02-139), which
    /// the FP8 W8A8 products read — bit `199 - 192` of the third word. Nothing else: no source code.
    pub const AMD_SUPPORTED_REGISTRY_ENCODINGS: [u64; 8] = [
        (1 << (tenta_core_types::encoding_code::Q5_K_RESIDENT
            - tenta_core_types::encoding_code::REGISTRY_ENCODING_BASE))
            | (1 << (tenta_core_types::encoding_code::MXFP4_RESIDENT
                - tenta_core_types::encoding_code::REGISTRY_ENCODING_BASE))
            | (1 << (tenta_core_types::encoding_code::BF16_RESIDENT
                - tenta_core_types::encoding_code::REGISTRY_ENCODING_BASE)),
        1 << (tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT
            - tenta_core_types::encoding_code::REGISTRY_ENCODING_BASE
            - 64),
        // the release's FP8 channel matrices as released, code 199, which the FP8 W8A8 products
        // read under `amd-qwen36-nvfp4` (TF-P02-139)
        1 << (tenta_core_types::encoding_code::FP8_CHANNEL_RESIDENT
            - tenta_core_types::encoding_code::REGISTRY_ENCODING_BASE
            - 128),
        0,
        0,
        0,
        0,
        0,
    ];

    /// The schedule classes this backend has an engine for: dense, mixed, the Whisper
    /// encoder-decoder (class 2, TF-P02-129), whose class the vision tower shares (ADR-0065), and
    /// the voice schedule (class 3, a Piper voice through group 34, TF-P02-082), and the
    /// routed-experts schedule (class 4, ADR-0066: the mixed engine with the routed block).
    /// The routed stream (class 5, ADR-0068: a `qwen4exp` GGUF in the mixed engine with its stream) since 2026-12-09.
    /// The speech-patch schedule (class 6, ADR-0071: VoxCPM2 on the dense engine, spoken through group 51) since
    /// 2026-12-18.
    pub const AMD_SUPPORTED_SCHEDULE_CLASSES: u64 = 0b111_1111;

    /// Reads a model-load context and checks it names this device's own envelope and incarnation.
    fn model_context(
        &self,
        device: DeviceHandle,
        context: &ModelLoadContextRepr,
        function: GroupFunction,
    ) -> AmdPluginResult<u64> {
        self.admit_call(function)?;
        context
            .admit(function)
            .map_err(|_| AmdPluginRefusal::MalformedStruct("ModelLoadContextRepr"))?;
        let raw = self.device_raw(device)?;
        let opened = self
            .devices
            .get(&raw)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device))?;
        if opened.security != context.security {
            return Err(AmdPluginRefusal::CrossContext {
                open: opened.security.security_context,
                asked: context.security.security_context,
            });
        }
        if context.device_incarnation != device.generation() {
            return Err(AmdPluginRefusal::StaleGeneration {
                expected: device.generation(),
                observed: context.device_incarnation,
            });
        }
        Ok(raw)
    }

    /// What this backend can load, for one profile reference.
    pub fn get_model_load_capability(
        &mut self,
        device: DeviceHandle,
        profile: &ProfileRefRepr,
        source_context: &tenta_device::plugin::repr::SourceOperationContext,
    ) -> AmdPluginResult<ModelArtifactLoadCapabilityRepr> {
        let function = GroupFunction::GetModelLoadCapability;
        self.admit_call(function)?;
        self.device_raw(device)?;
        source_context
            .admit_operation(function)
            .map_err(|_| AmdPluginRefusal::MalformedStruct("SourceOperationContext"))?;
        // **An `onnx-graph` profile (versions 1 to 5) answers the graph row** (TF-P02-080 S6-AMD-2,
        // packet §7): `f32` only, schedule class 1. Like the CPU backend's graph row it is descriptive and asks
        // no installed native source endpoint — a graph load reads no source through one — so it
        // is answered in both hosting modes; every other profile keeps the decoders' row and its
        // registration requirement below.
        if crate::plugin::graph::is_graph_profile(profile) {
            return crate::plugin::graph::capability(profile)
                .map_err(|_| AmdPluginRefusal::MalformedStruct("ProfileRefRepr"));
        }
        let registration = self
            .source_registrations
            .iter()
            .flatten()
            .find(|original| original.device == device)
            .ok_or(AmdPluginRefusal::LifecycleOutOfOrder)?;
        if !registration.native_borrow
            || registration.first_cause.is_some()
            || registration.installation.endpoint_id != source_context.endpoint_id
            || registration.installation.parent_incarnation != source_context.parent_incarnation
            || registration.installation.transport_incarnation
                != source_context.transport_incarnation
        {
            return Err(AmdPluginRefusal::LifecycleOutOfOrder);
        }
        profile
            .admit()
            .map_err(|_| AmdPluginRefusal::MalformedStruct("ProfileRefRepr"))?;
        // **Gemma 4's text program** (profile kind 16, the dense engine's) reads every tensor in its file's
        // encoding: `F32` (0), `F16` (2), `Q6_K` (4) and, in the registry's words, `Q4_0` as stored (108), on its
        // schedule class 1; no other profile is offered `Q4_0`. AMD's Quark MXFP4 release (profile version 3, ADR-0012
        // amendment of 2026-12-07) adds its vectors `BF16` as released (1), its matrices MXFP4 resident (95) and its
        // word table `BF16` resident (71), the dense engine's own layouts; an MLX release's matrices and word table
        // the affine resident layout (185, the release door's ADR-0016 amendment of 2026-12-07, its note of 2026-12-11), the dense engine's affine products' own
        let mut supported_schedule_classes = Self::AMD_SUPPORTED_SCHEDULE_CLASSES;
        let (supported_encodings, supported_registry_encodings) = if profile
            .name()
            .map_err(|_| AmdPluginRefusal::MalformedStruct("ProfileRefRepr"))?
            == tenta_execution_artifact::NEMOCHONK_PROFILE_NAME
        {
            // **NemoChonk Nano** (schedule class 7, ADR-0016 amendment of 2026-12-22): the encodings its engine over
            // two cards reads, under the one class no other profile is offered
            let (fixed, registry, classes) = super::nano::capability();
            supported_schedule_classes = classes;
            (fixed, registry)
        } else if profile
            .name()
            .map_err(|_| AmdPluginRefusal::MalformedStruct("ProfileRefRepr"))?
            == tenta_execution_artifact::NANO_MTP_PROFILE_NAME
        {
            // Its prediction head: one image, declared under the encoding of its experts.
            let (fixed, registry, _) = super::nano::capability();
            (fixed, registry)
        } else if profile
            .name()
            .map_err(|_| AmdPluginRefusal::MalformedStruct("ProfileRefRepr"))?
            == tenta_execution_artifact::GEMMA4_TEXT_PROFILE_NAME
        {
            let (word, bit) = tenta_core_types::encoding_code::registry_capability_bit(
                tenta_core_types::encoding_code::Q4_0_SOURCE,
            )
            .ok_or(AmdPluginRefusal::MalformedStruct(
                "the Q4_0 registry source",
            ))?;
            let mut registry = [0_u64; 8];
            registry[word] |= 1 << bit;
            for resident in [
                tenta_core_types::encoding_code::MXFP4_RESIDENT,
                tenta_core_types::encoding_code::BF16_RESIDENT,
                tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT,
            ] {
                let (word, bit) =
                    tenta_core_types::encoding_code::registry_capability_bit(resident).ok_or(
                        AmdPluginRefusal::MalformedStruct("a resident registry code"),
                    )?;
                registry[word] |= 1 << bit;
            }
            ((1 << 0) | (1 << 1) | (1 << 2) | (1 << 4), registry)
        } else if profile
            .name()
            .map_err(|_| AmdPluginRefusal::MalformedStruct("ProfileRefRepr"))?
            == tenta_device::plugin::repr::stream_profile::NAME
        {
            // **A `qwen4exp` GGUF** (profile `qwen4-exp`, schedule class 5, ADR-0068): its sources as stored, `F32`,
            // `BF16`, `Q4_K` and `Q8_0`, which the mixed engine re-lays into its own layouts as they land
            use tenta_execution_artifact::{
                STREAM_GGUF_BF16, STREAM_GGUF_F32, STREAM_GGUF_Q4_K, STREAM_GGUF_Q8_0,
            };
            (
                (1 << STREAM_GGUF_F32)
                    | (1 << STREAM_GGUF_BF16)
                    | (1 << STREAM_GGUF_Q4_K)
                    | (1 << STREAM_GGUF_Q8_0),
                [0_u64; 8],
            )
        } else if profile
            .name()
            .map_err(|_| AmdPluginRefusal::MalformedStruct("ProfileRefRepr"))?
            == tenta_execution_artifact::NEMOCHONK_VISION_PROFILE_NAME
        {
            // **NemoChonk Nano's vision tower** (ADR-0016 amendment of 2026-12-23): its file's `F32` tensors and `Q8_0`
            // matrices as stored
            let q8 = tenta_execution_artifact::VISION_Q8_ENCODING;
            ((1 << 0) | (1 << q8), [0_u64; 8])
        } else if profile
            .name()
            .map_err(|_| AmdPluginRefusal::MalformedStruct("ProfileRefRepr"))?
            == tenta_execution_artifact::VOXCPM2_PROFILE_NAME
        {
            // **VoxCPM2** (profile kind 17, schedule class 6, ADR-0071): `F32` and `F16` planes as stored, the Q8 and
            // `Q4_K` steps the products read in place (the `Q4_K` release's, `product::q4k_step_product`), and `Q8_0` and
            // `Q4_0` rows kept as stored, which the load dequantises on the host
            use tenta_execution_artifact::{
                VOX_F16, VOX_F32, VOX_Q4_0, VOX_Q4K_STEP, VOX_Q8_0, VOX_Q8_STEP,
            };
            let (word, bit) = tenta_core_types::encoding_code::registry_capability_bit(VOX_Q4_0)
                .ok_or(AmdPluginRefusal::MalformedStruct(
                    "the Q4_0 registry source",
                ))?;
            let mut registry = [0_u64; 8];
            registry[word] |= 1 << bit;
            (
                (1 << VOX_F32)
                    | (1 << VOX_F16)
                    | (1 << VOX_Q8_STEP)
                    | (1 << VOX_Q4K_STEP)
                    | (1 << VOX_Q8_0),
                registry,
            )
        } else {
            (
                Self::AMD_SUPPORTED_ENCODINGS,
                Self::AMD_SUPPORTED_REGISTRY_ENCODINGS,
            )
        };
        Ok(ModelArtifactLoadCapabilityRepr {
            struct_size: std::mem::size_of::<ModelArtifactLoadCapabilityRepr>(),
            profile: *profile,
            manifest_version: ModelArtifactLoadCapabilityRepr::MANIFEST_VERSION,
            supported_encodings,
            supported_schedule_classes,
            max_chunk_bytes: ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES,
            supported_registry_encodings,

            // ABI 44 group 41: a hybrid text model may hold two chained greedy rounds; a loaded
            // model whose engine cannot chain one answers every chained enqueue `BUSY`
            max_in_flight: chained_rounds(profile),
            max_in_flight_per_seat: chained_rounds(profile),
        })
    }

    /// **Opens a model load on the card its device names** (ADR-0034 D-4 as amended by ADR-0061
    /// prerequisite P1).
    ///
    /// Two independently produced numbers are compared before anything is allocated: `asked` is the
    /// card the caller's device record names, written by [`Self::open_device`], and `opened` is the
    /// `gpu_id` of the context the load will allocate through — the primary context this backend
    /// retained when the record names that card, otherwise the context of the other card the
    /// record names ([`Self::context_for`], which refuses a `gpu_id` that is no card of this
    /// machine). The context is resolved from the topology, not from the record, so the comparison
    /// is a real check and not `x == x`.
    ///
    /// Until P1 every load was held to the primary card (`ModelOnAnotherCard`); the engines now
    /// open their runner on the load's own card ([`PendingLoad::card`]), so two loads of one
    /// process on two cards each run on their own context, memory and queues. It does not replace
    /// `ProcessEvents::admit`, which answers the other question — whether the process's one KFD
    /// event page is mapped into the card the work will run on — and which runs immediately after
    /// it; and it does not make `open_device`'s own `WrongPhysicalDevice` redundant.
    pub fn begin_model_load(
        &mut self,
        device: DeviceHandle,
        context: &ModelLoadContextRepr,
        manifest_bytes: &[u8],
        artifact_hash: ContentHashRepr,
        snapshot: &ModelSnapshotRepr,
        policy: &WorkspacePolicyRepr,
    ) -> AmdPluginResult<ModelLoadWorkspacePairRepr> {
        let raw = self.model_context(device, context, GroupFunction::BeginModelLoad)?;
        snapshot
            .admit()
            .map_err(|_| AmdPluginRefusal::MalformedStruct("ModelSnapshotRepr"))?;
        policy
            .admit()
            .map_err(|_| AmdPluginRefusal::MalformedStruct("WorkspacePolicyRepr"))?;
        admit_prefill_chunk(policy)?;
        let asked = self
            .devices
            .get(&raw)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device))?
            .physical;
        // **A load begins on the card its device names** (ADR-0061 prerequisite P1, amending
        // ADR-0034 D-4). `open_device` admitted only a card of this machine; the context of that
        // card is resolved here — the primary one when the device names it, which is every load of
        // a one-card process exactly as before, otherwise the other card's, opened on first use
        // and cached — and the device record is compared with the `gpu_id` of the context the load
        // will allocate through. A span names its other cards later, through `span_model` or
        // `span_tensor`, and its first stage or rank zero is this card; a DFlash drafter (multi-GPU
        // slice E2) sits on its stage's card; a replica of a served model sits on its own card.
        //
        // The manifest is read first, which allocates nothing, so a refused manifest opens no card;
        // only then is the card's context resolved and the event page mapped there.
        let primary = self.context()?.clone();
        let mut pending = PendingLoad::begin(
            raw,
            asked,
            context.security,
            context.device_incarnation,
            0,
            manifest_bytes,
            artifact_hash,
            snapshot,
            policy,
        )?;
        let card = if asked == u64::from(primary.gpu_id()) {
            primary
        } else {
            self.context_for(asked)?
        };
        Self::admit_model_card(asked, u64::from(card.gpu_id()), &card.profile().bdf)?;
        pending.card = Some(card.clone());
        // **Emulated ranks** (ADR-0049 slice S24-E, `--diagnostics tp-emulate`): a model that is no drafter
        // runs on its one card as a group of rank engines. Bug-finding only, no speed claims.
        if let Some(ranks) = super::tensor::emulation().ranks
            && !pending.is_drafter()
            && !pending.is_voice()
        {
            pending
                .emulate_group(card.clone(), ranks)
                .inspect_err(|refusal| {
                    eprintln!("tenta-backend-amd emulation refused: {refusal}");
                })?;
        }
        // The other question, and it is a different one: the process has one KFD event page
        // (ADR-0033), mapped into each card a queue is created on. Both checks run before the
        // first allocation, in this order.
        Self::admit_event_page(&card)?;
        let (load_raw, generation) = self.raw();
        let (workspace_raw, workspace_generation) = self.raw();
        pending.workspace = workspace_raw;
        self.loads.insert(load_raw, pending);
        self.workspaces.insert(
            workspace_raw,
            WorkspaceRecord {
                device: raw,
                security: context.security,
                model: None,
                policy: *policy,
                released: false,
            },
        );
        Ok(ModelLoadWorkspacePairRepr {
            struct_size: std::mem::size_of::<ModelLoadWorkspacePairRepr>(),
            load: ModelLoadHandle::new(load_raw, generation),
            workspace: WorkspaceHandle::new(workspace_raw, workspace_generation),
        })
    }

    /// **The D-4 comparison itself**, so it can be exercised without a card.
    ///
    /// `asked` comes out of the device record `open_device` wrote and `opened` is the `gpu_id` of
    /// the context this backend retained: two independently produced numbers. The PCI address is
    /// carried because that is what an operator reads, and it is never compared (ADR-0030).
    pub(crate) fn admit_model_card(
        asked: u64,
        opened: u64,
        opened_bdf: &str,
    ) -> AmdPluginResult<()> {
        if asked == opened {
            return Ok(());
        }
        Err(AmdPluginRefusal::ModelOnAnotherCard {
            asked,
            opened,
            opened_bdf: opened_bdf.to_owned(),
        })
    }

    /// Refuses when the process's event page is on another card.
    ///
    /// The comparison is `ProcessEvents::admit`'s: the identity of the cached per-card retention
    /// owner. The PCI strings it answers with are printed and never compared (ADR-0030).
    pub(crate) fn admit_event_page(context: &NativeContext) -> AmdPluginResult<()> {
        let events = crate::queue::events::ProcessEvents::shared(context)
            .map_err(|error| device_refusal(&error))?;
        events
            .admit(context.retention(), &context.profile().bdf, |handle| {
                crate::queue::events::ProcessEvents::map_into(context, handle)
            })
            .map_err(|refusal| AmdPluginRefusal::EventPageOnAnotherCard {
                page: refusal.event_page_card,
                model: refusal.queue_card,
            })
    }

    /// The load session a handle names, fenced and checked against its context.
    fn load_mut(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        function: GroupFunction,
    ) -> AmdPluginResult<&mut PendingLoad> {
        self.admit_call(function)?;
        context
            .admit(function)
            .map_err(|_| AmdPluginRefusal::MalformedStruct("ModelLoadContextRepr"))?;
        self.fence(load.generation())?;
        let session = self
            .loads
            .get_mut(&load.0.raw)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))?;
        if session.security != context.security {
            return Err(AmdPluginRefusal::CrossContext {
                open: session.security.security_context,
                asked: context.security.security_context,
            });
        }
        if session.incarnation != context.device_incarnation {
            return Err(AmdPluginRefusal::StaleGeneration {
                expected: session.incarnation,
                observed: context.device_incarnation,
            });
        }
        Ok(session)
    }

    /// Places one chunk of one component of a model being loaded.
    pub fn write_model_chunk(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        component: u32,
        offset: u64,
        bytes: &[u8],
        chunk_hash: ContentHashRepr,
    ) -> AmdPluginResult<()> {
        if bytes.len() as u64 > ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES {
            return Err(AmdPluginRefusal::BeyondDeclaredLimit {
                asked: bytes.len() as u64,
                limit: ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES,
            });
        }
        let session = self.load_mut(load, context, GroupFunction::WriteModelChunk)?;
        session.write_chunk(component, offset, bytes, chunk_hash)
    }

    /// **Sets a load's weight tiers before its first write** (ADR-0040): the load this caller began,
    /// still loading, and nothing written to it yet.
    pub fn set_weight_tiers(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        tiers: &tenta_device::plugin::repr::WeightTiersRepr,
    ) -> AmdPluginResult<()> {
        let session = self.load_mut(load, context, GroupFunction::SetWeightTiers)?;
        session.set_tiers(tiers)
    }

    /// **ABI 66 group 46 `set_disk_directory`**: the directory the load `load` is loading makes its
    /// own unnamed disk files in (`PendingLoad::set_disk_directory`), before its first write and
    /// once.
    pub fn set_disk_directory(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        directory: &tenta_device::plugin::repr::DiskDirectoryRepr,
    ) -> AmdPluginResult<()> {
        let directory = std::path::PathBuf::from(
            directory
                .directory()
                .map_err(|_| AmdPluginRefusal::MalformedStruct("DiskDirectoryRepr"))?,
        );
        let session = self.load_mut(load, context, GroupFunction::SetDiskDirectory)?;
        session.set_disk_directory(directory)
    }

    /// **ABI 47 `plan_unit_tiers`** (ADR-0068 §13.2): what a model of `shape` loaded from `manifest`
    /// places by unit on this backend, what never moves, and the routing profile's count
    /// (`plugin::unit_tiers::plan_of_manifest`), on an opened device. A shape that places nothing by
    /// unit is refused `INVALID`.
    pub fn plan_unit_tiers(
        &mut self,
        device: DeviceHandle,
        shape: &tenta_device::plugin::repr::ModelShapeRepr,
        manifest: &[u8],
        manifest_hash: ContentHashRepr,
        profile: usize,
    ) -> AmdPluginResult<tenta_device::plugin::repr::UnitTierPlanRepr> {
        self.admit_call(GroupFunction::PlanUnitTiers)?;
        self.device_raw(device)?;
        crate::plugin::unit_tiers::plan_of_manifest(shape, manifest, manifest_hash, profile)
    }

    /// **ABI 47 `set_unit_homes`**: the homes of the model `load` is loading
    /// (`PendingLoad::set_unit_homes`); a refusal leaves them open.
    pub fn set_unit_homes(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        homes: &tenta_device::plugin::repr::UnitHomesRepr,
    ) -> AmdPluginResult<()> {
        let session = self.load_mut(load, context, GroupFunction::SetUnitHomes)?;
        session.set_unit_homes(homes)
    }

    /// **ABI 47 `get_unit_tiers`** of a seat's model. No sealed AMD engine places weights by unit
    /// yet — a stream shape's load is refused at begin until the class-5 engine lands — so every
    /// model's ledger is the one of a load that set no homes, which the host admits.
    pub fn get_unit_tiers(
        &mut self,
        seat: &SeatContextRepr,
    ) -> AmdPluginResult<tenta_device::plugin::repr::UnitTierLedgerRepr> {
        let raw = self.admit_seat(seat, GroupFunction::GetUnitTiers)?;
        let model = self.observed_model(raw)?;
        model.admit_slot(seat.slot)?;
        Ok(crate::plugin::unit_tiers::ledger_of(None))
    }

    /// **ABI 21 group 23 `span_model`**: declares that the model `load` is loading runs as
    /// stages, each on the card its device names and ending at its `layer_end`. Every check — each
    /// stage's device resolved from its record and its envelope held to the load's, then the
    /// session's own (`PendingLoad::admit_span`: before the first chunk, no weight tiers, distinct
    /// cards, the loading card first) — runs on the device records' `gpu_id`s **before any card's
    /// context is opened**; a context opened for the span is cached only once the span is
    /// recorded. A refusal changes nothing.
    pub fn span_model(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        stages: &[tenta_device::plugin::repr::DeviceStageRepr],
    ) -> AmdPluginResult<()> {
        self.admit_call(GroupFunction::SpanModel)?;
        let security = self
            .loads
            .get(&load.0.raw)
            .map(|session| session.security)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))?;
        let mut named = Vec::with_capacity(stages.len());
        for stage in stages {
            if stage.reserved != 0 {
                return Err(AmdPluginRefusal::SpanRefused(
                    "a stage's reserved word is not zero".to_owned(),
                ));
            }
            let opened = self.device_security(stage.device)?;
            if opened != security {
                return Err(AmdPluginRefusal::SpanRefused(
                    "a stage's device was opened under another envelope than the load".to_owned(),
                ));
            }
            named.push((self.device_physical(stage.device)?, stage.layer_end));
        }
        self.load_mut(load, context, GroupFunction::SpanModel)?
            .admit_span(&named)?;
        // Every check passed: now the cards are opened, and a context this span opened is
        // cached only once the session holds the span.
        let mut resolved = Vec::with_capacity(named.len());
        let mut opened_here = Vec::new();
        for (physical, end) in &named {
            let (card, fresh) = self.context_uncached(*physical)?;
            if fresh {
                opened_here.push((*physical, card.clone()));
            }
            resolved.push((card, *end));
        }
        self.load_mut(load, context, GroupFunction::SpanModel)?
            .set_span(resolved)?;
        self.peer_contexts.extend(opened_here);
        Ok(())
    }

    /// **ABI 23 group 25 `span_tensor`**: declares that the model `load` is loading runs as a
    /// tensor-parallel group, each rank on the card its device names, in rank order. Every check —
    /// each rank's device resolved from its record and its envelope held to the load's, then the
    /// session's own (`PendingLoad::admit_tensor_span`: before the first chunk, no span of either
    /// kind before, distinct cards, the loading card rank zero, a group the engines run) — runs on
    /// the device records' `gpu_id`s **before any card's context is opened**; a context opened for
    /// the group is cached only once the group is recorded. A refusal changes nothing.
    pub fn span_tensor(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        ranks: &[tenta_device::plugin::repr::TensorRankRepr],
    ) -> AmdPluginResult<()> {
        self.admit_call(GroupFunction::SpanTensor)?;
        let security = self
            .loads
            .get(&load.0.raw)
            .map(|session| session.security)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))?;
        let mut named = Vec::with_capacity(ranks.len());
        for rank in ranks {
            let opened = self.device_security(rank.device)?;
            if opened != security {
                return Err(AmdPluginRefusal::SpanRefused(
                    "a rank's device was opened under another envelope than the load".to_owned(),
                ));
            }
            named.push(self.device_physical(rank.device)?);
        }
        let session = self.load_mut(load, context, GroupFunction::SpanTensor)?;
        session.admit_tensor_span(&named)?;
        session.admit_rank_pools(ranks)?;
        // Every check passed: now the cards are opened, and a context this group opened is cached
        // only once the session holds the group.
        let mut resolved = Vec::with_capacity(named.len());
        let mut opened_here = Vec::new();
        for physical in &named {
            let (card, fresh) = self.context_uncached(*physical)?;
            if fresh {
                opened_here.push((*physical, card.clone()));
            }
            resolved.push(card);
        }
        self.load_mut(load, context, GroupFunction::SpanTensor)?
            .set_tensor_span(resolved, ranks.iter().map(|rank| rank.pool_bytes).collect())?;
        self.peer_contexts.extend(opened_here);
        Ok(())
    }

    /// **ABI 25 group 27 `join_tensor_group`**: declares that the model `load` is loading is one
    /// member of a tensor-parallel group composed across plugin instances — its listed devices run
    /// ranks `member.first_rank..` of a group of `member.ranks`, every other rank in another plugin
    /// instance reached through the host's exchange link, which the member connects to at the seal.
    /// The same checks as `span_tensor`'s, in the same order: every rank's device resolved from its
    /// record and its envelope held to the load's, then the session's own
    /// (`PendingLoad::admit_tensor_member`), all **before any card's context is opened**. A refusal
    /// changes nothing.
    pub fn join_tensor_group(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        member: &tenta_device::plugin::repr::TensorMemberRepr,
        ranks: &[tenta_device::plugin::repr::TensorRankRepr],
    ) -> AmdPluginResult<()> {
        self.admit_call(GroupFunction::JoinTensorGroup)?;
        let security = self
            .loads
            .get(&load.0.raw)
            .map(|session| session.security)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))?;
        let mut named = Vec::with_capacity(ranks.len());
        for rank in ranks {
            let opened = self.device_security(rank.device)?;
            if opened != security {
                return Err(AmdPluginRefusal::SpanRefused(
                    "a rank's device was opened under another envelope than the load".to_owned(),
                ));
            }
            named.push(self.device_physical(rank.device)?);
        }
        self.load_mut(load, context, GroupFunction::JoinTensorGroup)?
            .admit_tensor_member(member, &named)?;
        let mut resolved = Vec::with_capacity(named.len());
        let mut opened_here = Vec::new();
        for physical in &named {
            let (card, fresh) = self.context_uncached(*physical)?;
            if fresh {
                opened_here.push((*physical, card.clone()));
            }
            resolved.push(card);
        }
        self.load_mut(load, context, GroupFunction::JoinTensorGroup)?
            .set_tensor_member(*member, resolved)?;
        self.peer_contexts.extend(opened_here);
        Ok(())
    }

    /// **ABI 23 group 25 `get_tensor_placement`**: what every rank of a group of `query.ranks`
    /// cards holds of a model of `shape` (`placement::tensor_placement`), its working set at the
    /// query's pass beside an empty plan (ABI 14's native path) or under a nonempty one (ABI 22's).
    /// The inner `Err` is a required plan entry this backend does not compute (`UNSUPPORTED`).
    pub fn get_tensor_placement(
        &mut self,
        device: DeviceHandle,
        shape: &tenta_device::plugin::repr::ModelShapeRepr,
        (manifest, manifest_hash): (&[u8], ContentHashRepr),
        metadata: Option<&tenta_execution_artifact::ResidentMetadata>,
        query: &tenta_device::plugin::repr::TensorPlacementQueryRepr,
        plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
    ) -> AmdPluginResult<Result<Vec<tenta_device::plugin::repr::TensorPlacementRepr>, String>> {
        self.admit_call(GroupFunction::GetTensorPlacement)?;
        let physical = self.device_physical(device)?;
        if shape
            .admit_nemochonk(GroupFunction::GetTensorPlacement)
            .is_ok()
        {
            let card = self.context_for(physical)?;
            let manifest = (manifest, manifest_hash);
            return crate::plugin::nano::placement::tensor_placement(&card, manifest, query, plan);
        }
        let precision = if plan.is_empty() {
            // ABI 14's road: the native path at the asked pass
            let mut precision = crate::kernels::precision::ModelPrecision::native()
                .map_err(|error| AmdPluginRefusal::PlacementUnanswered(error.to_string()))?;
            let asked = usize::try_from(query.chunk_tokens).unwrap_or(usize::MAX);
            if !crate::kernels::working::is_pass(asked) {
                return Err(AmdPluginRefusal::PlacementUnanswered(format!(
                    "this backend cuts no prefill chunk of {asked} positions"
                )));
            }
            precision.pass = asked;
            precision
        } else {
            // a Gemma 4 shape's plan reads its honest figures (`plan_shape`), as its load's does
            let model_shape = crate::plugin::placement::plan_shape(shape)?;
            let (planned, _) =
                match crate::plugin::precision::resolve_plan(plan, Some(&model_shape)) {
                    Ok(value) => value,
                    Err(why) => return Ok(Err(why)),
                };
            crate::kernels::precision::ModelPrecision::resolve(planned)
                .map_err(|error| AmdPluginRefusal::PlacementUnanswered(error.to_string()))?
        };
        let context = &self.context_for(physical)?;
        let card_total = context.memory_totals().device_total;
        crate::plugin::placement::tensor_placement(
            shape,
            (manifest, manifest_hash),
            metadata,
            query,
            (plan, &precision),
            card_total,
        )
        .map(Ok)
    }

    /// **ABI 23 group 25 `get_tensor_links`**: the links the seat's tensor group measured at load,
    /// one a pair; none for a model that is no group.
    pub fn get_tensor_links(
        &mut self,
        seat: &SeatContextRepr,
    ) -> AmdPluginResult<Vec<tenta_device::plugin::repr::TensorLinkRepr>> {
        let raw = self.admit_seat(seat, GroupFunction::GetTensorLinks)?;
        let model = self.resident_model(raw)?;
        model.admit_slot(seat.slot)?;
        Ok(model.tensor_links().to_vec())
    }

    /// **ABI 24 group 26 `get_tensor_composition`**: what the seat's sealed model is composed as —
    /// its group's facts as its load settled them, or one rank for a model that is no group.
    pub fn get_tensor_composition(
        &mut self,
        seat: &SeatContextRepr,
    ) -> AmdPluginResult<tenta_device::plugin::repr::TensorCompositionRepr> {
        let raw = self.admit_seat(seat, GroupFunction::GetTensorComposition)?;
        let model = self.resident_model(raw)?;
        model.admit_slot(seat.slot)?;
        Ok(model.tensor_composition())
    }

    /// **ABI 22 group 24 `set_precision_plan`**: the plan of the model `load` is loading, before its
    /// first write, once. The outer refusal crosses as its own status; the inner `Err` is a
    /// required entry this backend does not compute, which crosses as `UNSUPPORTED` (ADR-0050).
    pub fn set_precision_plan(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
    ) -> AmdPluginResult<Result<Vec<tenta_device::plugin::repr::PrecisionRoleRepr>, String>> {
        self.load_mut(load, context, GroupFunction::SetPrecisionPlan)?
            .set_precision(plan)
    }

    /// **ABI 22 group 24 `get_precision_capabilities`**: the roles this backend computes, on any
    /// device it has open.
    pub fn get_precision_capabilities(
        &mut self,
        device: DeviceHandle,
    ) -> AmdPluginResult<Vec<tenta_device::plugin::repr::PrecisionCapabilityRepr>> {
        self.admit_call(GroupFunction::GetPrecisionCapabilities)?;
        self.device_raw(device)?;
        Ok(crate::plugin::precision::capability_rows())
    }

    /// **ABI 22 group 24 `plan_working_set_bytes`**: [`Self::working_set_bytes`] under a plan.
    /// The inner `Err` is a required entry this backend does not compute (`UNSUPPORTED`).
    ///
    /// **Beside the model's resident metadata** (ABI 58, decoded by `ResidentMetadata::decode_named`
    /// against the manifest it is asked beside) the answer states the weights as this backend
    /// uploads them (ABI 57 `device_weight_bytes`, [`crate::plugin::placement::weights_uploaded`]),
    /// and a Whisper model or a vision tower (schedule class 2 with a speech or vision block),
    /// whose shape reads as a decoder's, is priced from the geometry its seal cuts
    /// ([`crate::plugin::placement::encoder_decoder_pricing`]). A text model's working set is its
    /// shape's (its engine reads its geometry from the shape, `AttentionGeometry::of`), the metadata
    /// moving none of it.
    pub fn plan_working_set_bytes(
        &mut self,
        device: DeviceHandle,
        shape: &tenta_device::plugin::repr::ModelShapeRepr,
        metadata: Option<&tenta_execution_artifact::ResidentMetadata>,
        seats: u64,
        positions: u64,
        plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
    ) -> AmdPluginResult<Result<tenta_device::plugin::repr::WorkingSetRepr, String>> {
        self.admit_call(GroupFunction::PlanWorkingSetBytes)?;
        let physical = self.device_physical(device)?;
        // **A post-norm cross-encoder** (profile kind 15) is priced from its block at the window the
        // plan asks: one sequence's buffers, the graph programs' code and queue, and its weights
        // **A Gemma 4 text program** (profile kind 16) is priced from its block as the dense engine cuts it: its
        // runner, constants, a wave's scratch and the angle tables of the window `positions` asks
        // (`kernels::gemma4::gemma4_working_set`), its weights as uploaded
        if let Some(metadata) = metadata
            && metadata.gemma4.is_some()
        {
            let model_shape = crate::plugin::placement::plan_shape(shape)?;
            let fp8_prompt = match crate::plugin::precision::resolve_plan(plan, Some(&model_shape))
            {
                Ok((planned, _)) => {
                    planned.prompt == crate::kernels::precision::PromptPrecision::Fp8
                }
                Err(why) => return Ok(Err(why)),
            };
            let window = usize::try_from(positions)
                .map_err(|error| AmdPluginRefusal::PlacementUnanswered(error.to_string()))?;
            let seats_count = usize::try_from(seats)
                .map_err(|error| AmdPluginRefusal::PlacementUnanswered(error.to_string()))?;
            let mut working = crate::kernels::gemma4::gemma4_working_set(
                metadata,
                seats_count,
                window,
                fp8_prompt,
            )
            .map_err(|error| AmdPluginRefusal::PlacementUnanswered(error.to_string()))?;
            let uploaded = tenta_execution_artifact::gemma4_weight_parts(metadata)
                .map(|[_, table]| table.offset + table.length)
                .map_err(|error| AmdPluginRefusal::PlacementUnanswered(error.to_string()))?;
            // (weights past the card's own memory are a tensor group's or a span's, each card's share priced by its
            // stage word: the whole model's word states the manifest's arena, zero, as ABI 57 reads it; the 31B's
            // 8-bit MLX release, 32.6 GB, on a 32 GiB R9700)
            let device_total = self.context_for(physical)?.memory_totals().device_total;
            working.device_weight_bytes = if device_total.is_none_or(|total| uploaded <= total) {
                uploaded
            } else {
                0
            };
            return Ok(Ok(working));
        }
        // **VoxCPM2** (profile kind 17) is priced from its block as its program lays it out (`kernels::voxcpm2`'s
        // `vox_working_set`): the dense runner, the scratch of its widest passes, the transfer banks and table, and its
        // weights with the planes it folds; its plan's refusals are the load's
        if let Some(metadata) = metadata
            && metadata.vox.is_some()
        {
            if let Some(why) = crate::plugin::precision::voxcpm2_plan_refusal(plan) {
                return Ok(Err(why.to_owned()));
            }
            let unanswered = |error: &dyn std::fmt::Display| {
                AmdPluginRefusal::PlacementUnanswered(error.to_string())
            };
            let window = usize::try_from(positions).map_err(|error| unanswered(&error))?;
            let seats_count = usize::try_from(seats).map_err(|error| unanswered(&error))?;
            return crate::kernels::voxcpm2::vox_working_set(metadata, seats_count, window)
                .map(Ok)
                .map_err(|error| unanswered(&error));
        }
        if let Some(metadata) = metadata
            && metadata.post_norm.is_some()
        {
            let model_shape = crate::plugin::placement::shape_of(shape)?;
            if let Err(why) = crate::plugin::precision::resolve_plan(plan, Some(&model_shape)) {
                return Ok(Err(why));
            }
            let mut working = crate::kernels::post_norm::post_norm_working_set(metadata, positions)
                .map_err(|error| AmdPluginRefusal::PlacementUnanswered(error.to_string()))?;
            working.device_weight_bytes =
                crate::kernels::post_norm::post_norm_weight_bytes(metadata)
                    .map_err(|error| AmdPluginRefusal::PlacementUnanswered(error.to_string()))?;
            return Ok(Ok(working));
        }
        if let Some(metadata) = metadata
            && crate::plugin::placement::priced_from_metadata(metadata)
        {
            // a required role the load would refuse is refused here as the load's `set_precision`
            // resolves it (over the load's shape), `UNSUPPORTED` as on every other road
            let model_shape = crate::plugin::placement::shape_of(shape)?;
            if let Err(why) = crate::plugin::precision::resolve_plan(plan, Some(&model_shape)) {
                return Ok(Err(why));
            }
            let (mut working, weights) =
                crate::plugin::placement::encoder_decoder_pricing(metadata, seats)?;
            working.device_weight_bytes = weights;
            return Ok(Ok(working));
        }
        let model_shape = crate::plugin::placement::shape_of(shape)?;
        let (planned, _) = match crate::plugin::precision::resolve_plan(plan, Some(&model_shape)) {
            Ok(value) => value,
            Err(why) => return Ok(Err(why)),
        };
        let precision = crate::kernels::precision::ModelPrecision::resolve(planned)
            .map_err(|error| AmdPluginRefusal::PlacementUnanswered(error.to_string()))?;
        let context = &self.context_for(physical)?;
        let card_total = context.memory_totals().device_total;
        // **The pool's accounting the plan names** (ABI 50 role `pool-accounting`): the one byte
        // budget's working set is the fixed part, constant in the id bound
        let mode = crate::plugin::precision::pool_mode_of(plan);
        // (a plan naming a key/value disk tier prices no region of a prompt pass cut at a layer's end, ABI 80)
        let mut working = crate::plugin::placement::card_working_set(
            mode,
            shape,
            seats,
            positions,
            &precision,
            card_total,
            None,
            None,
            crate::plugin::precision::kv_disk_store_of(plan).is_some(),
        )?;
        // **The host KV store the plan grants** (ABI 50 `kv-host-store`): held in host memory by the
        // one byte budget's pool alone, at most the bytes asked (whole extents of every arena),
        // beside the card's transfer banks
        if mode == tenta_cache::one_budget::PoolMode::OneBudget {
            working.host_held_bytes = working
                .host_held_bytes
                .saturating_add(crate::plugin::precision::kv_host_store_of(plan));
        }
        if let Some(metadata) = metadata {
            working.device_weight_bytes = crate::plugin::placement::weights_uploaded(metadata)?;
        }
        Ok(Ok(working))
    }

    /// [`Self::plan_working_set_bytes`] for NemoChonk Nano, whose shape alone gives no figure: it is priced from its
    /// manifest. The inner `Err` is a plan the engine does not compute (`UNSUPPORTED`).
    pub(crate) fn nano_working_set(
        &mut self,
        device: DeviceHandle,
        manifest: Option<(&[u8], ContentHashRepr)>,
        window: (u64, u64),
        plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
    ) -> AmdPluginResult<Result<tenta_device::plugin::repr::WorkingSetRepr, String>> {
        self.admit_call(GroupFunction::PlanWorkingSetBytes)?;
        let physical = self.device_physical(device)?;
        let card = self.context_for(physical)?;
        crate::plugin::nano::placement::working_set(&card, manifest, window, plan)
    }

    /// **ABI 56 group 23 `plan_stage_working_set`**: before any load, one working set a stage of
    /// the span `stages` (a span by layers, stage zero `device`), each priced on its own card under
    /// the plan as [`Self::plan_working_set_bytes`] prices a whole model: its own recurrent layers'
    /// buffers, no transfer banks, and the peer seam a receiving stage's card holds in its
    /// `exchange_bytes`. `Ok(Err(why))` for a plan this backend does not compute.
    pub fn plan_stage_working_set(
        &mut self,
        shape: &tenta_device::plugin::repr::ModelShapeRepr,
        seats: u64,
        positions: u64,
        plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
        stages: &[tenta_device::plugin::repr::DeviceStageRepr],
    ) -> AmdPluginResult<Result<Vec<tenta_device::plugin::repr::WorkingSetRepr>, String>> {
        self.admit_call(GroupFunction::PlanStageWorkingSet)?;
        let model_shape = crate::plugin::placement::shape_of(shape)?;
        let (planned, _) = match crate::plugin::precision::resolve_plan(plan, Some(&model_shape)) {
            Ok(value) => value,
            Err(why) => return Ok(Err(why)),
        };
        let precision = crate::kernels::precision::ModelPrecision::resolve(planned)
            .map_err(|error| AmdPluginRefusal::PlacementUnanswered(error.to_string()))?;
        let mode = crate::plugin::precision::pool_mode_of(plan);
        let mut answers = Vec::with_capacity(stages.len());
        let mut start = 0_usize;
        for (index, stage) in stages.iter().enumerate() {
            let physical = self.device_physical(stage.device)?;
            let context = &self.context_for(physical)?;
            let end = stage.layer_end as usize;
            let ask = crate::plugin::placement::StageAsk {
                layers: start..end,
                receives_seam: index > 0,
            };
            answers.push(crate::plugin::placement::card_working_set(
                mode,
                shape,
                seats,
                positions,
                &precision,
                context.memory_totals().device_total,
                None,
                Some(&ask),
                false,
            )?);
            start = end;
        }
        Ok(Ok(answers))
    }

    /// **ABI 22 group 24 `get_precision_plan`**: the effective plan of the seat's model.
    pub fn get_precision_plan(
        &mut self,
        seat: &SeatContextRepr,
    ) -> AmdPluginResult<Vec<tenta_device::plugin::repr::PrecisionRoleRepr>> {
        let raw = self.admit_seat(seat, GroupFunction::GetPrecisionPlan)?;
        let model = self.resident_model(raw)?;
        model.admit_slot(seat.slot)?;
        Ok(model.effective_precision_plan())
    }

    /// **ABI 21 group 23 `get_stage_ledger`**: one stage's placement ledger of the seat's model —
    /// stage zero of a model that is not spanned is its whole ledger.
    pub fn get_stage_ledger(
        &mut self,
        seat: &SeatContextRepr,
        stage: u32,
    ) -> AmdPluginResult<PlacementLedgerRepr> {
        let raw = self.admit_seat(seat, GroupFunction::GetStageLedger)?;
        let model = self.resident_model(raw)?;
        model.admit_slot(seat.slot)?;
        model.stage_ledger(stage as usize)
    }

    /// Finishes a load and makes its model resident.
    pub fn seal_model(
        &mut self,
        load: ModelLoadHandle,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> AmdPluginResult<ModelHandle> {
        {
            let session = self.load_mut(load, context, GroupFunction::SealModel)?;
            if session.workspace != workspace.0.raw {
                return Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable));
            }
        }
        self.fence(workspace.generation())?;
        let session = self
            .loads
            .remove(&load.0.raw)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))?;
        let workspace_raw = session.workspace;
        if session.is_voice() {
            let voice = session.seal_voice()?;
            let (raw, generation) = self.raw();
            if let Some(record) = self.workspaces.get_mut(&workspace_raw) {
                record.model = Some(raw);
            }
            self.voices.insert(raw, voice);
            return Ok(ModelHandle::new(raw, generation));
        }
        if session.is_drafter() {
            let drafter = session.seal_drafter()?;
            let (raw, generation) = self.raw();
            if let Some(record) = self.workspaces.get_mut(&workspace_raw) {
                record.model = Some(raw);
            }
            self.drafters.insert(raw, drafter);
            return Ok(ModelHandle::new(raw, generation));
        }
        let model = session.seal()?;
        let (raw, generation) = self.raw();
        if let Some(record) = self.workspaces.get_mut(&workspace_raw) {
            record.model = Some(raw);
        }
        self.models.insert(raw, model);
        Ok(ModelHandle::new(raw, generation))
    }

    /// **The voice a group 34 word names** (ABI 35): the call admitted for `function`, the context
    /// read and held to the envelope and device incarnation the voice was sealed under, the
    /// handle's generation fenced. A sealed model that is not a voice is refused `INVALID` by name.
    pub(crate) fn voice(
        &self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
        function: GroupFunction,
    ) -> AmdPluginResult<(
        std::sync::Arc<std::sync::Mutex<crate::kernels::piper::AmdVoice>>,
        crate::kernels::piper::AmdVoiceFacts,
    )> {
        self.admit_call(function)?;
        context
            .admit(function)
            .map_err(|_| AmdPluginRefusal::MalformedStruct("ModelLoadContextRepr"))?;
        self.fence(model.generation())?;
        let Some(record) = self.voices.get(&model.0.raw) else {
            if self.models.contains_key(&model.0.raw) || self.drafters.contains_key(&model.0.raw) {
                return Err(AmdPluginRefusal::SpeechRefused(
                    "the model is not a voice: group 34 runs a sealed piper-vits model".to_owned(),
                ));
            }
            return Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable));
        };
        if record.security != context.security {
            return Err(AmdPluginRefusal::CrossContext {
                open: record.security.security_context,
                asked: context.security.security_context,
            });
        }
        if record.incarnation != context.device_incarnation {
            return Err(AmdPluginRefusal::StaleGeneration {
                expected: record.incarnation,
                observed: context.device_incarnation,
            });
        }
        Ok((std::sync::Arc::clone(&record.voice), record.facts))
    }

    /// Abandons a load, freeing whatever it staged.
    pub fn abort_model_load(
        &mut self,
        load: ModelLoadHandle,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> AmdPluginResult<()> {
        {
            let session = self.load_mut(load, context, GroupFunction::AbortModelLoad)?;
            if session.workspace != workspace.0.raw {
                return Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable));
            }
        }
        // **Releasing the session parks its allocations, it does not free them.** An engine or an
        // arena cut and then abandoned holds KFD memory that ADR-0032's per-card retention owner
        // retires at the next quiescent allocation; uncertain memory stays charged and is never
        // reclaimed here. Since S2d the mixed arena is cut at the first weights write, so an
        // abandoned load can hold the whole model's arena until this call.
        if let Some(session) = self.loads.remove(&load.0.raw) {
            let _released = session.abort();
        }
        self.workspaces.remove(&workspace.0.raw);
        Ok(())
    }

    /// Releases a resident model.
    ///
    /// **This call reads the context's shape and does not compare its envelope**, and the same is
    /// true of [`Self::attach_workspace`], [`Self::get_workspace_capacity`] and
    /// [`Self::release_workspace`]. `begin_model_load` goes through [`Self::model_context`] and the
    /// three calls that drive a session go through [`Self::load_mut`]; both compare the envelope and
    /// the incarnation against the record they act on. A resident model holds no envelope of its
    /// own — `LoadedModel` keeps the device and the card — so there is nothing here to compare
    /// against, and what stands in for it is the generation fence plus the declaration this process
    /// makes: `single_context` (see [`Self::admit_single_context`]) means a second security context
    /// is refused a device in this process at all, so a cross-context release is unreachable today
    /// rather than admitted. It stops being unreachable the moment a model carries its own owner,
    /// which is ADR-0034 Stage 2's authenticated model-owner step.
    pub fn release_model(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
    ) -> AmdPluginResult<()> {
        self.admit_call(GroupFunction::ReleaseModel)?;
        context
            .admit(GroupFunction::ReleaseModel)
            .map_err(|_| AmdPluginRefusal::MalformedStruct("ModelLoadContextRepr"))?;
        self.fence(model.generation())?;
        if !self.models.contains_key(&model.0.raw)
            && !self.drafters.contains_key(&model.0.raw)
            && !self.voices.contains_key(&model.0.raw)
        {
            return Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable));
        }
        // a model with a transfer in flight is not released under its copies (ABI 54)
        if self
            .models
            .get(&model.0.raw)
            .is_some_and(|held| held.transfers.any())
        {
            return Err(AmdPluginRefusal::TransferPending(
                "the model has a transfer in flight; collect it first".to_owned(),
            ));
        }
        for record in self.workspaces.values_mut() {
            if record.model == Some(model.0.raw) {
                record.model = None;
            }
        }
        // **A released model is paired with nothing** (ABI 38, as the adapter forgets the pairing):
        // a text model's tower takes windows again, and a tower's text models embed their pads as
        // a model with no tower does.
        if let Some(images) = self
            .models
            .get(&model.0.raw)
            .and_then(|held| held.images.as_ref())
        {
            let tower = images.tower;
            self.mirror_tower(tower, None);
        }
        for held in self.models.values_mut() {
            if held
                .images
                .as_ref()
                .is_some_and(|images| images.tower == model.0.raw)
            {
                held.images = None;
            }
        }
        // **A released target takes the drafters it holds with it** (TF-P02-104, 2026-11-20): the one
        // attached to it and a split kept detached in its cards are freed with its engines, and a later
        // attach of either is refused by name
        if self.models.contains_key(&model.0.raw) {
            // a drafter released while still attached is forgotten already: nothing is held for it
            let attached = self
                .drafter_links
                .get(&model.0.raw)
                .copied()
                .filter(|drafter| self.drafters.contains_key(drafter));
            self.drafter_holdings.target_released(model.0.raw, attached);
        }
        self.models.remove(&model.0.raw);
        self.drafter_links.remove(&model.0.raw);
        // **A released drafter's split kept detached in a target goes with it**: that target drops
        // every card's rank now, as a one-card drafter's release frees its image
        if let Some(target) = self.drafter_holdings.drafter_released(model.0.raw)
            && let Some(held) = self.models.get_mut(&target)
        {
            held.drop_kept_split();
        }
        // A target the drafter is attached to keeps what it was lent until it is released.
        self.drafters.remove(&model.0.raw);
        // a voice's engine and its buffers go with the last holder of its cell (a request running
        // on it keeps it)
        self.voices.remove(&model.0.raw);
        Ok(())
    }

    /// Attaches a workspace to a model that is already resident.
    ///
    /// **Stage 1 attaches the workspace the load already cut, and cuts no second one.** A model's
    /// seats, window and pool are decided when its engine is cut, so a second policy here would be
    /// a second opinion about one cache. The requested policy is compared with the one the model was
    /// cut for and a different one is refused rather than silently served.
    ///
    /// The context is read for shape and its envelope is not compared; see [`Self::release_model`]
    /// for the whole of that rule and for why it is unreachable today.
    pub fn attach_workspace(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
        policy: &WorkspacePolicyRepr,
    ) -> AmdPluginResult<WorkspaceHandle> {
        self.admit_call(GroupFunction::AttachWorkspace)?;
        context
            .admit(GroupFunction::AttachWorkspace)
            .map_err(|_| AmdPluginRefusal::MalformedStruct("ModelLoadContextRepr"))?;
        policy
            .admit_for(GroupFunction::AttachWorkspace)
            .map_err(|_| AmdPluginRefusal::MalformedStruct("WorkspacePolicyRepr"))?;
        admit_prefill_chunk(policy)?;
        self.fence(model.generation())?;
        if !self.models.contains_key(&model.0.raw) {
            return Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable));
        }
        let existing = self
            .workspaces
            .iter()
            .find(|(_, record)| record.model == Some(model.0.raw) && !record.released)
            .map(|(raw, record)| (*raw, record.policy));
        let (raw, cut_for) =
            existing.ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))?;
        if cut_for != *policy {
            return Err(AmdPluginRefusal::ModelManifest(
                "this model's cache was cut for a different workspace policy".to_owned(),
            ));
        }
        Ok(WorkspaceHandle::new(raw, self.generation))
    }

    /// What one workspace holds, read off the engine rather than off the policy.
    pub fn get_workspace_capacity(
        &mut self,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> AmdPluginResult<WorkspaceCapacityRepr> {
        self.admit_call(GroupFunction::GetWorkspaceCapacity)?;
        context
            .admit(GroupFunction::GetWorkspaceCapacity)
            .map_err(|_| AmdPluginRefusal::MalformedStruct("ModelLoadContextRepr"))?;
        self.fence(workspace.generation())?;
        let record = self
            .workspaces
            .get(&workspace.0.raw)
            .filter(|record| !record.released)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))?;
        if record.security != context.security {
            return Err(AmdPluginRefusal::CrossContext {
                open: record.security.security_context,
                asked: context.security.security_context,
            });
        }
        let model = record.model.and_then(|raw| self.models.get(&raw)).ok_or(
            AmdPluginRefusal::NoResidentModel("this workspace holds no sealed model"),
        )?;
        Ok(model.capacity())
    }

    /// Releases a workspace.
    pub fn release_workspace(
        &mut self,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> AmdPluginResult<()> {
        self.admit_call(GroupFunction::ReleaseWorkspace)?;
        context
            .admit(GroupFunction::ReleaseWorkspace)
            .map_err(|_| AmdPluginRefusal::MalformedStruct("ModelLoadContextRepr"))?;
        self.fence(workspace.generation())?;
        let moving = self
            .workspaces
            .get(&workspace.0.raw)
            .and_then(|record| record.model)
            .and_then(|raw| self.models.get(&raw))
            .is_some_and(|held| held.transfers.any());
        if moving {
            return Err(AmdPluginRefusal::TransferPending(
                "the workspace's model has a transfer in flight; collect it first".to_owned(),
            ));
        }
        let record = self
            .workspaces
            .get_mut(&workspace.0.raw)
            .filter(|record| !record.released)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))?;
        record.released = true;
        Ok(())
    }

    // ---- model execution state (ADR-0034 Stage 2, group 15) ------------------------------------

    /// Admits a seat context and answers the raw model handle it names.
    ///
    /// The whole preamble of a group-15 call, once: the phase gate, the struct, the fence, the
    /// workspace this backend holds under this envelope, and the model that workspace sealed.
    fn admit_seat(
        &mut self,
        seat: &SeatContextRepr,
        function: GroupFunction,
    ) -> AmdPluginResult<u64> {
        self.admit_call(function)?;
        seat.admit(function)
            .map_err(|_| AmdPluginRefusal::MalformedStruct("SeatContextRepr"))?;
        self.fence(seat.workspace.generation())?;
        self.fence(seat.model.generation())?;
        let record = self
            .workspaces
            .get(&seat.workspace.0.raw)
            .filter(|record| !record.released)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))?;
        if record.security != seat.security {
            return Err(AmdPluginRefusal::CrossContext {
                open: record.security.security_context,
                asked: seat.security.security_context,
            });
        }
        let raw = record.model.ok_or(AmdPluginRefusal::NoResidentModel(
            "this workspace holds no sealed model",
        ))?;
        if raw != seat.model.0.raw {
            return Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable));
        }
        if !self.models.contains_key(&raw) {
            return Err(AmdPluginRefusal::NoResidentModel(
                "this workspace's model is no longer resident",
            ));
        }
        Ok(raw)
    }

    /// The same preamble for a prefix context.
    fn admit_prefix(
        &mut self,
        prefix: &PrefixContextRepr,
        function: GroupFunction,
    ) -> AmdPluginResult<u64> {
        // The prefix's own shape first: its size, its reserved word and its envelope are read here
        // and nowhere else, since the seat context below is built from it rather than received.
        self.admit_call(function)?;
        prefix
            .admit(function)
            .map_err(|_| AmdPluginRefusal::MalformedStruct("PrefixContextRepr"))?;
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: prefix.security,
            device_incarnation: prefix.device_incarnation,
            model: prefix.model,
            workspace: prefix.workspace,
            slot: prefix.slot,
            waiting: prefix.reserved,
        };
        self.admit_seat(&seat, function)
    }

    /// The same preamble for a group 28 share (ABI 26, ADR-0052).
    fn admit_share(
        &mut self,
        share: &tenta_device::plugin::repr::PrefixShareRepr,
        function: GroupFunction,
    ) -> AmdPluginResult<u64> {
        self.admit_call(function)?;
        share
            .admit(function)
            .map_err(|_| AmdPluginRefusal::MalformedStruct("PrefixShareRepr"))?;
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: share.security,
            device_incarnation: share.device_incarnation,
            model: share.model,
            workspace: share.workspace,
            slot: share.slot,
            waiting: 0,
        };
        self.admit_seat(&seat, function)
    }

    /// **ABI 26 group 28 `publish_prefix`**: 1 published, 0 not shared.
    pub fn publish_prefix(
        &mut self,
        share: &tenta_device::plugin::repr::PrefixShareRepr,
    ) -> AmdPluginResult<u32> {
        let raw = self.admit_share(share, GroupFunction::PublishPrefix)?;
        // a seat whose tower seat holds image rows publishes nothing (ABI 38, ADR-0065 §5)
        if self.tower_seat_holds_rows(raw, share.slot) {
            return Ok(0);
        }
        Ok(u32::from(self.resident_model(raw)?.publish_prefix(share)?))
    }

    /// **Whether the tower attached to the text model `raw` holds image rows in `slot`'s seat**
    /// (ABI 38): such a seat publishes and attaches no prefix, since the same pad tokens stand for
    /// different images (ADR-0065 §5). Its runs, once written, keep it from publishing on their own.
    fn tower_seat_holds_rows(&self, raw: u64, slot: u32) -> bool {
        self.models
            .get(&raw)
            .and_then(|model| model.images.as_ref())
            .and_then(|images| self.models.get(&images.tower))
            .and_then(resident::LoadedModel::vision_model)
            .and_then(|vision| vision.seat(slot as usize))
            .is_some_and(|seat| seat.rows > 0)
    }

    /// **ABI 26 group 28 `attach_prefix`**: the positions attached, or 0.
    pub fn attach_prefix(
        &mut self,
        share: &tenta_device::plugin::repr::PrefixShareRepr,
    ) -> AmdPluginResult<u64> {
        let raw = self.admit_share(share, GroupFunction::AttachPrefix)?;
        // a seat whose tower seat holds image rows attaches nothing (ABI 38, ADR-0065 §5): a prefix
        // published as text could hold pad tokens that stand for no image
        if self.tower_seat_holds_rows(raw, share.slot) {
            return self.noted_import(
                raw,
                Ok((0, Some(super::import_miss::tower_rows(share.slot)))),
            );
        }
        let answered = self
            .resident_model(raw)
            .and_then(|model| model.attach_prefix(share));
        self.noted_import(raw, answered)
    }

    /// **ABI 26 group 28 `drop_prefix`**: 1 when the handle was held.
    pub fn drop_prefix(
        &mut self,
        share: &tenta_device::plugin::repr::PrefixShareRepr,
    ) -> AmdPluginResult<u32> {
        let raw = self.admit_share(share, GroupFunction::DropPrefix)?;
        Ok(u32::from(self.resident_model(raw)?.drop_prefix(share)?))
    }

    /// **ABI 59 group 28 `spill_prefix`**: a cached prefix's blocks no seat maps planned into the host
    /// store; the blocks planned, at most `blocks`.
    pub fn spill_prefix(
        &mut self,
        share: &tenta_device::plugin::repr::PrefixShareRepr,
        blocks: u64,
    ) -> AmdPluginResult<u64> {
        let raw = self.admit_share(share, GroupFunction::SpillPrefix)?;
        let planned = self.resident_model(raw)?.spill_prefix(share, blocks)?;
        debug_assert!(
            planned <= blocks,
            "a spill of {blocks} blocks planned {planned}"
        );
        Ok(planned)
    }

    /// **ABI 26 group 28 `get_prefix_holding`**.
    pub fn get_prefix_holding(
        &mut self,
        share: &tenta_device::plugin::repr::PrefixShareRepr,
    ) -> AmdPluginResult<tenta_device::plugin::repr::PrefixHoldingRepr> {
        let raw = self.admit_share(share, GroupFunction::GetPrefixHolding)?;
        let (handle_freeable, seat_freeable) = self.observed_model(raw)?.prefix_holding(share)?;
        Ok(tenta_device::plugin::repr::PrefixHoldingRepr {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::PrefixHoldingRepr>(),
            handle_freeable,
            seat_freeable,
        })
    }

    // ---- prefix transfer images (ABI 28 group 30, ADR-0054) -----------------------------------

    /// The same preamble for a group 30 transfer: the phase, the transfer's admission with its
    /// window, and the seat its share names.
    fn admit_transfer(
        &mut self,
        transfer: &tenta_device::plugin::repr::PrefixTransferRepr,
        window: usize,
        function: GroupFunction,
    ) -> AmdPluginResult<u64> {
        self.admit_call(function)?;
        transfer
            .admit_window(function, window)
            .map_err(|_| AmdPluginRefusal::MalformedStruct("PrefixTransferRepr"))?;
        let share = &transfer.share;
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: share.security,
            device_incarnation: share.device_incarnation,
            model: share.model,
            workspace: share.workspace,
            slot: share.slot,
            waiting: 0,
        };
        self.admit_seat(&seat, function)
    }

    /// **ABI 49 group 43 `export_seat`**: a query answers the image's length or 0; a read fills one
    /// window from the cards and answers the image's length or 0.
    pub fn export_seat(
        &mut self,
        image: &tenta_device::plugin::repr::SeatImageRepr,
        destination: &mut [u8],
    ) -> AmdPluginResult<u64> {
        self.admit_call(GroupFunction::ExportSeat)?;
        image
            .admit_window(GroupFunction::ExportSeat, destination.len())
            .map_err(|_| AmdPluginRefusal::MalformedStruct("SeatImageRepr"))?;
        let raw = self.admit_seat(&image.seat, GroupFunction::ExportSeat)?;
        // a query's zero leaves its own record (`seat-image-none: <reason>`), never an earlier word's
        let answered = self
            .resident_model(raw)
            .and_then(|model| model.export_seat(image, destination));
        self.noted_import(raw, answered)
    }

    /// **ABI 49 group 43 `import_seat`**: one window of an image, in order.
    pub fn import_seat(
        &mut self,
        image: &tenta_device::plugin::repr::SeatImageRepr,
        source: &[u8],
    ) -> AmdPluginResult<tenta_device::plugin::repr::SeatImageAnswerRepr> {
        self.admit_call(GroupFunction::ImportSeat)?;
        image
            .admit_window(GroupFunction::ImportSeat, source.len())
            .map_err(|_| AmdPluginRefusal::MalformedStruct("SeatImageRepr"))?;
        let raw = self.admit_seat(&image.seat, GroupFunction::ImportSeat)?;
        let answered = self
            .resident_model(raw)
            .and_then(|model| model.import_seat(image, source));
        self.noted_import(raw, answered)
    }

    /// **ABI 49 group 43 `get_seat_image_limits`**: the context names the workspace, `slot` zero.
    pub fn seat_image_limits(
        &mut self,
        seat: &SeatContextRepr,
    ) -> AmdPluginResult<tenta_device::plugin::repr::SeatImageLimitsRepr> {
        self.admit_call(GroupFunction::GetSeatImageLimits)?;
        let raw = self.admit_seat(seat, GroupFunction::GetSeatImageLimits)?;
        self.observed_model(raw)?.seat_image_limits()
    }

    // ---- ABI 54 group 44: asynchronous prefix and seat transfers ---------------------------------

    /// The model a group 44 word names by its workspace context (slot zero).
    fn transfer_model(
        &mut self,
        workspace: &SeatContextRepr,
        function: GroupFunction,
    ) -> AmdPluginResult<&mut LoadedModel> {
        let raw = self.admit_seat(workspace, function)?;
        self.observed_model(raw)
    }

    /// **ABI 54 `register_region`**: the host's region registered on every card of the model.
    ///
    /// # Safety
    ///
    /// As [`LoadedModel::register_region`]: the region stays mapped until it is unregistered.
    pub unsafe fn register_region(
        &mut self,
        workspace: &SeatContextRepr,
        address: std::ptr::NonNull<u8>,
        bytes: u64,
    ) -> AmdPluginResult<u64> {
        let model = self.transfer_model(workspace, GroupFunction::RegisterRegion)?;
        model.advance_transfers();
        // SAFETY: the caller's contract, passed on unchanged.
        unsafe { model.register_region(address, bytes) }
    }

    /// **ABI 76 `lend_region`**: a region of driver-owned memory, mapped into every card of the model,
    /// answered as its id and host address.
    pub fn lend_region(
        &mut self,
        workspace: &SeatContextRepr,
        bytes: u64,
    ) -> AmdPluginResult<(u64, u64)> {
        let model = self.transfer_model(workspace, GroupFunction::LendRegion)?;
        model.advance_transfers();
        model.lend_region(bytes)
    }

    /// **ABI 54 `unregister_region`**.
    pub fn unregister_region(
        &mut self,
        workspace: &SeatContextRepr,
        region: u64,
    ) -> AmdPluginResult<()> {
        let model = self.transfer_model(workspace, GroupFunction::UnregisterRegion)?;
        model.advance_transfers();
        model.unregister_region(region)
    }

    /// **ABI 54 `enqueue_export_prefix`** / **`enqueue_import_prefix`**: a whole image under a
    /// ticket.
    pub fn enqueue_prefix_transfer(
        &mut self,
        transfer: &tenta_device::plugin::repr::PrefixTransferRepr,
        segments: &[tenta_device::plugin::repr::TransferSegmentRepr],
        ticket: u64,
        function: GroupFunction,
    ) -> AmdPluginResult<()> {
        self.admit_call(function)?;
        transfer
            .admit(function)
            .map_err(|_| AmdPluginRefusal::MalformedStruct("PrefixTransferRepr"))?;
        let share = &transfer.share;
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: share.security,
            device_incarnation: share.device_incarnation,
            model: share.model,
            workspace: share.workspace,
            slot: share.slot,
            waiting: 0,
        };
        let raw = self.admit_seat(&seat, function)?;
        if function == GroupFunction::EnqueueExportPrefix {
            self.resident_model(raw)?
                .enqueue_export_prefix(transfer, segments, ticket)
        } else {
            let answer = self
                .resident_model(raw)
                .and_then(|model| model.enqueue_import_prefix(transfer, segments, ticket));
            // **an import refused for anything but room on its way is named** (the RAM cell's dropped
            // restore of 2026-11-18 printed nothing): the host's wait reads only the status
            if let Err(refusal) = &answer
                && !matches!(refusal, AmdPluginRefusal::ImportRoomShort(_))
            {
                eprintln!(
                    "tenta-backend-amd import_refused slot={} ticket={ticket} positions={} refusal={refusal:?}",
                    share.slot, share.positions
                );
            }
            // a miss decided here is the move's, noted at the word that answers it `FAILED`
            self.noted_import(raw, answer.map(|()| ((), None)))
        }
    }

    /// **ABI 54 `enqueue_export_seat`** / **`enqueue_import_seat`**: a seat's whole image under a
    /// ticket.
    pub fn enqueue_seat_transfer(
        &mut self,
        image: &tenta_device::plugin::repr::SeatImageRepr,
        segments: &[tenta_device::plugin::repr::TransferSegmentRepr],
        ticket: u64,
        function: GroupFunction,
    ) -> AmdPluginResult<()> {
        self.admit_call(function)?;
        image
            .admit(function)
            .map_err(|_| AmdPluginRefusal::MalformedStruct("SeatImageRepr"))?;
        let raw = self.admit_seat(&image.seat, function)?;
        if function == GroupFunction::EnqueueExportSeat {
            self.resident_model(raw)?
                .enqueue_export_seat(image, segments, ticket)
        } else {
            let answer = self
                .resident_model(raw)
                .and_then(|model| model.enqueue_import_seat(image, segments, ticket));
            self.noted_import(raw, answer.map(|()| ((), None)))
        }
    }

    /// **ABI 54 `poll_transfer`**: the move advanced and where it stands; a step left in flight
    /// stays on the card (an observation, ADR-0064 §2).
    pub fn poll_transfer(
        &mut self,
        workspace: &SeatContextRepr,
        ticket: u64,
    ) -> AmdPluginResult<tenta_device::plugin::repr::TransferStateRepr> {
        let raw = self.admit_seat(workspace, GroupFunction::PollTransfer)?;
        // an import's miss or failure is noted at the first poll that answers it `FAILED`
        let answered = self
            .observed_model(raw)
            .and_then(|model| model.poll_transfer(ticket));
        self.noted_import(raw, answered)
    }

    /// **ABI 54 `cancel_transfer`**.
    pub fn cancel_transfer(
        &mut self,
        workspace: &SeatContextRepr,
        ticket: u64,
    ) -> AmdPluginResult<()> {
        self.transfer_model(workspace, GroupFunction::CancelTransfer)?
            .cancel_transfer(ticket)
    }

    /// **ABI 54 `collect_transfer`**: a move no longer pending retired, an import's seat landed
    /// or rolled back.
    pub fn collect_transfer(
        &mut self,
        workspace: &SeatContextRepr,
        ticket: u64,
    ) -> AmdPluginResult<tenta_device::plugin::repr::TransferAnswerRepr> {
        let raw = self.admit_seat(workspace, GroupFunction::CollectTransfer)?;
        // an import that did not land, where no poll noted why
        let answered = self
            .resident_model(raw)
            .and_then(|model| model.collect_transfer(ticket));
        self.noted_import(raw, answered)
    }

    /// **ABI 54 `get_transfer_async_limits`**.
    pub fn transfer_async_limits(
        &mut self,
        workspace: &SeatContextRepr,
    ) -> AmdPluginResult<tenta_device::plugin::repr::TransferAsyncLimitsRepr> {
        Ok(self
            .transfer_model(workspace, GroupFunction::GetTransferAsyncLimits)?
            .transfer_async_limits())
    }

    /// **ABI 28 group 30 `export_prefix`**: a query answers the staged image's length or 0; a read
    /// copies one window and answers the image's length or 0.
    pub fn export_prefix(
        &mut self,
        transfer: &tenta_device::plugin::repr::PrefixTransferRepr,
        destination: &mut [u8],
    ) -> AmdPluginResult<u64> {
        let raw = self.admit_transfer(transfer, destination.len(), GroupFunction::ExportPrefix)?;
        let model = self.observed_model(raw)?;
        model.settle_steps_in_flight();
        model.export_prefix(transfer, destination)
    }

    /// **ABI 28 group 30 `import_prefix`**: 0 on every window but the completing one, which answers
    /// the positions the seat stands at, or 0 for a miss.
    pub fn import_prefix(
        &mut self,
        transfer: &tenta_device::plugin::repr::PrefixTransferRepr,
        source: &[u8],
    ) -> AmdPluginResult<u64> {
        let raw = self.admit_transfer(transfer, source.len(), GroupFunction::ImportPrefix)?;
        let answered = self.observed_model(raw).and_then(|model| {
            model.settle_steps_in_flight();
            model.import_prefix(transfer, source)
        });
        self.noted_import(raw, answered)
    }

    /// The resident model a raw handle names, after the preamble admitted it — **with any step it
    /// holds in flight completed first** (ADR-0064): the word may use the engine whose scratch the
    /// pass reads and writes.
    pub(super) fn resident_model(&mut self, raw: u64) -> AmdPluginResult<&mut LoadedModel> {
        let model = self.observed_model(raw)?;
        model.settle_in_flight();
        Ok(model)
    }

    /// **The resident model for an observation word** (ADR-0064 §2): the host records it answers
    /// stand as of the seat's last collect, so a step in flight is left on the card.
    pub(super) fn observed_model(&mut self, raw: u64) -> AmdPluginResult<&mut LoadedModel> {
        self.advance_beside(raw);
        self.models
            .get_mut(&raw)
            .ok_or(AmdPluginRefusal::NoResidentModel(
                "this workspace's model is no longer resident",
            ))
    }

    /// **Associates an executable with the `(model, workspace)` pair a seat names.**
    ///
    /// This is what deletes Stage 1's one-model-per-device rule for every executable that uses it:
    /// an execute on a bound executable names its own model, so a card holding two resident models
    /// in one process serves both. It is a binding and not an authorization — the envelope must be
    /// unchanged on return and no token crosses.
    pub fn bind_model(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
    ) -> AmdPluginResult<()> {
        let model = self.admit_seat(seat, GroupFunction::BindModel)?;
        let raw = self.executable_raw(executable)?;
        let device = self
            .executables
            .get(&raw)
            .filter(|record| !record.invalidated)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))?
            .device;
        // **The executable and the model it names must share a device.** Without this, an
        // executable compiled on one device could be bound to a model resident on another one held
        // in the same process, and `decode_batched` would run that executable's ISA against
        // another card's resident weights. `execute`'s own binding check refuses this through
        // `binding_is_live`; a bind that let the pair through in the first place would only be
        // caught later, per call, instead of once, here.
        if self.models.get(&model).map(|held| held.device) != Some(device) {
            return Err(AmdPluginRefusal::NoResidentModel(
                "this executable's device does not hold the model the seat names",
            ));
        }
        self.model_bindings
            .insert(raw, (model, seat.workspace.0.raw));
        Ok(())
    }

    pub fn reserve_seat(
        &mut self,
        seat: &SeatContextRepr,
        positions: u64,
    ) -> AmdPluginResult<SeatReservationRepr> {
        let raw = self.admit_seat(seat, GroupFunction::ReserveSeat)?;
        let slot = seat.slot;
        let mut shortfall =
            self.resident_model(raw)?
                .reserve_seat_beside(slot, positions, seat.waiting)?;
        // **a promise that came back short beside a given-back piece parked on the card credits
        // the piece and asks once more** (the two-model cell of 2026-11-26: a dense neighbour's
        // trimmed tail stood parked behind its own copy queue, the 0.8B's promise answered a room
        // of zero twice and its request was refused as one that never fits, the piece credited
        // 19 ms later by the placement read): the placement read's own credit
        // (`get_seat_capacity`), so a promise never answers short of bytes the card already took
        // back; nothing where no piece is parked or the promise was granted, and nothing again
        // while the pieces a try could not credit still stand (`promise_credit_dry`)
        if shortfall.is_some() && positions != 0 && self.observed_model(raw)?.card_parked() {
            let parked = self.observed_model(raw)?.card_parked_pieces();
            if self.promise_credit_dry.get(&raw) != Some(&parked) {
                self.settle_beside(raw, "reserve_seat");
                let credited = self.observed_model(raw)?.credit_card_parked();
                if credited > 0 {
                    self.promise_credit_dry.remove(&raw);
                    eprintln!("tenta-backend-amd promise_credit model={raw} credited={credited}");
                    shortfall = self.resident_model(raw)?.reserve_seat_beside(
                        slot,
                        positions,
                        seat.waiting,
                    )?;
                } else {
                    let left = self.observed_model(raw)?.card_parked_pieces();
                    self.promise_credit_dry.insert(raw, left);
                }
            }
        }
        Ok(match shortfall {
            None => SeatReservationRepr {
                struct_size: std::mem::size_of::<SeatReservationRepr>(),
                granted: 1,
                prompt_word: 0,
                blocks_wanted: 0,
                blocks_available: 0,
            },
            Some((wanted, available)) => SeatReservationRepr {
                struct_size: std::mem::size_of::<SeatReservationRepr>(),
                granted: 0,
                prompt_word: 0,
                blocks_wanted: wanted as u64,
                blocks_available: available as u64,
            },
        })
    }

    /// **`stage_side_rows_behind`** (ABI 79, group 50) on the workspace's model.
    pub fn stage_side_rows_behind(
        &mut self,
        seat: &SeatContextRepr,
        ticket: u64,
        rows: &tenta_device::plugin::repr::StepSideRows,
    ) -> AmdPluginResult<()> {
        let raw = self.admit_seat(seat, GroupFunction::StageSideRowsBehind)?;
        // the call it lets on is on the card waiting for these rows: nothing in flight is settled first
        self.observed_model(raw)?
            .stage_side_rows_behind(ticket, rows)
    }

    /// **`stage_side_rows`** (ABI 78, group 50) on the workspace's model.
    pub fn stage_side_rows(
        &mut self,
        seat: &SeatContextRepr,
        rows: tenta_device::plugin::repr::StepSideRows,
    ) -> AmdPluginResult<()> {
        let raw = self.admit_seat(seat, GroupFunction::StageSideRows)?;
        self.resident_model(raw)?.stage_side_rows(rows)
    }

    pub fn truncate_seat(
        &mut self,
        seat: &SeatContextRepr,
        positions: u64,
    ) -> AmdPluginResult<u64> {
        let raw = self.admit_seat(seat, GroupFunction::TruncateSeat)?;
        let slot = seat.slot;
        let recovered = self.resident_model(raw)?.truncate_seat(slot, positions)?;
        // a text seat cut to nothing consumed no image row: its tower seat takes windows again
        self.mirror_attached(raw);
        Ok(recovered)
    }

    pub fn get_seat_capacity(
        &mut self,
        seat: &SeatContextRepr,
    ) -> AmdPluginResult<(SeatCapacityRepr, PlacementReportRepr)> {
        let raw = self.admit_seat(seat, GroupFunction::GetSeatCapacity)?;
        let slot = seat.slot;
        // **a given-back piece parked on the card is credited before the report is read** (the tight
        // cell of 2026-11-20: a retired neighbour's record stood charged while this model's request
        // waited on the pool's drain, which reads this report and never the supply): only where a
        // card holds one, the work this model and every other model of the card left committed
        // waited once without being taken, then every retired piece credited; a read with nothing
        // parked waits nothing
        if self.observed_model(raw)?.card_parked() {
            let started = std::time::Instant::now();
            self.settle_beside(raw, "get_seat_capacity");
            let credited = self.observed_model(raw)?.credit_card_parked();
            if credited > 0 || crate::diagnostics::on(crate::diagnostics::Instrument::SeatTrace) {
                eprintln!(
                    "tenta-backend-amd placement_credit model={raw} credited={credited} \
                     waited_ms={:.2}",
                    started.elapsed().as_secs_f64() * 1e3
                );
            }
        }
        let model = self.observed_model(raw)?;
        model.settle_spills_for_a_report();
        model.seat_capacity(slot)
    }

    pub fn park_prefix(&mut self, prefix: &PrefixContextRepr) -> AmdPluginResult<u32> {
        let raw = self.admit_prefix(prefix, GroupFunction::ParkPrefix)?;
        let landed =
            self.resident_model(raw)?
                .park_prefix(prefix.slot, prefix.positions, prefix.handle)?;
        Ok(u32::from(landed))
    }

    pub fn unpark_prefix(&mut self, prefix: &PrefixContextRepr) -> AmdPluginResult<u64> {
        let raw = self.admit_prefix(prefix, GroupFunction::UnparkPrefix)?;
        let stands = self
            .resident_model(raw)?
            .unpark_prefix(prefix.slot, prefix.handle)?;
        if stands == 0 {
            let device = self.device_named(DeviceNamedBy::Model(raw));
            self.note_refusal(device, &super::import_miss::parked(prefix.handle));
        }
        Ok(stands)
    }

    pub fn drop_parked_prefix(&mut self, prefix: &PrefixContextRepr) -> AmdPluginResult<u32> {
        let raw = self.admit_prefix(prefix, GroupFunction::DropParkedPrefix)?;
        Ok(u32::from(
            self.resident_model(raw)?
                .drop_parked_prefix(prefix.slot, prefix.handle)?,
        ))
    }

    pub fn read_parked_prefix(
        &mut self,
        prefix: &PrefixContextRepr,
        destination: &mut [u8],
    ) -> AmdPluginResult<u64> {
        let raw = self.admit_prefix(prefix, GroupFunction::ReadParkedPrefix)?;
        self.resident_model(raw)?
            .read_parked_prefix(prefix.slot, prefix.handle, destination)
    }

    pub fn admit_parked_prefix(
        &mut self,
        prefix: &PrefixContextRepr,
        bytes: &[u8],
    ) -> AmdPluginResult<u32> {
        let raw = self.admit_prefix(prefix, GroupFunction::AdmitParkedPrefix)?;
        let fitted = self.resident_model(raw)?.admit_parked_prefix(
            prefix.slot,
            prefix.handle,
            prefix.positions,
            bytes,
        )?;
        Ok(u32::from(fitted))
    }

    pub fn restore_prefix_bytes(
        &mut self,
        prefix: &PrefixContextRepr,
        bytes: &[u8],
    ) -> AmdPluginResult<u32> {
        let raw = self.admit_prefix(prefix, GroupFunction::RestorePrefixBytes)?;
        let written =
            self.resident_model(raw)?
                .restore_prefix_bytes(prefix.slot, prefix.positions, bytes)?;
        Ok(u32::from(written))
    }

    pub fn graft_prefix_bytes(
        &mut self,
        prefix: &PrefixContextRepr,
        bytes: &[u8],
    ) -> AmdPluginResult<u32> {
        let raw = self.admit_prefix(prefix, GroupFunction::GraftPrefixBytes)?;
        let grafted = self.resident_model(raw)?.graft_prefix_bytes(
            prefix.slot,
            prefix.at,
            prefix.was_at,
            prefix.positions,
            bytes,
        )?;
        Ok(u32::from(grafted))
    }

    /// **Runs one decode step for several requests, writing a row per present step.**
    ///
    /// The rows land in the output allocation the executable was bound over, in submitted order
    /// among the present ones, and `presence` takes one byte per step in the same order. The host
    /// reads the rows back with an ordinary `copy_to_host`.
    ///
    /// **Everything is admitted before the first seat moves**: the steps, the presence buffer, the
    /// executable's binding, every seat and window of the batch, and the output window's room for
    /// every row. It used to check the window step by step inside the loop and the output width
    /// after all of them, so a refused batch had already advanced the seats before it.
    pub fn decode_batched(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        presence: &mut [u8],
    ) -> AmdPluginResult<u64> {
        let whole = tenta_device::hot_trace::Span::inner();
        let model_raw = self.admit_seat(seat, GroupFunction::DecodeBatched)?;
        if steps.is_empty() || presence.len() != steps.len() {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a presence buffer that is not one byte per step",
            ));
        }
        for step in steps {
            step.admit()
                .map_err(|_| AmdPluginRefusal::MalformedStruct("BatchedStepRepr"))?;
        }
        // A seat whose prompt has not consumed its tower seat's rows takes no step (ABI 38).
        self.admit_image_steps(model_raw, steps.iter().map(|step| step.slot))?;
        let (device, output) =
            self.admit_batched_executable(executable, model_raw, seat.workspace.0.raw)?;
        let triples: Vec<(u32, u32, u64)> = steps
            .iter()
            .map(|step| (step.slot, step.token, step.position))
            .collect();
        let model = self.resident_model(model_raw)?;
        let seats = model.admit_batch(&triples)?;
        let row_bytes =
            model
                .vocabulary
                .checked_mul(4)
                .ok_or(AmdPluginRefusal::NoResidentModel(
                    "this model's row exceeds a usize",
                ))?;
        // Every step answers a row on this backend, so the window must hold all of them.
        let (_, start, length) = self.admit_buffer(device, output)?;
        let needed =
            row_bytes
                .checked_mul(steps.len())
                .ok_or(AmdPluginRefusal::MalformedStepPayload(
                    "a batch of rows wider than the bound output window",
                ))?;
        if needed > length {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a batch of rows wider than the bound output window",
            ));
        }
        // **Each row goes from the engine straight into the output allocation**, at its place in
        // submitted order: the engine reads it out of its own host-visible logits into the
        // allocation's window, so no vector per row is allocated and nothing is copied twice. The
        // window was proved above to hold every row.
        let models = &mut self.models;
        let allocation = self
            .allocations
            .get_mut(&output.allocation)
            .filter(|record| record.device == device && !record.freed)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Allocation))?;
        let into = row_window(allocation, start, needed)?;
        let engine = tenta_device::hot_trace::Span::inner();
        let rows = models
            .get_mut(&model_raw)
            .ok_or(AmdPluginRefusal::NoResidentModel(
                "this workspace's model is no longer resident",
            ))?
            .decode_batched(&triples, &seats, into)?;
        engine.stop(tenta_device::hot_trace::Point::AmdDecodeBatchedStep);
        presence.fill(1);
        whole.stop(tenta_device::hot_trace::Point::AmdDecodeBatched);
        Ok(rows as u64)
    }

    /// `step_rows`' admission against this state: the seat, the step structs and presence, and
    /// the executable's binding to the `(model, workspace)` pair. See [`step_rows_unlocked`].
    fn admit_step_rows(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        marks: usize,
    ) -> AmdPluginResult<()> {
        self.admit_step_rows_as(executable, seat, steps, marks, GroupFunction::StepRows)
    }

    /// [`Self::admit_step_rows`] under the name of the word that asks (`step_rows` or ABI 32's
    /// `step_greedy`).
    fn admit_step_rows_as(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        marks: usize,
        function: GroupFunction,
    ) -> AmdPluginResult<()> {
        let model_raw = self.admit_seat(seat, function)?;
        if steps.is_empty() || marks != steps.len() {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "a presence buffer that is not one byte per step",
            ));
        }
        for step in steps {
            step.admit()
                .map_err(|_| AmdPluginRefusal::MalformedStruct("BatchedStepRepr"))?;
        }
        // A seat whose prompt has not consumed its tower seat's rows takes no step (ABI 38).
        self.admit_image_steps(model_raw, steps.iter().map(|step| step.slot))?;
        // The executable must be bound to exactly this pair, as a batched decode requires; the
        // writable buffer it was bound over is not read, because the rows do not go there.
        self.admit_step_executable(executable, model_raw, seat.workspace.0.raw)
    }

    /// `step_rows` on the admitted model: its own admission of the batch and the destinations,
    /// then the step.
    fn step_rows_on(
        model: &mut LoadedModel,
        steps: &[BatchedStepRepr],
        rows: &mut [&mut [f32]],
        presence: &mut [u8],
    ) -> AmdPluginResult<u64> {
        let whole = tenta_device::hot_trace::Span::inner();
        let triples: Vec<(u32, u32, u64)> = steps
            .iter()
            .map(|step| (step.slot, step.token, step.position))
            .collect();
        let seats = model.admit_batch(&triples)?;
        admit_step_destinations(steps.len(), model.vocabulary, rows)?;
        let engine = tenta_device::hot_trace::Span::inner();
        let written = model.step_rows(&triples, &seats, rows)?;
        engine.stop(tenta_device::hot_trace::Point::AmdStepRowsStep);
        presence.fill(1);
        whole.stop(tenta_device::hot_trace::Point::AmdStepRows);
        Ok(written as u64)
    }

    /// **`step_greedy` on the admitted model** (ADR-0063, ABI 32 group 33): `step_rows_on`'s
    /// admission of the batch, then each step answered as its flag asks — a row into the next of
    /// `rows`, or a pick into the next of `picks` — on the card where the model picks there and by
    /// the scan of its row otherwise.
    fn step_greedy_on(
        model: &mut LoadedModel,
        steps: &[BatchedStepRepr],
        flags: &[u8],
        rows: &mut [&mut [f32]],
        picks: &mut [tenta_device::plugin::repr::GreedyPickRepr],
        presence: &mut [u8],
    ) -> AmdPluginResult<u64> {
        let whole = tenta_device::hot_trace::Span::inner();
        let triples: Vec<(u32, u32, u64)> = steps
            .iter()
            .map(|step| (step.slot, step.token, step.position))
            .collect();
        let seats = model.admit_batch(&triples)?;
        let vocabulary = model.vocabulary;
        let mut answers = greedy_answers(flags, rows, picks, vocabulary)?;
        let engine = tenta_device::hot_trace::Span::inner();
        let written = if model.decode_picks_on_card(answers.len()) {
            model.step_answers(&triples, &seats, &mut answers)?
        } else {
            resident::with_rows_for_picks(&mut answers, vocabulary, |rows| {
                model.step_rows(&triples, &seats, rows)
            })?
        };
        engine.stop(tenta_device::hot_trace::Point::AmdStepRowsStep);
        presence.fill(1);
        whole.stop(tenta_device::hot_trace::Point::AmdStepRows);
        Ok(written as u64)
    }

    /// **The admission a model's own step word makes against this state** (`verify_rows`,
    /// `prefill_rows`, `draft`): the seat's workspace and the executable's binding to the
    /// `(model, workspace)` pair.
    fn admit_step(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        function: GroupFunction,
    ) -> AmdPluginResult<()> {
        let model_raw = self.admit_seat(seat, function)?;
        self.admit_step_executable(executable, model_raw, seat.workspace.0.raw)
    }

    /// **A group 51 seat word's admission** (`prefill_speech`, `step_speech_rows`): the seat context and the executable
    /// bound to its pair, as every step word's.
    pub(crate) fn admit_speech_seat(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        function: GroupFunction,
    ) -> AmdPluginResult<()> {
        self.admit_step(executable, seat, function)
    }

    /// **A group 51 model word's admission** (`get_speech_patches`, `encode_reference`): the load context, held to the
    /// envelope of the device the model was sealed on, and a resident model.
    pub(crate) fn admit_speech_model(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
        function: GroupFunction,
    ) -> AmdPluginResult<()> {
        self.admit_call(function)?;
        context
            .admit(function)
            .map_err(|_| AmdPluginRefusal::MalformedStruct("ModelLoadContextRepr"))?;
        self.fence(model.generation())?;
        let device = self
            .models
            .get(&model.0.raw)
            .map(|loaded| loaded.device)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))?;
        let opened = self
            .devices
            .get(&device)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Device))?;
        if opened.security != context.security {
            return Err(AmdPluginRefusal::CrossContext {
                open: opened.security.security_context,
                asked: context.security.security_context,
            });
        }
        Ok(())
    }

    /// `prefill_rows` on the admitted model. See [`prefill_rows_unlocked`].
    fn prefill_rows_on(
        model: &mut LoadedModel,
        chunks: &[crate::plugin::resident::SeatPrefillChunk],
        rows: &mut [&mut [f32]],
    ) -> AmdPluginResult<u64> {
        let whole = tenta_device::hot_trace::Span::inner();
        let written = model.prefill_rows(chunks, rows)?;
        whole.stop(tenta_device::hot_trace::Point::AmdPrefillRows);
        Ok(written as u64)
    }

    /// **ABI 20 group 22's `attach_drafter`** (TF-P02-021): the target the first context names
    /// drafts with the drafter model the second names, seat for seat; a second context whose
    /// model is null detaches. Both contexts name slot zero.
    pub fn attach_drafter(
        &mut self,
        target: &SeatContextRepr,
        drafter: &SeatContextRepr,
    ) -> AmdPluginResult<()> {
        if target.slot != 0 || drafter.slot != 0 {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "attach_drafter names slot zero of both workspaces",
            ));
        }
        let model_raw = self.admit_seat(target, GroupFunction::AttachDrafter)?;
        // **a drafter is neither attached nor given back while a move carries a seat's context**
        // (A1 review H1: an import's copies write its seat's ring), nor between two windows of one: an image is laid out over
        // what the drafter keeps, so its later windows would land beside their places
        if self.models.get(&model_raw).is_some_and(|held| {
            held.transfers.carries() || held.transfer_receiving_slot().is_some()
        }) {
            return Err(AmdPluginRefusal::TransferPending(
                "a transfer in flight carries a seat's context; collect it first".to_owned(),
            ));
        }
        // **Everything is checked before anything moves** (ABI 20: a refusal has no effect): the
        // drafter's generation, workspace record and security context, and that it can attach to
        // this target now — a drafter lent elsewhere or a target with live seats is BUSY, and the
        // target keeps the drafter it holds.
        let mut road = super::drafter_holdings::AttachRoad::Lend;
        if drafter.model.0.raw != 0 {
            self.fence(drafter.model.generation())?;
            let record = self
                .workspaces
                .get(&drafter.workspace.0.raw)
                .filter(|record| !record.released && record.model == Some(drafter.model.0.raw))
                .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))?;
            if record.security != drafter.security || drafter.security != target.security {
                return Err(AmdPluginRefusal::CrossContext {
                    open: record.security.security_context,
                    asked: drafter.security.security_context,
                });
            }
            if self.drafter_links.get(&model_raw) == Some(&drafter.model.0.raw) {
                return Ok(());
            }
            // **A split kept detached attaches again to its own target alone, and an image given back
            // with its target attaches nowhere** (TF-P02-104, 2026-11-20), both refused by name
            road = self.drafter_holdings.road(model_raw, drafter.model.0.raw)?;
            let loaded = self.drafters.get(&drafter.model.0.raw).ok_or(
                AmdPluginRefusal::NoResidentModel("the drafter context names no drafter"),
            )?;
            let target_model =
                self.models
                    .get(&model_raw)
                    .ok_or(AmdPluginRefusal::NoResidentModel(
                        "this workspace's model is no longer resident",
                    ))?;
            match road {
                super::drafter_holdings::AttachRoad::Lend => target_model.admit_drafter(loaded)?,
                super::drafter_holdings::AttachRoad::AttachKept => {
                    target_model.admit_kept_split()?;
                }
            }
        }
        // Whatever drafter the target held goes back to its own model.
        self.return_drafter(model_raw);
        if drafter.model.0.raw == 0 {
            return Ok(());
        }
        let raw = drafter.model.0.raw;
        let target_model =
            self.models
                .get_mut(&model_raw)
                .ok_or(AmdPluginRefusal::NoResidentModel(
                    "this workspace's model is no longer resident",
                ))?;
        if road == super::drafter_holdings::AttachRoad::AttachKept {
            target_model.attach_kept_split()?;
            self.drafter_holdings.attached_again(raw);
            self.drafter_links.insert(model_raw, raw);
            return Ok(());
        }
        // **another drafter's split this target keeps is dropped before this one is lent**: a target
        // holds one drafter's split, attached or kept, and the dropped one's image is given back
        if let Some(other) = self.drafter_holdings.kept_in(model_raw) {
            target_model.drop_kept_split();
            self.drafter_holdings.dropped(other);
        }
        let loaded = self
            .drafters
            .get_mut(&raw)
            .ok_or(AmdPluginRefusal::NoResidentModel(
                "the drafter context names no drafter",
            ))?;
        target_model.attach_drafter(loaded)?;
        self.drafter_links.insert(model_raw, raw);
        Ok(())
    }

    /// **ABI 38 group 36's `attach_tower`** (ADR-0065 Amendment A): slot `s` of the text model the
    /// first context names takes image rows from slot `s` of the tower model the second names; a
    /// second context whose model is null detaches. Both contexts name slot zero. Refused `INVALID`
    /// by name, with no effect, in this order: a context that is not this backend's (its struct,
    /// fence, workspace, security; a model of another plugin instance is a handle this one never
    /// gave), the same model or workspace twice, `tower-not-a-tower`, `text-without-images` (no
    /// image placeholder, or an engine that is not the mixed one), `tower-on-a-group` (a pipeline
    /// span, a member of a group across processes, or an in-process tensor group whose tower is not
    /// on rank zero's card; one card and an in-process group of 2..N ranks with the tower on rank
    /// zero's card take rows, every rank substituting the same rows after its own lookup),
    /// `tower-mismatch` (row width or type), `tower-seats`, and `attach-busy` (a text seat holding
    /// positions, a tower seat holding a region, or a tower attached to another text model). A
    /// detach while a text seat holds positions that consumed rows is `attach-busy` too.
    pub fn attach_tower(
        &mut self,
        text: &SeatContextRepr,
        tower: &SeatContextRepr,
    ) -> AmdPluginResult<()> {
        let function = GroupFunction::AttachTower;
        if text.slot != 0 || tower.slot != 0 {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "attach_tower names slot zero of both workspaces",
            ));
        }
        let text_raw = self.admit_seat(text, function)?;
        if tower.model.0.raw == 0 {
            let model = self.resident_model(text_raw)?;
            let consumed = model
                .images
                .as_ref()
                .is_some_and(|images| images.seats.iter().any(|rows| rows.consumed > 0));
            crate::plugin::image_rows::admit_detach(consumed, model.holds_positions())
                .map_err(|refusal| AmdPluginRefusal::SpeechRefused(refusal.to_string()))?;
            let previous = model.images.take();
            if let Some(previous) = previous {
                self.mirror_tower(previous.tower, None);
            }
            return Ok(());
        }
        let tower_raw = self.admit_seat(tower, function)?;
        if tower.security != text.security {
            return Err(AmdPluginRefusal::CrossContext {
                open: text.security.security_context,
                asked: tower.security.security_context,
            });
        }
        if tower_raw == text_raw || tower.workspace.0.raw == text.workspace.0.raw {
            return Err(AmdPluginRefusal::SpeechRefused(
                "attach_tower names one model as both the text model and the tower".to_owned(),
            ));
        }
        let (Some(text_model), Some(tower_model)) =
            (self.models.get(&text_raw), self.models.get(&tower_raw))
        else {
            return Err(AmdPluginRefusal::NoResidentModel(
                "this workspace's model is no longer resident",
            ));
        };
        let vision = tower_model.vision_model();
        let tower_facts = crate::plugin::image_rows::TowerFacts {
            is_tower: vision.is_some(),
            row_width: vision.map_or(0, crate::kernels::vision_model::AmdVisionModel::row_width),
            seats: vision.map_or(0, crate::kernels::vision_model::AmdVisionModel::seat_count),
            holds_rows: vision.is_some_and(|vision| {
                (0..vision.seat_count())
                    .any(|seat| vision.seat(seat).is_some_and(|held| held.rows > 0))
            }),
            lent_elsewhere: self.models.iter().any(|(raw, model)| {
                *raw != text_raw
                    && model
                        .images
                        .as_ref()
                        .is_some_and(|images| images.tower == tower_raw)
            }),
        };
        let text_facts = crate::plugin::image_rows::TextFacts {
            image_token: text_model.image_token,
            writes_rows: match &text_model.engine {
                resident::ResidentEngine::Mixed(_) => true,
                resident::ResidentEngine::Nano(pair) => pair.writes_rows(),
                _ => false,
            },
            placement: match &text_model.engine {
                resident::ResidentEngine::Nano(_) => {
                    crate::plugin::image_rows::TextPlacement::OneCard
                }
                _ => crate::plugin::image_rows::TextPlacement::of(
                    text_model.member.is_some() || text_model.member_link.is_some(),
                    text_model.tensor,
                    text_model.stages.len(),
                    text_model.physical,
                    tower_model.physical,
                ),
            },
            hidden: text_model.shape.hidden,
            seats: text_model.seats,
            holds_positions: text_model.holds_positions(),
            attached_to_this_tower: text_model
                .images
                .as_ref()
                .is_some_and(|images| images.tower == tower_raw),
        };
        crate::plugin::image_rows::admit_attachment(&text_facts, &tower_facts)
            .map_err(|refusal| AmdPluginRefusal::SpeechRefused(refusal.to_string()))?;
        if text_facts.attached_to_this_tower {
            return Ok(());
        }
        let seats = text_model.seats;
        let previous = self
            .resident_model(text_raw)?
            .images
            .replace(resident::TextImages {
                tower: tower_raw,
                seats: vec![crate::plugin::image_rows::SeatRows::default(); seats],
            });
        if let Some(previous) = previous {
            self.mirror_tower(previous.tower, None);
        }
        Ok(())
    }

    /// **Records on the tower `tower_raw` what its paired text seats consumed** (ABI 38): each
    /// tower seat's count from `text_raw`'s seats, or zero for every seat when `text_raw` is `None`
    /// (a detach). A tower no longer resident is left alone.
    fn mirror_tower(&mut self, tower_raw: u64, text_raw: Option<u64>) {
        let consumed: Vec<usize> = text_raw
            .and_then(|raw| self.models.get(&raw))
            .and_then(|model| model.images.as_ref())
            .map(|images| images.seats.iter().map(|rows| rows.consumed).collect())
            .unwrap_or_default();
        if let Some(vision) = self
            .models
            .get_mut(&tower_raw)
            .and_then(resident::LoadedModel::vision_model_mut)
        {
            for seat in 0..vision.seat_count() {
                vision.set_consumed(seat, consumed.get(seat).copied().unwrap_or(0));
            }
        }
    }

    /// [`Self::mirror_tower`] for the tower attached to the text model `text_raw`, if any.
    fn mirror_attached(&mut self, text_raw: u64) {
        if let Some(tower) = self
            .models
            .get(&text_raw)
            .and_then(|model| model.images.as_ref())
            .map(|images| images.tower)
        {
            self.mirror_tower(tower, Some(text_raw));
        }
    }

    /// **The image rows a prompt call of the text model `text_raw` substitutes** (ABI 38,
    /// ADR-0065 §4): for each `(slot, first, tokens)` chunk, the call planned against the seat's
    /// consumed count and its tower seat's windows ([`crate::plugin::image_rows::plan_call`]) and
    /// the rows the plan takes, read from the tower seat's region now, under the lock. `None` for a
    /// model with no tower attached, whose prompts embed as they always did. A run's chunks name one seat again and
    /// again: each is planned from where the one before it leaves the seat.
    ///
    /// # Errors
    /// `speech-rows-mismatch` by name, before any work: a chunk whose pads do not form the runs the
    /// windows expect, or a one-token chunk holding a pad (the host cuts runs into chunks of two or
    /// more; a one-token step word is a decode step, whose pass writes no image row, and a one-token
    /// prompt chunk is held to the same refusal so the two roads refuse alike).
    pub(crate) fn image_feed(
        &self,
        text_raw: u64,
        calls: &[(u32, u64, &[u32])],
    ) -> AmdPluginResult<Option<crate::plugin::image_rows::ImageFeed>> {
        use crate::plugin::image_rows::{ImageFeed, SeatFeed, WindowGrid, plan_call};
        let Some(text) = self.models.get(&text_raw) else {
            return Ok(None);
        };
        let (Some(images), Some(pad)) = (text.images.as_ref(), text.image_token) else {
            return Ok(None);
        };
        let vision = self
            .models
            .get(&images.tower)
            .and_then(resident::LoadedModel::vision_model);
        let mut seats: Vec<SeatFeed> = Vec::with_capacity(calls.len());
        for (slot, first, tokens) in calls {
            let before = seats.iter().rfind(|seat| seat.slot == *slot);
            let held = match before {
                Some(seat) => seat.plan.after,
                None => images
                    .seats
                    .get(*slot as usize)
                    .copied()
                    .unwrap_or_default(),
            };
            let windows: Vec<WindowGrid> = vision
                .map(|vision| vision.grids(*slot as usize))
                .unwrap_or_default();
            let first = usize::try_from(*first)
                .map_err(|_| AmdPluginRefusal::MalformedStepPayload("a position count"))?;
            let plan = plan_call(tokens, pad, first, held, &windows)
                .map_err(|refusal| AmdPluginRefusal::SpeechRefused(refusal.to_string()))?;
            if tokens.len() == 1 && !plan.segments.is_empty() {
                return Err(AmdPluginRefusal::SpeechRefused(
                    "speech-rows-mismatch: an image pad in a one-token chunk (the host cuts an image's \
                     runs into chunks of two or more)"
                        .to_owned(),
                ));
            }
            let mut rows = Vec::new();
            for segment in &plan.segments {
                let Some(vision) = vision else {
                    return Err(AmdPluginRefusal::SpeechRefused(
                        "speech-rows-mismatch: the tower holds no image row".to_owned(),
                    ));
                };
                rows.extend(
                    vision
                        .half_rows(*slot as usize, segment.row, segment.count)
                        .map_err(|error| AmdPluginRefusal::SpeechRefused(error.to_string()))?,
                );
            }
            seats.push(SeatFeed {
                slot: *slot,
                first,
                plan,
                rows,
            });
        }
        Ok(Some(ImageFeed { seats }))
    }

    /// **Admits a step word on the text model `text_raw`'s `slots`** (ABI 38): refused
    /// `speech-rows-unconsumed` while a seat's tower seat holds rows its prompt did not consume.
    /// Nothing is asked of a model with no tower attached.
    pub(crate) fn admit_image_steps(
        &self,
        text_raw: u64,
        slots: impl IntoIterator<Item = u32>,
    ) -> AmdPluginResult<()> {
        let Some(images) = self
            .models
            .get(&text_raw)
            .and_then(|model| model.images.as_ref())
        else {
            return Ok(());
        };
        let vision = self
            .models
            .get(&images.tower)
            .and_then(resident::LoadedModel::vision_model);
        for slot in slots {
            let rows = vision
                .and_then(|vision| vision.seat(slot as usize))
                .map_or(0, |seat| seat.rows);
            let held = images.seats.get(slot as usize).copied().unwrap_or_default();
            crate::plugin::image_rows::admit_step(held, rows)
                .map_err(|refusal| AmdPluginRefusal::SpeechRefused(refusal.to_string()))?;
        }
        Ok(())
    }

    /// Whether the tower attached to the model `raw` is out stepping (encoding a window on another
    /// card): a prompt word of `raw` waits for it, since it reads that tower's regions.
    fn attached_tower_stepping(&self, raw: u64) -> bool {
        self.models
            .get(&raw)
            .and_then(|model| model.images.as_ref())
            .is_some_and(|images| self.stepping.contains_key(&images.tower))
    }

    /// **The drafter `model_raw`'s target holds goes back to its owner**, if it holds one: the whole
    /// drafter into its owner's hands, or a split kept detached in the target's cards and noted so
    /// (TF-P02-104, 2026-11-20). A target holding none, a second detach among them (a draft pass that
    /// failed gave the drafter back before the host's detach), changes nothing.
    fn return_drafter(&mut self, model_raw: u64) {
        let detached = self.models.get_mut(&model_raw).map_or(
            resident::DetachedDrafter::Nothing,
            resident::LoadedModel::detach_drafter,
        );
        let previous = self.drafter_links.remove(&model_raw);
        match (detached, previous) {
            (resident::DetachedDrafter::Whole(returned), Some(previous)) => {
                if let Some(owner) = self.drafters.get_mut(&previous) {
                    owner.drafter = Some(returned);
                }
            }
            (resident::DetachedDrafter::Gemma4(returned), Some(previous)) => {
                if let Some(owner) = self.drafters.get_mut(&previous) {
                    owner.gemma4 = Some(returned);
                }
            }
            (resident::DetachedDrafter::Nano(returned), Some(previous)) => {
                if let Some(owner) = self.drafters.get_mut(&previous) {
                    owner.nano = Some(returned);
                }
            }
            (resident::DetachedDrafter::Gemma4(_) | resident::DetachedDrafter::Nano(_), None) => {}
            (resident::DetachedDrafter::SplitKept, Some(previous))
                if self.drafters.contains_key(&previous) =>
            {
                self.drafter_holdings.kept(previous, model_raw);
            }
            // a split whose drafter is no longer resident (released while attached), or that no
            // drafter model lent (a card test's), has nobody to come back for it
            (resident::DetachedDrafter::SplitKept, _) => {
                if let Some(held) = self.models.get_mut(&model_raw) {
                    held.drop_kept_split();
                }
            }
            (resident::DetachedDrafter::Whole(_) | resident::DetachedDrafter::Nothing, _) => {}
        }
    }

    /// **A draft pass that failed on the card takes the drafter away, not the target** (review
    /// L5): the drafter goes back to its owner and the target's requests take prompt lookup. A
    /// refusal before any pass (a seat with no context, a token outside the vocabulary) leaves it
    /// attached.
    pub(crate) fn settle_draft(
        &mut self,
        model_raw: u64,
        drafted: AmdPluginResult<usize>,
    ) -> AmdPluginResult<u64> {
        // **a refused draft is its device's last reason** (ABI 42 group 39): the pass runs inside an
        // `Ok` so a failed one can give the drafter back here, which `step_unlocked`'s note never
        // sees, so the refusal (a verify shadow the budget cannot give, `pool_room_short:`, among
        // them) is noted here, before the drafter goes back
        if let Err(refusal) = &drafted {
            let device = self.device_named(DeviceNamedBy::Model(model_raw));
            self.note_refusal(device, refusal);
        }
        if let Err(AmdPluginRefusal::DraftPassFailed(_)) = &drafted {
            self.return_drafter(model_raw);
        }
        Ok(drafted? as u64)
    }

    /// **ABI 84's `verify_call_rows`**: the workspace and its model admitted as every group 22 word's (the context's
    /// structure, its security and its workspace's ownership), then the model's rows ([`Self::model_verify_rows`]),
    /// zero where they are the default.
    pub fn verify_call_rows(&mut self, seat: &SeatContextRepr) -> AmdPluginResult<u64> {
        let model_raw = self.admit_seat(seat, GroupFunction::VerifyCallRows)?;
        Ok(match self.model_verify_rows(model_raw) {
            tenta_device::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS => 0,
            rows => rows,
        })
    }

    /// **The rows one verify call of a model takes** (ABI 84): its resident model's
    /// ([`crate::plugin::resident::LoadedModel::verify_call_rows`]), the default where none is loaded under `raw`.
    pub fn model_verify_rows(&mut self, raw: u64) -> u64 {
        self.resident_model(raw).map_or(
            tenta_device::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS,
            |model| model.verify_call_rows(),
        )
    }

    /// **ABI 86's `let_go_drafting`**: the seat admitted as every group 22 word's, then its model's drafters let it go
    /// (the resident model's `let_go_drafting`).
    pub fn let_go_drafting(&mut self, seat: &SeatContextRepr) -> AmdPluginResult<()> {
        // a context of another incarnation of the device names no seat of this one: refused before the model is touched
        // (the review of 736e5e318)
        self.fence(seat.device_incarnation)?;
        let model_raw = self.admit_seat(seat, GroupFunction::LetGoDrafting)?;
        self.resident_model(model_raw)?.let_go_drafting(seat.slot)
    }

    /// **ABI 92's `hold_drafting`**: zero, no record moves. This backend does not give a live seat's verify records back yet, so
    /// the host reads that holding the seat makes no room and leaves it drafting.
    pub fn hold_drafting(&mut self, seat: &SeatContextRepr) -> AmdPluginResult<u64> {
        self.fence(seat.device_incarnation)?;
        self.admit_seat(seat, GroupFunction::HoldDrafting)?;
        Ok(0)
    }

    /// **ABI 20 group 22's `commit_verified`**: each named seat keeps the first `kept` positions of
    /// its verified run.
    pub fn commit_verified(
        &mut self,
        seat: &SeatContextRepr,
        commits: &[(u32, u64)],
    ) -> AmdPluginResult<u64> {
        let model_raw = self.admit_seat(seat, GroupFunction::CommitVerified)?;
        let committed = self.resident_model(model_raw)?.commit_verified(commits)?;
        Ok(committed as u64)
    }

    /// **ADR-0043's `encode` (group 20)**: each input a whole sequence from position zero on the
    /// seat the context names, each answer into its own destination, complete on return.
    ///
    /// The admission `step_rows` makes — the seat's workspace and the executable's binding to the
    /// `(model, workspace)` pair — and then the model's own: the seat empty, every input inside the
    /// vocabulary and the window, every destination the width its output asks for. The seat holds
    /// no positions afterwards whatever the outcome, which the host reads back.
    pub fn encode(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        inputs: &[crate::plugin::resident::EncodeRequest],
        outputs: &mut [&mut [f32]],
    ) -> AmdPluginResult<u64> {
        let model_raw = self.admit_seat(seat, GroupFunction::Encode)?;
        self.admit_step_executable(executable, model_raw, seat.workspace.0.raw)?;
        let written = self
            .models
            .get_mut(&model_raw)
            .ok_or(AmdPluginRefusal::NoResidentModel(
                "this workspace's model is no longer resident",
            ))?
            .encode(seat.slot, inputs, outputs);
        // **A refused encode is its device's last reason** (ABI 42 group 39): a pass the one byte
        // budget cannot back now names a memory reason, so a host tells it from a held seat
        let device = self.device_of_model(model_raw);
        Ok(self.noted(device, written)? as u64)
    }

    /// **ABI 31 group 32's `get_cross_region`** (ADR-0060): what a seat of the seat's model holds
    /// for the encoder's product, or that it needs none.
    pub fn get_cross_region(
        &mut self,
        seat: &SeatContextRepr,
    ) -> AmdPluginResult<tenta_device::plugin::repr::CrossRegionRepr> {
        let model_raw = self.admit_seat(seat, GroupFunction::GetCrossRegion)?;
        let model = self
            .models
            .get(&model_raw)
            .ok_or(AmdPluginRefusal::NoResidentModel(
                "this workspace's model is no longer resident",
            ))?;
        model.admit_slot(seat.slot)?;
        Ok(model.cross_region())
    }

    /// **ABI 31 group 32's `drop_cross`** (ADR-0060): the seat's cross region released.
    pub fn drop_cross(&mut self, seat: &SeatContextRepr) -> AmdPluginResult<()> {
        let model_raw = self.admit_seat(seat, GroupFunction::DropCross)?;
        self.models
            .get_mut(&model_raw)
            .ok_or(AmdPluginRefusal::NoResidentModel(
                "this workspace's model is no longer resident",
            ))?
            .drop_cross(seat.slot)
    }

    /// **The longest input `encode` takes on this seat's model** — its served window, zero for
    /// none — after the same seat and executable admission `encode` makes. Read by the C entry
    /// before any input's tokens are copied (TF-P02-079 review LOW-5).
    pub fn encode_window(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
    ) -> AmdPluginResult<u64> {
        let model_raw = self.admit_seat(seat, GroupFunction::Encode)?;
        self.admit_step_executable(executable, model_raw, seat.workspace.0.raw)?;
        self.models
            .get(&model_raw)
            .map(crate::plugin::resident::LoadedModel::encode_window)
            .ok_or(AmdPluginRefusal::NoResidentModel(
                "this workspace's model is no longer resident",
            ))
    }

    /// **Whether this seat's model lays out the first position** (ABI 68 `ENCODE_OUTPUT_FIRST_HIDDEN`):
    /// the post-norm cross-encoder alone; a text encoder refuses the code `UNSUPPORTED` before any
    /// work, as on the CPU (`model-encode-first` is the device's declaration).
    pub fn encode_answers_first(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
    ) -> AmdPluginResult<bool> {
        let model_raw = self.admit_seat(seat, GroupFunction::Encode)?;
        self.admit_step_executable(executable, model_raw, seat.workspace.0.raw)?;
        self.models
            .get(&model_raw)
            .map(crate::plugin::resident::LoadedModel::encode_answers_first)
            .ok_or(AmdPluginRefusal::NoResidentModel(
                "this workspace's model is no longer resident",
            ))
    }

    /// **The executable a step word runs on**: bound to exactly the `(model, workspace)` pair the
    /// seat names, and live.
    ///
    /// [`Self::admit_batched_executable`] without the output window, because ADR-0038's word
    /// carries its own destination. The binding rule is the same one, and it is the same
    /// `binding_is_live` comparison, so an executable bound in one process to backend A's model
    /// cannot run backend B's.
    pub(super) fn admit_step_executable(
        &self,
        executable: ExecutableHandle,
        model: u64,
        workspace: u64,
    ) -> AmdPluginResult<()> {
        let raw = self.executable_raw(executable)?;
        let record = self
            .executables
            .get(&raw)
            .filter(|record| !record.invalidated)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))?;
        let bound_to_pair = self.model_bindings.get(&raw) == Some(&(model, workspace));
        if !bound_to_pair
            || !binding_is_live(
                self.workspaces.get(&workspace),
                self.models.get(&model).map(|held| held.device),
                model,
                record.device,
            )
        {
            return Err(AmdPluginRefusal::NoResidentModel(
                "this executable is not bound to the model the seat names",
            ));
        }
        Ok(())
    }

    /// **The executable a batched decode runs on, and the output window its rows land in.**
    ///
    /// The executable must be live and bound, by `bind_model`, to exactly the `(model, workspace)`
    /// pair the seat names: an executable that names another pair cannot be told which model these
    /// rows belong to. The rows land in the writable buffer the executable was bound over, because
    /// group 15 carries no buffer and the binding is the only thing that says where they go.
    ///
    /// A method of its own so the binding rule is witnessed without a card: a resident model needs
    /// an engine cut on one, and an executable, a device and a binding do not.
    pub(super) fn admit_batched_executable(
        &self,
        executable: ExecutableHandle,
        model: u64,
        workspace: u64,
    ) -> AmdPluginResult<(u64, ExecutionBufferRepr)> {
        let raw = self.executable_raw(executable)?;
        let record = self
            .executables
            .get(&raw)
            .filter(|record| !record.invalidated)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))?;
        // **The same rule `execute` admits a bound executable by**: bound to exactly this pair,
        // and the pair still live through `binding_is_live` — the workspace unreleased and holding
        // this model, the model resident on this executable's own device. Comparing the pair alone
        // let an executable bound in one process to backend A's model run backend B's, the moment
        // both happened to share a `(model, workspace)` numbering; one rule, one definition, is what
        // `binding_is_live` is for.
        let bound_to_pair = self.model_bindings.get(&raw) == Some(&(model, workspace));
        if !bound_to_pair
            || !binding_is_live(
                self.workspaces.get(&workspace),
                self.models.get(&model).map(|held| held.device),
                model,
                record.device,
            )
        {
            return Err(AmdPluginRefusal::NoResidentModel(
                "this executable is not bound to the model the seat names",
            ));
        }
        let output = record
            .allocations
            .iter()
            .copied()
            .find(|buffer: &ExecutionBufferRepr| buffer.is_writable())
            .ok_or(AmdPluginRefusal::ExecutableNotBound)?;
        Ok((record.device, output))
    }

    pub fn release_seat(&mut self, seat: &SeatContextRepr) -> AmdPluginResult<()> {
        let raw = self.admit_seat(seat, GroupFunction::ReleaseSeat)?;
        let slot = seat.slot;
        // Giving a seat back is giving back its blocks **and** its reservation: a truncation to
        // nothing alone left the promise standing against every other seat of the pool.
        let released = self.resident_model(raw)?.release_seat(slot);
        self.mirror_attached(raw);
        released
    }

    // ---- seat lifecycle (ABI 41 group 38, ADR-0067 step 3) ------------------------------------

    /// **`acquire_seat`**: the lowest free seat id of the workspace and its state slot, or the pool
    /// that is empty with nothing taken. The context names the workspace, slot zero.
    pub fn acquire_seat(
        &mut self,
        seat: &SeatContextRepr,
    ) -> AmdPluginResult<tenta_device::plugin::repr::SeatAcquireRepr> {
        if seat.slot != 0 {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "acquire_seat names the workspace, slot zero",
            ));
        }
        let raw = self.admit_seat(seat, GroupFunction::AcquireSeat)?;
        let (mut answer, mut record) = self.resident_model(raw)?.acquire_seat()?;
        // **a dry state record with records given back still waiting for the card** (the committed
        // queue of 2026-11-20): the model's own credit first (the supply's, which names what still
        // waits), and only where records still wait after it the work the card's other models left
        // committed is waited and the acquire asked once more. The dry acquire took no seat, but its
        // map had already given back what a dry map gives (the drafter's spare rings, the pool's top
        // key/value extents, blocks spilled to a host store), and a second dry acquire gives those
        // back again
        let no_seat = tenta_device::plugin::repr::SeatAcquireRepr::NO_SEAT;
        if answer.seat == no_seat && matches!(record, Some(AmdPluginRefusal::RecordsShort { .. })) {
            let model = self.observed_model(raw)?;
            if model.seat_supply().is_ok()
                && model.records_waiting()
                && self.settle_beside(raw, "acquire_seat") > 0
            {
                (answer, record) = self.observed_model(raw)?.acquire_seat()?;
            }
        }
        // **an exhausted answer is a refusal the host reads the device's record after** (ABI 42
        // group 39), and it always has one: a state record the one byte budget could not back
        // (`records-short bytes=<N> need=state`, `MEMORY`), a pool whose every slot an acquired seat
        // holds (`state-pages: ..`, `OTHER`), an id range all acquired (`seat-ids: ..`, `OTHER`), so
        // an older word's `records-short` is never read as this answer's amount
        let device = self.device_of_model(raw);
        self.note_acquired(device, &answer, record.as_ref());
        Ok(answer)
    }

    /// **The record an `acquire_seat` answer leaves on its device** (ABI 42 group 39): the record
    /// the answer names (every exhausted answer names one: `records-short bytes=<N> need=state`,
    /// `state-pages: ..` or `seat-ids: ..`), none for an exhausted answer that named none (no
    /// road answers one today), and the record as it was for a seat taken.
    pub(crate) fn note_acquired(
        &mut self,
        device: Option<u64>,
        answer: &tenta_device::plugin::repr::SeatAcquireRepr,
        record: Option<&AmdPluginRefusal>,
    ) {
        match record {
            Some(record) => self.note_refusal(device, record),
            None if answer.exhausted
                != tenta_device::plugin::repr::SeatAcquireRepr::EXHAUSTED_NONE =>
            {
                self.note_no_record(device);
            }
            None => {}
        }
    }

    /// **`retire_seat`**: gives an acquired seat back. `INVALID` for one nobody acquired, `BUSY`
    /// while it holds blocks, positions or a verify.
    pub fn retire_seat(&mut self, seat: &SeatContextRepr) -> AmdPluginResult<()> {
        let raw = self.admit_seat(seat, GroupFunction::RetireSeat)?;
        let retired = self.resident_model(raw)?.retire_seat(seat.slot);
        self.mirror_attached(raw);
        retired
    }

    /// **`pin_seat`** (ABI 53): pins the seat, or lifts its pin; the seat's blocks spill to the host
    /// store only when no unpinned seat's can. A word past 1 is refused before the backend.
    pub fn pin_seat(&mut self, seat: &SeatContextRepr, pinned: u32) -> AmdPluginResult<()> {
        let raw = self.admit_seat(seat, GroupFunction::PinSeat)?;
        if pinned > 1 {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "pin_seat takes 0 or 1",
            ));
        }
        self.resident_model(raw)?.pin_seat(seat.slot, pinned == 1)
    }

    /// **ABI 56 `spill_seat`**: up to `blocks` of the seat's oldest unshared blocks moved to its
    /// model's host store, the freed card room given back to the card's ledger; the blocks moved.
    /// Zero blocks is answered zero by the host before this.
    pub fn spill_seat(&mut self, seat: &SeatContextRepr, blocks: u64) -> AmdPluginResult<u64> {
        let raw = self.admit_seat(seat, GroupFunction::SpillSeat)?;
        let moved = self.resident_model(raw)?.spill_seat(seat.slot, blocks)?;
        debug_assert!(moved <= blocks, "a spill of {blocks} blocks moved {moved}");
        Ok(moved)
    }

    /// **`get_seat_supply`** (advisory): how many seats `acquire_seat` could take now.
    pub fn get_seat_supply(
        &mut self,
        seat: &SeatContextRepr,
    ) -> AmdPluginResult<tenta_device::plugin::repr::SeatSupplyRepr> {
        if seat.slot != 0 {
            return Err(AmdPluginRefusal::MalformedStepPayload(
                "get_seat_supply names the workspace, slot zero",
            ));
        }
        let raw = self.admit_seat(seat, GroupFunction::GetSeatSupply)?;
        let mut supply = self.resident_model(raw)?.seat_supply()?;
        // **records given back still waiting for the card after the model's own credit** (the
        // committed queue of 2026-11-20): the work the card's other models left committed is waited
        // (nothing of theirs started) and the supply credited and read again
        if self.observed_model(raw)?.records_waiting() {
            self.name_card_queues(raw);
            if self.settle_beside(raw, "get_seat_supply") > 0 {
                supply = self.observed_model(raw)?.seat_supply()?;
                if self.observed_model(raw)?.records_waiting() {
                    self.name_card_queues(raw);
                }
            }
        }
        Ok(supply)
    }

    /// **Waits the work every OTHER resident model of `raw`'s cards left committed** (the committed
    /// queue of 2026-11-20, ADR-0032): asked only where `raw`'s own credit left given-back pieces
    /// waiting for a card to retire them (its own records or a neighbour's parked pieces,
    /// `LoadedModel::records_waiting`), or where `raw`'s placement read finds a card holding a parked
    /// piece (`get_seat_capacity`); never on the ordinary seating road. A retirement waits
    /// for every queue of the card at once, and a model that left its queue committed (a draft
    /// ahead, a commit's replay behind, a copy whose completion nobody read) keeps it so until its
    /// own next word, which may be many seconds away beside a busy neighbour. Each such model waits
    /// only what it already committed, without taking it from its own waiter, and starts nothing of
    /// its own (`LoadedModel::settle_left_work`); the longest wait is that model's committed work,
    /// up to 120 s a wait on a card that never completes (each chained lane, the plan left running,
    /// the replay behind, on every one of its mixed cards), at worst in the cells an active pass it
    /// left running, to its completion. A fenced model is not asked (its cards no longer hold one
    /// state). The models settled; zero where `raw` shares no card.
    fn settle_beside(&mut self, raw: u64, word: &str) -> usize {
        let Some(cards) = self.models.get(&raw).map(resident::LoadedModel::card_ids) else {
            return 0;
        };
        let beside = models_beside(
            raw,
            &cards,
            self.models
                .iter()
                .filter(|(_, model)| model.fenced.is_none())
                .map(|(other, model)| (*other, model.card_ids())),
        );
        for other in &beside {
            if let Some(model) = self.models.get_mut(other) {
                model.settle_left_work();
            }
        }
        if crate::diagnostics::on(crate::diagnostics::Instrument::SeatTrace) && !beside.is_empty() {
            eprintln!(
                "tenta-backend-amd settle_beside model={raw} word={word} settled={beside:?} \
                 diagnostic=true"
            );
        }
        beside.len()
    }

    /// **The card-wide advance** (ADR-0069 step 3, slice 3a-3b; the step 3 note's §3.7): every word
    /// that names `raw` also reads and feeds every other unfenced resident model's copies on the cards
    /// `raw`'s model runs on ([`resident::LoadedModel::advance_left_work`]: each card's job table and
    /// the model's transfers moved on, no wait), so a model left idle beside a busy neighbour keeps
    /// no group 44 move or spill job unfed and no queue committed until its own next word
    /// (`702745b27`'s committed queue). A model out stepping is not in the map and is skipped; a
    /// fenced model is not asked. Nothing any word of the other model sees changes: what its own
    /// poll would do, beside a step it left in flight too.
    pub(super) fn advance_beside(&mut self, raw: u64) {
        let Some(cards) = self.models.get(&raw).map(resident::LoadedModel::card_ids) else {
            return;
        };
        let beside = models_beside(
            raw,
            &cards,
            self.models
                .iter()
                .filter(|(_, model)| model.fenced.is_none())
                .map(|(other, model)| (*other, model.card_ids())),
        );
        for other in beside {
            if let Some(model) = self.models.get_mut(&other) {
                model.advance_left_work();
            }
        }
    }

    /// **Every resident model that shares a card with `raw`'s, with its queues by serial and what
    /// it left on them** (a diagnostic, `--diagnostics seat-trace`): one `tenta-backend-amd
    /// card_queues` line a model, the asking one named, when `raw`'s seat supply found records
    /// given back waiting for a card to retire them.
    fn name_card_queues(&mut self, raw: u64) {
        if !crate::diagnostics::on(crate::diagnostics::Instrument::SeatTrace) {
            return;
        }
        let Some(cards) = self.models.get(&raw).map(resident::LoadedModel::card_ids) else {
            return;
        };
        let lines: Vec<String> = self
            .models
            .iter()
            .filter(|(_, model)| model.card_ids().iter().any(|card| cards.contains(card)))
            .map(|(other, model)| {
                format!(
                    "tenta-backend-amd card_queues model={other} asking={} in_flight={} \
                     chained={} queues={} diagnostic=true",
                    if *other == raw { "yes" } else { "no" },
                    model.in_flight.is_live(),
                    model.chained.is_live(),
                    model.queues_named()
                )
            })
            .collect();
        let census = lines.join("\n");
        if let Some(model) = self.models.get_mut(&raw)
            && model.card_queues_named.as_deref() != Some(census.as_str())
        {
            eprintln!("{census}");
            model.card_queues_named = Some(census);
        }
    }

    // ---- serving support (ADR-0037, group 16) -------------------------------------------------

    /// Sets the prefix-store budget of the seat's workspace. The slot is admitted and not used.
    pub fn set_prefix_store_budget(
        &mut self,
        seat: &SeatContextRepr,
        bytes: u64,
    ) -> AmdPluginResult<()> {
        let raw = self.admit_seat(seat, GroupFunction::SetPrefixStoreBudget)?;
        let model = self.resident_model(raw)?;
        model.admit_slot(seat.slot)?;
        model.set_prefix_store_budget(bytes)
    }

    // ---- recurrent-state snapshots (ABI 27 group 29, ADR-0053) -------------------------------

    /// **ABI 27 group 29 `set_snapshot_budget`**: the snapshot store budget of the seat's
    /// workspace. The slot is admitted and not used, as group 16's budget's is.
    pub fn set_snapshot_budget(
        &mut self,
        seat: &SeatContextRepr,
        bytes: u64,
    ) -> AmdPluginResult<()> {
        let raw = self.admit_seat(seat, GroupFunction::SetSnapshotBudget)?;
        let model = self.resident_model(raw)?;
        model.admit_slot(seat.slot)?;
        model.set_snapshot_budget(bytes)
    }

    /// **ABI 27 group 29 `get_snapshot_store`**: the snapshot store of the seat's workspace. The
    /// slot is admitted and not used, as the ledger's is.
    pub fn get_snapshot_store(
        &mut self,
        seat: &SeatContextRepr,
    ) -> AmdPluginResult<tenta_device::plugin::repr::SnapshotStoreRepr> {
        let raw = self.admit_seat(seat, GroupFunction::GetSnapshotStore)?;
        let model = self.observed_model(raw)?;
        model.admit_slot(seat.slot)?;
        model.snapshot_store()
    }

    /// The placement ledger of the seat's workspace. The slot is admitted and not used.
    pub fn get_placement_ledger(
        &mut self,
        seat: &SeatContextRepr,
    ) -> AmdPluginResult<PlacementLedgerRepr> {
        let raw = self.admit_seat(seat, GroupFunction::GetPlacementLedger)?;
        let model = self.observed_model(raw)?;
        model.admit_slot(seat.slot)?;
        model.placement_ledger()
    }

    /// **The bytes of the seat's model its spill file streams** (ADR-0040 §4). The slot is
    /// admitted and not used, as the ledger's is.
    pub fn get_weights_on_disk(
        &mut self,
        seat: &SeatContextRepr,
    ) -> AmdPluginResult<tenta_device::plugin::repr::WeightsOnDiskRepr> {
        let raw = self.admit_seat(seat, GroupFunction::GetWeightsOnDisk)?;
        let model = self.observed_model(raw)?;
        model.admit_slot(seat.slot)?;
        model.weights_on_disk()
    }

    /// The device time of the seat's last step, in nanoseconds, or `u64::MAX`.
    pub fn last_step_occupancy(&mut self, seat: &SeatContextRepr) -> AmdPluginResult<u64> {
        let raw = self.admit_seat(seat, GroupFunction::LastStepOccupancy)?;
        self.observed_model(raw)?.last_step_occupancy(seat.slot)
    }

    fn admit_buffer(
        &self,
        owner: u64,
        buffer: ExecutionBufferRepr,
    ) -> AmdPluginResult<(u64, usize, usize)> {
        let held = self
            .allocations
            .get(&buffer.allocation)
            .filter(|record| record.device == owner && !record.freed)
            .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Allocation))?;
        Self::admit_range(buffer.offset, buffer.length, held.bytes)?;
        let start = usize::try_from(buffer.offset).map_err(|_| {
            AmdPluginRefusal::RangeOutsideAllocation {
                offset: buffer.offset,
                length: buffer.length,
                size: held.bytes,
            }
        })?;
        let length = usize::try_from(buffer.length).map_err(|_| {
            AmdPluginRefusal::RangeOutsideAllocation {
                offset: buffer.offset,
                length: buffer.length,
                size: held.bytes,
            }
        })?;
        Ok((buffer.allocation, start, length))
    }

    /// Executes a region, transforming input bytes into output buffers.
    pub fn execute(
        &mut self,
        executable: ExecutableHandle,
        identity: &BackendSubmitIdentity,
        preconditions: &[StateRepresentationRequirementRepr],
        publication_contracts: &[ContentHashRepr],
        buffers: ExecutionBuffers<'_>,
    ) -> AmdPluginResult<ExecuteResultRepr> {
        let whole = tenta_device::hot_trace::Span::inner();
        let mut leg = tenta_device::hot_trace::Span::inner();
        self.admit_call(GroupFunction::Execute)?;
        if preconditions.is_empty() || publication_contracts.is_empty() {
            return Err(AmdPluginRefusal::ExecuteWithoutPreconditions);
        }
        let raw = self.executable_raw(executable)?;
        // **Read, not cloned.** The record used to be cloned on every call, its replay map
        // included; the three facts this call needs are copied out instead.
        let (device, replay, observed) = {
            let record = self
                .executables
                .get(&raw)
                .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))?;
            if record.invalidated {
                return Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable));
            }
            if record.constraint.is_none() {
                return Err(AmdPluginRefusal::ExecutableNotBound);
            }
            let key = AmdSubmissionKey::of(identity);
            (
                record.device,
                record.executed.get(&key).copied(),
                record.already_observed(&key),
            )
        };
        self.admit_identity(device, identity)?;

        let digest = precondition_digest(preconditions);
        let key = AmdSubmissionKey::of(identity);
        if let Some(replay) = replay {
            return Ok(ExecuteResultRepr {
                struct_size: std::mem::size_of::<ExecuteResultRepr>(),
                event: EventHandle::new(replay.event, self.generation),
                observed_submission_intent: identity.submission_intent,
                observed_precondition_digest: digest,
                observed_security: identity.security,
                output_bytes_written: replay.output_bytes_written,
            });
        }
        // A repeat of a submission whose event was already waited on has no replay record left,
        // and it is refused rather than run a second time.
        if observed {
            return Err(AmdPluginRefusal::ExecutionAlreadyObserved {
                intent: identity.submission_intent,
            });
        }

        for buffer in buffers.inputs {
            if !buffer.is_readable() {
                return Err(AmdPluginRefusal::MalformedStruct(
                    "input buffer is not readable",
                ));
            }
            self.admit_buffer(device, *buffer)?;
        }
        for buffer in buffers.outputs {
            if !buffer.is_writable() {
                return Err(AmdPluginRefusal::MalformedStruct(
                    "output buffer is not writable",
                ));
            }
            self.admit_buffer(device, *buffer)?;
        }

        let _ = leg.lap(tenta_device::hot_trace::Point::AmdExecutePreamble);
        let input_bytes = self.read_inputs(device, &buffers)?;
        let _ = leg.lap(tenta_device::hot_trace::Point::AmdExecuteReadInputs);
        // the text model whose prompt chunk took image rows, for its tower's record below (ABI 38)
        let mut image_fed: Option<u64> = None;
        // **Which model this execute is for, from the executable's own binding when it has one.**
        //
        // ADR-0034 Stage 2: `bind_model` associated this executable with a `(model, workspace)`
        // pair, so a card holding two resident models in one process serves both — an execute
        // bound to A answers A's rows. A binding whose model is gone refuses: it never falls back
        // to whatever else the device holds, and never to the byte transform below, because a
        // caller that named a model and got another's rows — or no model's — got a wrong answer.
        //
        // An executable with no binding keeps Stage 1's rule: one resident model on its device
        // means a model step, no resident model means this backend is being driven by the ABI
        // conformance suite or by the serving-step probe, neither of which loads one, and the
        // declared byte transform below is what they assert against. ADR-0034 Stage 3 removes that
        // arm together with the direct path.
        // **Live means the whole identity it was bound to still stands**: the workspace is the one
        // named, unreleased and holding this model, and the model is resident on this
        // executable's own device. A release of the workspace alone used to leave it running.
        let binding = bound_model(&self.model_bindings, raw, |model, workspace| {
            binding_is_live(
                self.workspaces.get(&workspace),
                self.models.get(&model).map(|held| held.device),
                model,
                device,
            )
        });
        let target = match binding {
            ExecutableModel::Bound(model) => Some(model),
            ExecutableModel::Stale => {
                return Err(AmdPluginRefusal::NoResidentModel(
                    "this executable is bound to a model that is no longer resident",
                ));
            }
            ExecutableModel::Unbound => the_one_resident(
                self.models.iter().map(|(raw, model)| (*raw, model.device)),
                device,
            )?,
        };
        let written = match target {
            Some(model_raw) => {
                self.models
                    .get(&model_raw)
                    .ok_or(AmdPluginRefusal::NoResidentModel(
                        "the resident model was released inside this call",
                    ))?
                    .admit_vocabulary_head()?;
                let (vocabulary, window, seats) = self
                    .models
                    .get(&model_raw)
                    .map(|held| (held.vocabulary, held.window, held.seats))
                    .ok_or(AmdPluginRefusal::NoResidentModel(
                        "the resident model was released inside this call",
                    ))?;
                let request = resident::decode_step_payload(&input_bytes)?;
                // **The seat is the payload's, and which framing may name it is the binding's.**
                let seat = step_seat(
                    matches!(binding, ExecutableModel::Bound(_)),
                    request.seat,
                    seats,
                )?;
                let count = request.tokens.len();
                let end = request.first_position.checked_add(count as u64).ok_or(
                    AmdPluginRefusal::PositionOutsideWindow {
                        first: request.first_position,
                        count,
                        window,
                    },
                )?;
                if window != 0 && end > window {
                    return Err(AmdPluginRefusal::PositionOutsideWindow {
                        first: request.first_position,
                        count,
                        window,
                    });
                }
                // **The image rows this chunk substitutes** (ABI 38), planned and read before
                // anything moves; `None` for a model with no tower attached.
                let feed = self.image_feed(
                    model_raw,
                    &[(
                        u32::try_from(seat).unwrap_or(u32::MAX),
                        request.first_position,
                        request.tokens.as_slice(),
                    )],
                )?;
                image_fed = feed.as_ref().map(|_| model_raw);
                let row_bytes =
                    vocabulary
                        .checked_mul(4)
                        .ok_or(AmdPluginRefusal::NoResidentModel(
                            "this model's row exceeds a usize",
                        ))?;
                let [output] = buffers.outputs else {
                    return Err(AmdPluginRefusal::MalformedStepPayload("output row width"));
                };
                let (_, start, length) = self.admit_buffer(device, *output)?;
                // One row, exactly. See `admit_output_window`.
                admit_output_window(length, row_bytes)?;
                // **The engine reads the row straight into the output allocation**, which is host
                // memory: no vector per step, no second copy. `step_into` refuses a row that is
                // not one vocabulary wide.
                let models = &mut self.models;
                let allocation = self
                    .allocations
                    .get_mut(&output.allocation)
                    .filter(|record| record.device == device && !record.freed)
                    .ok_or(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Allocation))?;
                let into = row_window(allocation, start, row_bytes)?;
                let engine = tenta_device::hot_trace::Span::inner();
                let model = models
                    .get_mut(&model_raw)
                    .ok_or(AmdPluginRefusal::NoResidentModel(
                        "the resident model was released inside this call",
                    ))?;
                // A seat waiting for its verify's commit is `BUSY`, as on every other word.
                model.admit_not_pending(u32::try_from(seat).unwrap_or(u32::MAX))?;
                model.ensure_seat(u32::try_from(seat).unwrap_or(u32::MAX))?;
                model.with_image_feed(feed.as_ref(), |model| {
                    model
                        .step_into(seat, &request, into)
                        .map_err(|error| device_refusal(&error))
                })?;
                engine.stop(tenta_device::hot_trace::Point::AmdExecuteStep);
                row_bytes as u64
            }
            None => {
                let mut produced: Vec<u8> = input_bytes
                    .iter()
                    .copied()
                    .map(|byte| byte.wrapping_mul(3).wrapping_add(7))
                    .collect();
                if produced.is_empty() && !buffers.outputs.is_empty() {
                    produced = (0..4096_u32)
                        .map(|i| (i.wrapping_mul(3).wrapping_add(7)) as u8)
                        .collect();
                }
                let mut written = 0_u64;
                let mut cursor = 0_usize;
                for buffer in buffers.outputs {
                    let (_, _, length) = self.admit_buffer(device, *buffer)?;
                    // **An input narrower than the row it answers leaves the poison past its end**,
                    // and not the transform of the zeros the rest of the input allocation holds.
                    // The step payload is `16 + 4n` bytes and the row is a whole vocabulary, so the
                    // two are never the same width; a caller that bound the whole input allocation
                    // instead of the declared window produces a different row at the first tail
                    // index. See `resident::execute_tail`.
                    let available = produced.len().saturating_sub(cursor).min(length);
                    let mut to_write = Vec::with_capacity(length);
                    to_write.extend_from_slice(
                        produced
                            .get(cursor..cursor.saturating_add(available))
                            .unwrap_or_default(),
                    );
                    for index in available..length {
                        to_write.push(resident::execute_tail(index));
                    }
                    self.place_output(device, *buffer, &to_write)?;
                    cursor = cursor.saturating_add(length);
                    written = written.saturating_add(to_write.len() as u64);
                }
                written
            }
        };

        if let Some(text) = image_fed {
            self.mirror_attached(text);
        }
        let mut leg = tenta_device::hot_trace::Span::inner();
        let event = self.completed_event();
        if let Some(record) = self.executables.get_mut(&raw) {
            record.executed.insert(
                key,
                ExecutedRecord {
                    event: event.0.raw,
                    output_bytes_written: written,
                },
            );
            // Held until the caller waits on the event; see `wait_event`.
            self.live_executions.insert(event.0.raw, (raw, key));
        }
        self.schedule_delivery();
        let _ = leg.lap(tenta_device::hot_trace::Point::AmdExecuteEpilogue);
        whole.stop(tenta_device::hot_trace::Point::AmdExecute);
        Ok(ExecuteResultRepr {
            struct_size: std::mem::size_of::<ExecuteResultRepr>(),
            event,
            observed_submission_intent: identity.submission_intent,
            observed_precondition_digest: digest,
            observed_security: identity.security,
            output_bytes_written: written,
        })
    }
}

/// **The one model resident on `device`, decided over the models a backend holds.**
///
/// A free function over `(handle, device)` pairs rather than a line inside
/// [`AmdBackend::resident_on`], for the reason [`AmdBackend::admit_single_context`] is one: a
/// `LoadedModel` cannot exist without an engine cut on a card, so a rule written inside the lookup
/// can only be witnessed on the card. Here the rule is a value decision and
/// `more_than_one_resident_model_on_one_device_is_refused` exercises all three of its answers.
///
/// Stage 1's association rule, and it is temporary. ABI 10 has no way to name a model in a bind or
/// an execute, so an execute uses the one resident model of its executable's device and refuses
/// when there is not exactly one. ADR-0034's Stage 2 adds `bind_model` — raised to an acceptance
/// criterion of that stage by the 2026-09-18 review — and this rule is deleted with it.
pub(super) fn the_one_resident(
    models: impl Iterator<Item = (u64, u64)>,
    device: u64,
) -> AmdPluginResult<Option<u64>> {
    let mut found = None;
    for (raw, held) in models {
        if held == device {
            if found.is_some() {
                return Err(AmdPluginRefusal::NoResidentModel(
                    "this device holds more than one resident model and an ABI 10 execute \
                     cannot name which",
                ));
            }
            found = Some(raw);
        }
    }
    Ok(found)
}

/// **What an executable's binding says about which model an execute is for.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ExecutableModel {
    /// `bind_model` was never called for this executable: Stage 1's single-resident rule applies.
    Unbound,
    /// Bound to a model this backend still holds.
    Bound(u64),
    /// Bound to a model this backend no longer holds. Refused, never resolved to another model.
    Stale,
}

/// **The model an execute is for, from the executable's own binding.**
///
/// A free function over the binding map rather than a line inside `execute`, for the reason
/// [`the_one_resident`] is one: a `LoadedModel` cannot exist without an engine cut on a card, so a
/// rule written inside the lookup can only be witnessed on the card. Here it is a value decision
/// and `a_bound_executable_names_its_own_model` exercises all three of its answers.
///
/// A binding whose model was released is [`ExecutableModel::Stale`] and not
/// [`ExecutableModel::Unbound`]: it answered "unbound" once, which sent `execute` to Stage 1's
/// single-resident fallback, so an executable bound to a released model ran the other model on the
/// card — or, with none left, the conformance byte transform.
///
/// `live` is asked of the whole `(model, workspace)` pair the executable was bound to, so a binding
/// whose workspace was released is stale too — see [`binding_is_live`].
pub(super) fn bound_model(
    bindings: &BTreeMap<u64, (u64, u64)>,
    executable: u64,
    live: impl Fn(u64, u64) -> bool,
) -> ExecutableModel {
    match bindings.get(&executable) {
        None => ExecutableModel::Unbound,
        Some((model, workspace)) if live(*model, *workspace) => ExecutableModel::Bound(*model),
        Some(_) => ExecutableModel::Stale,
    }
}

/// **Whether the pair an executable was bound to still names what it named at the bind.**
///
/// Every group-15 call admits its seat only through a workspace that is not released, and an
/// `execute` on a bound executable is a step on one of those seats, so it is admitted by the same
/// rule: the workspace it was bound to must still be held, unreleased, and hold this model; and the
/// model must be resident on the executable's own device. The workspace is compared by the handle
/// the bind named, so a binding cannot outlive its workspace into another attached over the same
/// engine seats — a later workspace is a different handle.
///
/// A free function over the values so each clause is witnessed without a card.
pub(super) fn binding_is_live(
    workspace: Option<&resident::WorkspaceRecord>,
    model_device: Option<u64>,
    model: u64,
    device: u64,
) -> bool {
    workspace.is_some_and(|record| !record.released && record.model == Some(model))
        && model_device == Some(device)
}

/// **One destination per step, each exactly one vocabulary wide** (ADR-0038), checked before the
/// first seat moves.
///
/// The host's own `admit_row_destinations` refuses destinations that are not one per step at one
/// width, but it does not know this model's vocabulary and cannot: a uniform width that is not the
/// vocabulary passes it and arrives here. A narrower destination would be handed a row's words
/// written past its end, and a wider one would leave words nothing wrote.
///
/// A free function over the values, for [`binding_is_live`]'s reason: the rule is witnessed without
/// a card.
/// **A greedy word's answers in its own order** (ADR-0063): one per flag, a flag of `0` taking the
/// next row (each exactly `vocabulary` wide) and a flag of `1` the next pick, every row and every
/// pick taken exactly once. The words' own admission (`admit_*_greedy_request`) has held the
/// counts already; this is the plugin's own check before anything moves.
pub(super) fn greedy_answers<'a>(
    flags: &[u8],
    rows: &'a mut [&mut [f32]],
    picks: &'a mut [tenta_device::plugin::repr::GreedyPickRepr],
    vocabulary: usize,
) -> AmdPluginResult<Vec<RowAnswer<'a>>> {
    let picked = flags.iter().filter(|flag| **flag == 1).count();
    if flags.iter().any(|flag| *flag > 1)
        || picked != picks.len()
        || flags.len() - picked != rows.len()
        || rows.iter().any(|row| row.len() != vocabulary)
    {
        return Err(AmdPluginRefusal::MalformedStepPayload(
            "a greedy word's flags, rows and picks do not agree",
        ));
    }
    let mut rows = rows.iter_mut();
    let mut picks = picks.iter_mut();
    flags
        .iter()
        .map(|flag| {
            let answer = if *flag == 1 {
                picks.next().map(RowAnswer::Pick)
            } else {
                rows.next().map(|row| RowAnswer::Row(row))
            };
            answer.ok_or(AmdPluginRefusal::MalformedStepPayload(
                "a greedy word's flags, rows and picks do not agree",
            ))
        })
        .collect()
}

/// **A sampled word's answers in its own order** (ABI 45 group 42): one per kind, `0` taking the
/// next row (each exactly `vocabulary` wide), `1` the next greedy pick and `2` the next sampled pick
/// under its own entry of `params`, every row and pick taken exactly once. The words' own admission
/// (`admit_*_sampled_request`) has held the counts and the parameters already; this is the plugin's
/// own check before anything moves.
pub(super) fn sampled_answers<'a>(
    kinds: &[u8],
    params: &[tenta_device::plugin::repr::SamplingParamsRepr],
    rows: &'a mut [&mut [f32]],
    greedy: &'a mut [tenta_device::plugin::repr::GreedyPickRepr],
    sampled: &'a mut [tenta_device::plugin::repr::SampledPickRepr],
    vocabulary: usize,
) -> AmdPluginResult<Vec<RowAnswer<'a>>> {
    let count = |kind: u8| kinds.iter().filter(|held| **held == kind).count();
    let width = u32::try_from(vocabulary).unwrap_or(u32::MAX);
    if kinds.iter().any(|kind| *kind > 2)
        || params.len() != kinds.len()
        || count(0) != rows.len()
        || count(1) != greedy.len()
        || count(2) != sampled.len()
        || rows.iter().any(|row| row.len() != vocabulary)
        || kinds
            .iter()
            .zip(params)
            .any(|(kind, entry)| *kind == 2 && entry.admit(width).is_err())
    {
        return Err(AmdPluginRefusal::MalformedStepPayload(
            "a sampled word's kinds, parameters, rows and picks do not agree",
        ));
    }
    let mut rows = rows.iter_mut();
    let mut greedy = greedy.iter_mut();
    let mut sampled = sampled.iter_mut();
    kinds
        .iter()
        .zip(params)
        .map(|(kind, entry)| {
            let answer = match kind {
                2 => sampled.next().map(|pick| RowAnswer::Sampled(*entry, pick)),
                1 => greedy.next().map(RowAnswer::Pick),
                _ => rows.next().map(|row| RowAnswer::Row(row)),
            };
            answer.ok_or(AmdPluginRefusal::MalformedStepPayload(
                "a sampled word's kinds, parameters, rows and picks do not agree",
            ))
        })
        .collect()
}

pub(super) fn admit_step_destinations(
    steps: usize,
    vocabulary: usize,
    rows: &[&mut [f32]],
) -> AmdPluginResult<()> {
    if rows.len() != steps || rows.iter().any(|row| row.len() != vocabulary) {
        return Err(AmdPluginRefusal::MalformedStepPayload(
            "a row destination that is not one vocabulary wide",
        ));
    }
    Ok(())
}

/// **The window of an output allocation that logits rows are read straight into.**
///
/// `bytes` from `at`, as the `f32` words the engines fill: the one place a row lands in an output
/// allocation, for the single-row `execute` and the batched decode alike. An ABI allocation is host
/// memory ([`AmdBackend::alloc`]), so the engine's own read of its logits is the only copy. An
/// allocation with no card mapping behind it — the headless arm of `alloc`, where no model can be
/// resident — has nowhere a model's row can be read into and is refused rather than skipped.
///
/// **An offset that is not a whole `f32` is the caller's malformed argument**, refused here before
/// the memory is touched. `admit_buffer` admits any byte offset inside the allocation, and the word
/// view below refuses a misaligned one with an I/O error, which would reach the host as
/// `DEVICE_LOST`: an uncertain device that fences, for what is an argument it can simply refuse.
/// An allocation's base is page aligned, so the offset alone decides the alignment.
fn row_window(
    allocation: &mut SharedAllocation,
    at: usize,
    bytes: usize,
) -> AmdPluginResult<&mut [f32]> {
    if !at.is_multiple_of(std::mem::align_of::<f32>()) {
        return Err(AmdPluginRefusal::MalformedStepPayload(
            "an output offset that is not a whole f32",
        ));
    }
    let buffer = allocation
        .buffer
        .as_mut()
        .ok_or(AmdPluginRefusal::NoResidentModel(
            "an output allocation with no card mapping cannot hold a model's rows",
        ))?;
    if !bytes.is_multiple_of(4) {
        return Err(AmdPluginRefusal::MalformedStepPayload("output row width"));
    }
    buffer
        .f32_window_mut(at, bytes / 4)
        .map_err(|error| device_refusal(&error))
}

/// **ABI 19: a policy's prompt pass is at most the longest one this backend answers it cuts**
/// (`PlacementCapabilitiesRepr::prefill_chunk_positions`, `kernels::working::longest_pass`);
/// the model's own pass is its plan's (ABI 22). A longer one is refused `INVALID`, never clamped;
/// zero is the policy's own admission's refusal. The refusal is
/// [`AmdPluginRefusal::PlacementUnanswered`], whose cases already include "a prefill chunk it does
/// not cut": the policy asks for a figure this backend's report does not answer.
pub(crate) fn admit_prefill_chunk(policy: &WorkspacePolicyRepr) -> AmdPluginResult<()> {
    let cut = crate::kernels::working::longest_pass() as u64;
    if policy.prefill_chunk_tokens == 0 || policy.prefill_chunk_tokens > cut {
        return Err(AmdPluginRefusal::PlacementUnanswered(format!(
            "a prompt pass of {} positions: this backend's engines are cut for passes of at most \
         {cut}",
            policy.prefill_chunk_tokens
        )));
    }
    Ok(())
}

/// [`row_window`] over an output allocation with no card mapping, for the refusals it makes before
/// it reads the mapping; a mapped allocation needs a card.
#[cfg(test)]
pub(super) fn row_window_of_a_headless_allocation(at: usize, bytes: usize) -> AmdPluginResult<()> {
    let mut allocation = SharedAllocation {
        buffer: None,
        host_buffer: Some(vec![0; 64]),
        device: 1,
        bytes: 64,
        freed: false,
    };
    row_window(&mut allocation, at, bytes).map(|_| ())
}

/// **The seat a model step runs on, as a value decision.**
///
/// An executable bound to a model sends the seat framing and its step runs on the seat the payload
/// names, which must be one of the workspace's; the plain framing from a bound executable is
/// refused, because it names no seat and running it on seat zero would run another request's
/// sequence. An executable with no binding sends the plain framing and runs on seat zero by Stage
/// 1's rule; the seat framing from one is refused, because a seat of which workspace is exactly
/// what a missing binding cannot say.
///
/// `a_step_runs_on_the_seat_its_payload_names` exercises every answer.
pub(super) fn step_seat(bound: bool, seat: Option<u32>, seats: usize) -> AmdPluginResult<usize> {
    match (bound, seat) {
        (true, Some(seat)) if (seat as usize) < seats => Ok(seat as usize),
        (true, Some(_)) => Err(AmdPluginRefusal::MalformedStepPayload(
            "a seat outside this workspace's seats",
        )),
        (true, None) => Err(AmdPluginRefusal::MalformedStepPayload(
            "input header: a model-bound executable's step names its seat",
        )),
        (false, None) => Ok(0),
        (false, Some(_)) => Err(AmdPluginRefusal::MalformedStepPayload(
            "input header: a seat named by an executable bound to no model",
        )),
    }
}

/// **What a model execute may declare as its output window: one logits row, exactly.**
///
/// The rule is exact equality and not a whole multiple of the row, and the choice is the design's
/// rather than a convenience. A model step answers the logits of **one** position — that is what
/// [`crate::plugin::resident::LoadedModel::step_into`] writes and what `ModelStepExecutor` is
/// defined to hand back — and ABI 10 carries no seat, so a second row in the window has no sender: there is
/// nothing this call could put in it. The two ways of admitting a wider window are both worse than
/// refusing it. Writing the first row and leaving the rest publishes the previous step's logits to
/// a caller that declared it wanted them, which under a contract that requires zeroization proof
/// for a vacant index is remanence; poisoning the rest invents an output contract the ABI has not
/// defined and makes `output_bytes_written` a number about padding rather than about logits.
///
/// So a caller that asked for more than one row is refused by name, and the one production caller —
/// `tenta_serving::execute::AdapterModelStepExecutor`, which binds `vocabulary * 4` for both the
/// prefill and the decode — is admitted unchanged.
///
/// The conformance arm of `execute` is not this rule: it holds no model, writes every declared
/// output byte and poisons whatever its inputs did not produce.
pub(super) fn admit_output_window(length: usize, row_bytes: usize) -> AmdPluginResult<()> {
    if row_bytes == 0 || length != row_bytes {
        return Err(AmdPluginRefusal::MalformedStepPayload("output row width"));
    }
    Ok(())
}

/// The one state of this plugin in this process, and the condition a word waits on while a model
/// it must see is out stepping.
///
/// A process-global because the C boundary carries no context pointer for it and because the KFD
/// address space behind [`NativeContext::open_primary`] is itself one per process, however many
/// cards are open in it: two states would be two opinions about one acquired address space.
struct Shared {
    state: Mutex<AmdBackend>,
    returned: Condvar,
}

fn shared() -> &'static Shared {
    static SHARED: OnceLock<Shared> = OnceLock::new();
    SHARED.get_or_init(|| Shared {
        state: Mutex::new(AmdBackend::new()),
        returned: Condvar::new(),
    })
}

/// The state's lock, whatever is stepping.
///
/// A poisoned mutex means a previous call panicked while holding it. The boundary caught that
/// panic and answered `Status::PANIC`; refusing every later call would take the backend down for a
/// fault the ABI already reported, so the state is taken back and the refusals that follow are the
/// ordinary ones.
fn locked() -> MutexGuard<'static, AmdBackend> {
    shared()
        .state
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

/// Waits on the state's condition until `ready` holds, the lock held on return.
fn locked_when(ready: impl Fn(&AmdBackend) -> bool) -> MutexGuard<'static, AmdBackend> {
    let mut guard = locked();
    while !ready(&guard) {
        guard = shared()
            .returned
            .wait(guard)
            .unwrap_or_else(PoisonError::into_inner);
    }
    guard
}

/// **The state, once no model is out stepping** (TF-P02-117): what every word that does not name
/// one model takes, so it sees every model as it did before steps could run unlocked, and runs
/// exactly as it did then — under the one lock, after every word before it.
pub fn backend() -> MutexGuard<'static, AmdBackend> {
    locked_when(|state| state.stepping.is_empty())
}

/// **The state, once no model is out stepping and `ready` holds, or `deadline` passed** (the
/// ADR-0039 amendment of 2026-11-02): what a graph run waiting for its executor takes. The lock is
/// given up while it waits; every return of a graph executor, fence or given-up place in its line
/// wakes the waiters ([`notify_graph_returned`]). Answers the lock and whether `ready` held — `false`
/// only at the deadline, when the caller gives its place up and answers by name (it touches nothing
/// but its own place in the graph line then, whatever model is stepping).
pub(crate) fn backend_when_until(
    ready: impl Fn(&AmdBackend) -> bool,
    deadline: std::time::Instant,
) -> (MutexGuard<'static, AmdBackend>, bool) {
    let mut guard = locked();
    loop {
        if guard.stepping.is_empty() && ready(&guard) {
            return (guard, true);
        }
        let now = std::time::Instant::now();
        if now >= deadline {
            return (guard, false);
        }
        guard = shared()
            .returned
            .wait_timeout(guard, deadline - now)
            .unwrap_or_else(PoisonError::into_inner)
            .0;
    }
}

/// **The resident models beside `asking` on one of `cards`**, in handle order: every other model
/// one of whose mixed cards (`gpu_id`) is one of `cards`. What `settle_beside` settles.
fn models_beside(
    asking: u64,
    cards: &[u32],
    models: impl IntoIterator<Item = (u64, Vec<u32>)>,
) -> Vec<u64> {
    models
        .into_iter()
        .filter(|(other, theirs)| {
            *other != asking && theirs.iter().any(|card| cards.contains(card))
        })
        .map(|(other, _)| other)
        .collect()
}

/// Wakes every thread waiting in [`backend_when_until`]: a graph executor came back or was fenced,
/// or a waiter gave its place in the line up.
pub(crate) fn notify_graph_returned() {
    shared().returned.notify_all();
}

/// **The state, once neither the model `raw` nor any model of its card is out stepping**
/// (TF-P02-117): what a word that names that model and touches no other takes. Another card's
/// model may be stepping meanwhile; this word neither reads nor writes it, and the words of one
/// card still run one after another. A model that is not one card's whole model (a span, a tensor
/// group, a member) waits for no model at all to be out, as [`backend`] does.
pub(crate) fn backend_naming(raw: u64) -> MutexGuard<'static, AmdBackend> {
    locked_when(|state| state.may_name(raw))
}

impl AmdBackend {
    /// Whether a word naming the model `raw` may run now: the model is in the state, and no model
    /// out stepping shares a card with it.
    fn may_name(&self, raw: u64) -> bool {
        if self.stepping.contains_key(&raw) {
            return false;
        }
        match self.models.get(&raw) {
            Some(model) if model.steps_unlocked() => {
                !self.stepping.values().any(|card| *card == model.physical)
            }
            // Spanned or grouped: nothing out at all.
            Some(_) => self.stepping.is_empty(),
            // Not resident: the word refuses it by name and touches no model.
            None => true,
        }
    }
}

/// **A model taken out of the state for one step word**, put back however the word ends — a panic
/// in the engine included — and every waiter woken.
struct Stepping {
    raw: u64,
    model: Option<LoadedModel>,
}

impl Stepping {
    fn model(&mut self) -> &mut LoadedModel {
        self.model
            .as_mut()
            .unwrap_or_else(|| unreachable!("a stepping model is held until it is put back"))
    }

    /// Puts the model back and answers the state's lock, held from the put-back on.
    fn put_back(mut self) -> MutexGuard<'static, AmdBackend> {
        let model = self.model.take();
        returned(self.raw, model)
    }
}

impl Drop for Stepping {
    fn drop(&mut self) {
        if let Some(model) = self.model.take() {
            drop(returned(self.raw, Some(model)));
        }
    }
}

fn returned(raw: u64, model: Option<LoadedModel>) -> MutexGuard<'static, AmdBackend> {
    let mut guard = locked();
    if let Some(model) = model {
        guard.models.insert(raw, model);
    }
    guard.stepping.remove(&raw);
    shared().returned.notify_all();
    guard
}

/// **Runs one step word of the model `raw` with the state's lock released across the model's own
/// work, where that is safe** (TF-P02-117, ADR-0061 P2), and answers the word's result with the lock
/// held again.
///
/// `admit` is the word's admission against the state (the seat, the executable's binding): it runs
/// under the lock, before anything moves, exactly as it did before. Then:
///
/// - **A whole model on one card** ([`LoadedModel::steps_unlocked`]) is taken out of the state for
///   `run` and put back afterwards, so a word naming another card's model — a replica of the same
///   name, served by another thread of the host — runs meanwhile. Only one model of a card is out at
///   a time: a step of a second model on that card waits for the first and is admitted again, so the
///   words of one card run one after another exactly as before.
/// - **Anything else** (a model spanned across cards, a tensor group, a member of one) runs `run`
///   under the lock, once no model at all is out: exactly as before.
///
/// **Lock order.** There is one lock. A model out stepping is owned by the thread stepping it, not
/// locked, so no thread ever holds two locks, and none waits on the condition while it holds a
/// model. A word that names a model that is out waits for it ([`backend_naming`]); every other word
/// waits for no model to be out ([`backend`]).
pub(crate) fn step_unlocked<T>(
    raw: u64,
    admit: impl Fn(&mut AmdBackend) -> AmdPluginResult<()>,
    run: impl FnOnce(&mut LoadedModel) -> AmdPluginResult<T>,
) -> (AmdPluginResult<T>, MutexGuard<'static, AmdBackend>) {
    // **A step left in flight on the model is completed before the word's own work** (ADR-0064):
    // its rows go to the model's staging, and the word runs on an engine nothing else is using.
    let (result, mut guard) = step_unlocked_as(raw, admit, |model| {
        model.settle_in_flight();
        run(model)
    });
    // **A refused step is its device's last reason** (ABI 42 group 39), noted under the lock the
    // word answers with, once the model is back in the state.
    if let Err(refusal) = &result {
        let device = guard.device_of_model(raw);
        guard.note_refusal(device, refusal);
    }
    // **the card-wide advance** (slice 3a-3b): a step's word moves the other models' copies on its
    // cards too, under the lock, once the model is back
    guard.advance_beside(raw);
    (result, guard)
}

/// [`step_unlocked`] without completing a step in flight first: `collect_step`'s, which completes
/// it itself, straight into the caller's rows.
fn step_unlocked_as<T>(
    raw: u64,
    admit: impl Fn(&mut AmdBackend) -> AmdPluginResult<()>,
    run: impl FnOnce(&mut LoadedModel) -> AmdPluginResult<T>,
) -> (AmdPluginResult<T>, MutexGuard<'static, AmdBackend>) {
    let mut guard = backend_naming(raw);
    loop {
        // A step of this model from another thread put it out while this one waited for its card;
        // a word of a text model waits too for its attached tower, whose regions it reads (ABI 38).
        while guard.stepping.contains_key(&raw) || guard.attached_tower_stepping(raw) {
            guard = wait(guard);
        }
        if let Err(refusal) = admit(&mut guard) {
            return (Err(refusal), guard);
        }
        if fault_consumed() {
            return (Err(fault_seen()), guard);
        }
        let card = match guard.models.get(&raw) {
            Some(model) if model.steps_unlocked() => model.physical,
            Some(_) => {
                if guard.stepping.is_empty() {
                    let result = match guard.observed_model(raw) {
                        Ok(model) => run(model),
                        Err(refusal) => Err(refusal),
                    };
                    return (after_fault(result), guard);
                }
                guard = wait(guard);
                continue;
            }
            None => {
                return (
                    Err(AmdPluginRefusal::NoResidentModel(
                        "this workspace's model is no longer resident",
                    )),
                    guard,
                );
            }
        };
        if guard.stepping.values().any(|out| *out == card) {
            guard = wait(guard);
            continue;
        }
        let model = guard.models.remove(&raw);
        guard.stepping.insert(raw, card);
        drop(guard);
        let mut stepping = Stepping { raw, model };
        let result = run(stepping.model());
        return (after_fault(result), stepping.put_back());
    }
}

#[cfg(test)]
thread_local! {
    /// A consumed fault, for a CPU test of the fault rule on this thread only.
    static FAULT_SEEN_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this process consumed a fault ([`crate::queue::events::process_fault_seen`]).
fn fault_consumed() -> bool {
    #[cfg(test)]
    if FAULT_SEEN_FOR_TEST.with(std::cell::Cell::get) {
        return true;
    }
    crate::queue::events::process_fault_seen()
}

/// The refusal of a step taken after this process consumed a fault (TF-P02-121): the device's,
/// so it crosses as `DEVICE_LOST`.
fn fault_seen() -> AmdPluginRefusal {
    AmdPluginRefusal::Device(
        "this process consumed a memory fault or hardware exception, which no card can be cleared \
         of"
        .to_owned(),
    )
}

/// A step's answer, refused as the device's when a fault was consumed while it ran: its rows may
/// have been computed beside the faulting dispatch, whichever card that was (TF-P02-121).
fn after_fault<T>(result: AmdPluginResult<T>) -> AmdPluginResult<T> {
    match result {
        Ok(_) if fault_consumed() => Err(fault_seen()),
        other => other,
    }
}

/// **A step word's refusal of its own payload, before it takes the state's lock**, set as the
/// device's group 39 record of the model `raw` names (ABI 42) as [`step_unlocked`] sets a refusal
/// after it: taken under the lock such a word takes, and answered.
fn refused_unstepped<T>(raw: u64, refusal: AmdPluginRefusal) -> AmdPluginResult<T> {
    let mut guard = backend_naming(raw);
    let device = guard.device_of_model(raw);
    guard.note_refusal(device, &refusal);
    Err(refusal)
}

fn wait(guard: MutexGuard<'static, AmdBackend>) -> MutexGuard<'static, AmdBackend> {
    shared()
        .returned
        .wait(guard)
        .unwrap_or_else(PoisonError::into_inner)
}

/// **ABI 31 group 32's `encode_features`** (ADR-0060, TF-P02-129): the seat's workspace and the
/// executable's binding to the `(model, workspace)` pair, then one window through the model's
/// encoder into the seat's cross region, complete on return — with the lock released across the
/// encoder ([`step_unlocked`]), as a step's is.
pub(crate) fn encode_features_unlocked(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    window: &crate::kernels::vision_model::ImageWindow,
    values: &[f32],
) -> AmdPluginResult<u64> {
    step_unlocked(
        seat.model.0.raw,
        |state| state.admit_step(executable, seat, GroupFunction::EncodeFeatures),
        |model| model.encode_features(seat.slot, window, values),
    )
    .0
}

/// **One decode step per named seat, each row into its own destination (ADR-0038, group 17)**,
/// with the lock released across the model's own step ([`step_unlocked`]).
///
/// The same admission `decode_batched` makes — the seat's workspace, the executable's binding to
/// the `(model, workspace)` pair, the step structs, one step a seat — and the same two roads: a
/// batch of one is a serial step and a batch of several is a batched dispatch, decided by
/// [`resident::LoadedModel::decode_batched`] and not here. No output allocation is looked up, no
/// buffer binding is admitted, no event is minted and nothing is left outstanding: the caller's own
/// storage is the destination, so the row is written once and the call is complete on return.
pub(crate) fn step_rows_unlocked(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    steps: &[BatchedStepRepr],
    rows: &mut [&mut [f32]],
    presence: &mut [u8],
) -> AmdPluginResult<u64> {
    let marks = presence.len();
    step_unlocked(
        seat.model.0.raw,
        |state| state.admit_step_rows(executable, seat, steps, marks),
        |model| AmdBackend::step_rows_on(model, steps, rows, presence),
    )
    .0
}

/// **ABI 32 group 33's `step_greedy`** (ADR-0063): `step_rows_unlocked`'s admission under the
/// word's own name, then each step answered as its flag asks ([`AmdBackend::step_greedy_on`]),
/// with the lock released across the model's step.
pub(crate) fn step_greedy_unlocked(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    steps: &[BatchedStepRepr],
    flags: &[u8],
    rows: &mut [&mut [f32]],
    picks: &mut [tenta_device::plugin::repr::GreedyPickRepr],
    presence: &mut [u8],
) -> AmdPluginResult<u64> {
    let marks = presence.len();
    step_unlocked(
        seat.model.0.raw,
        |state| state.admit_step_rows_as(executable, seat, steps, marks, GroupFunction::StepGreedy),
        |model| AmdBackend::step_greedy_on(model, steps, flags, rows, picks, presence),
    )
    .0
}

/// **ABI 45 group 42's `step_sampled`**: `step_greedy_unlocked` with a kind a step, `2` answering
/// the step's sampled pick under its parameters (`SampledPickRepr::of_row`, drawn on the card where
/// the model picks on the card and from the row on the host otherwise).
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_sampled_unlocked(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    steps: &[BatchedStepRepr],
    kinds: &[u8],
    params: &[tenta_device::plugin::repr::SamplingParamsRepr],
    rows: &mut [&mut [f32]],
    greedy: &mut [tenta_device::plugin::repr::GreedyPickRepr],
    sampled: &mut [tenta_device::plugin::repr::SampledPickRepr],
    presence: &mut [u8],
) -> AmdPluginResult<u64> {
    let marks = presence.len();
    step_unlocked(
        seat.model.0.raw,
        |state| {
            state.admit_step_rows_as(executable, seat, steps, marks, GroupFunction::StepSampled)
        },
        |model| {
            let whole = tenta_device::hot_trace::Span::inner();
            let triples: Vec<(u32, u32, u64)> = steps
                .iter()
                .map(|step| (step.slot, step.token, step.position))
                .collect();
            let seats = model.admit_batch(&triples)?;
            let vocabulary = model.vocabulary;
            let mut answers = sampled_answers(kinds, params, rows, greedy, sampled, vocabulary)?;
            let written = if model.sampled_picks_on_card(answers.len(), params) {
                model.step_answers(&triples, &seats, &mut answers)?
            } else {
                resident::with_rows_for_picks(&mut answers, vocabulary, |rows| {
                    model.step_rows(&triples, &seats, rows)
                })?
            };
            presence.fill(1);
            whole.stop(tenta_device::hot_trace::Point::AmdStepRows);
            Ok(written as u64)
        },
    )
    .0
}

/// **ABI 45 group 42's `verify_sampled`**: `verify_greedy_unlocked` with a kind a run, every row of
/// a run of kind `2` answering its sampled pick under the run's parameters, the generator counter
/// moved on by the row's index in the run.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_sampled_unlocked(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    runs: &[(u32, u64, Vec<u32>)],
    kinds: &[u8],
    params: &[tenta_device::plugin::repr::SamplingParamsRepr],
    rows: &mut [&mut [f32]],
    greedy: &mut [tenta_device::plugin::repr::GreedyPickRepr],
    sampled: &mut [tenta_device::plugin::repr::SampledPickRepr],
) -> AmdPluginResult<u64> {
    if kinds.len() != runs.len() || params.len() != runs.len() || kinds.iter().any(|kind| *kind > 2)
    {
        return refused_unstepped(
            seat.model.0.raw,
            AmdPluginRefusal::MalformedStepPayload(
                "a verify_sampled kind and parameter record a run, each kind zero, one or two",
            ),
        );
    }
    // a run's kind is each of its rows', its parameters moved on by the row's index
    let mut per_row_kinds = Vec::new();
    let mut per_row_params = Vec::new();
    for (((_, _, tokens), kind), entry) in runs.iter().zip(kinds).zip(params) {
        for row in 0..tokens.len() as u64 {
            per_row_kinds.push(*kind);
            per_row_params.push(if *kind == 2 {
                entry.at_row(row)
            } else {
                *entry
            });
        }
    }
    step_unlocked(
        seat.model.0.raw,
        |state| {
            state.admit_step(executable, seat, GroupFunction::VerifySampled)?;
            state.admit_image_steps(seat.model.0.raw, runs.iter().map(|(slot, _, _)| *slot))
        },
        |model| {
            let vocabulary = model.vocabulary;
            let mut answers = sampled_answers(
                &per_row_kinds,
                &per_row_params,
                rows,
                greedy,
                sampled,
                vocabulary,
            )?;
            let written = if model.sampled_picks_on_card(answers.len(), &per_row_params) {
                model.verify_answers(runs, &mut answers)?
            } else {
                resident::with_rows_for_picks(&mut answers, vocabulary, |rows| {
                    model.verify_rows(runs, rows)
                })?
            };
            Ok(written as u64)
        },
    )
    .0
}

/// **ABI 46 group 42's `verify_speculative`**: `verify_sampled` with speculative runs. Every row of
/// the call is the ordinary verify pass's row, every seat moving as `verify_rows` moves it. Where
/// the model answers picks on the card every pick is made there (`F32SpeculativePick` judging the
/// run's next proposal record, `F32SampledPick` for the run's last row); elsewhere, and under the
/// acceptance instrument, each pick is computed from its row on the host by the one definitions
/// (`GreedyPickRepr::of_row`, `SampledPickRepr::of_row`, `SpeculativePickRepr::of_row`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_speculative_unlocked(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    runs: &[(u32, u64, Vec<u32>)],
    kinds: &[u8],
    params: &[tenta_device::plugin::repr::SamplingParamsRepr],
    proposals: &[tenta_device::plugin::repr::DraftProposalRepr],
    rows: &mut [&mut [f32]],
    greedy: &mut [tenta_device::plugin::repr::GreedyPickRepr],
    sampled: &mut [tenta_device::plugin::repr::SampledPickRepr],
    speculative: &mut [tenta_device::plugin::repr::SpeculativePickRepr],
) -> AmdPluginResult<u64> {
    use tenta_device::plugin::repr::{
        GreedyPickRepr, SAMPLED_KIND_GREEDY, SAMPLED_KIND_ROW, SAMPLED_KIND_SAMPLED,
        SampledPickRepr, SpeculativePickRepr,
    };
    if kinds.len() != runs.len() || params.len() != runs.len() || kinds.iter().any(|kind| *kind > 3)
    {
        return refused_unstepped(
            seat.model.0.raw,
            AmdPluginRefusal::MalformedStepPayload(
                "a verify_speculative kind and parameter record a run, each kind zero to three",
            ),
        );
    }
    step_unlocked(
        seat.model.0.raw,
        |state| {
            state.admit_step(executable, seat, GroupFunction::VerifySpeculative)?;
            state.admit_image_steps(seat.model.0.raw, runs.iter().map(|(slot, _, _)| *slot))
        },
        |model| {
            let vocabulary = model.vocabulary;
            let total: usize = runs.iter().map(|(_, _, tokens)| tokens.len()).sum();
            if rows.iter().any(|row| row.len() != vocabulary) {
                return Err(AmdPluginRefusal::MalformedStepPayload(
                    "a verify_speculative row of another width than the vocabulary",
                ));
            }
            // **On the card** (the mixed engine of one card and the in-process tensor group): every
            // speculative row is judged by `F32SpeculativePick` (a run's last row, and a proposal
            // the definition judges as none, by `F32SampledPick`), so only its sixteen-byte record
            // crosses and the draft runs ahead from the words the request keeps. The acceptance
            // instrument reads every row, so it keeps the host road.
            if model.sampled_picks_on_card(total, params)
                && !crate::diagnostics::speculative_acceptance_on()
            {
                let mut answers = speculative_answers(
                    runs,
                    kinds,
                    params,
                    proposals,
                    rows,
                    greedy,
                    sampled,
                    speculative,
                )?;
                return Ok(model.verify_answers(runs, &mut answers)? as u64);
            }
            // **Every row crosses into scratch** (this road computes the picks on the host); a
            // kind-0 row is then copied into its own destination
            let mut scratch = vec![0.0_f32; total.saturating_mul(vocabulary)];
            let written = {
                let mut all: Vec<&mut [f32]> = scratch.chunks_mut(vocabulary.max(1)).collect();
                // the host chooses this pass's tokens: no draft runs ahead of it from its words
                model.set_ahead_off(true);
                let written = model.verify_rows(runs, &mut all);
                model.set_ahead_off(false);
                written?
            };
            let scan = tenta_device::hot_trace::Span::start();
            let mut computed = scratch.chunks(vocabulary.max(1));
            let (mut row, mut picked, mut drawn, mut judged) = (
                rows.iter_mut(),
                greedy.iter_mut(),
                sampled.iter_mut(),
                speculative.iter_mut(),
            );
            let mut next_proposal = proposals.iter();
            let malformed =
                || AmdPluginRefusal::MalformedStepPayload("a verify_speculative answer list");
            for (((_, _, tokens), kind), entry) in runs.iter().zip(kinds).zip(params) {
                let last = tokens.len().saturating_sub(1);
                for offset in 0..tokens.len() {
                    let values = computed.next().ok_or_else(malformed)?;
                    let at = entry.at_row(offset as u64);
                    match *kind {
                        SAMPLED_KIND_ROW => {
                            row.next().ok_or_else(malformed)?.copy_from_slice(values)
                        }
                        SAMPLED_KIND_GREEDY => {
                            *picked.next().ok_or_else(malformed)? = GreedyPickRepr::of_row(values);
                        }
                        SAMPLED_KIND_SAMPLED => {
                            *drawn.next().ok_or_else(malformed)? =
                                SampledPickRepr::of_row(values, &at);
                        }
                        _ => {
                            let proposal = if offset == last {
                                None
                            } else {
                                Some(next_proposal.next().ok_or_else(malformed)?)
                            };
                            if let Some(proposal) = proposal
                                && crate::diagnostics::speculative_acceptance_on()
                                && let Some((rejection, equality, outside)) =
                                    tenta_device::plugin::repr::speculative_acceptance(
                                        values, &at, proposal,
                                    )
                            {
                                crate::diagnostics::note_acceptance(
                                    rejection,
                                    equality,
                                    outside,
                                    proposal.count == 1,
                                );
                                if proposal.count > 1
                                    && let Some(scaled) =
                                        tenta_device::plugin::repr::speculative_acceptance_scaled(
                                            values,
                                            &at,
                                            proposal,
                                            &crate::diagnostics::ACCEPTANCE_FACTORS,
                                        )
                                {
                                    crate::diagnostics::note_scaled_acceptance(&scaled);
                                }
                            }
                            *judged.next().ok_or_else(malformed)? =
                                SpeculativePickRepr::of_row(values, &at, proposal);
                        }
                    }
                }
            }
            scan.stop(tenta_device::hot_trace::Point::AmdPickScan);
            Ok(written as u64)
        },
    )
    .0
}

/// **A speculative verify word's answers in run order** (ABI 46 group 42): every row of a run of
/// kind `0`, `1` or `2` as `verify_sampled` answers it, and every row of a run of kind `3` its
/// speculative pick under the run's parameters moved to the row, judging the run's next proposal
/// record (the run's last row none). Every row, pick and proposal is taken exactly once.
#[allow(clippy::too_many_arguments)]
fn speculative_answers<'a>(
    runs: &[(u32, u64, Vec<u32>)],
    kinds: &[u8],
    params: &[tenta_device::plugin::repr::SamplingParamsRepr],
    proposals: &[tenta_device::plugin::repr::DraftProposalRepr],
    rows: &'a mut [&mut [f32]],
    greedy: &'a mut [tenta_device::plugin::repr::GreedyPickRepr],
    sampled: &'a mut [tenta_device::plugin::repr::SampledPickRepr],
    speculative: &'a mut [tenta_device::plugin::repr::SpeculativePickRepr],
) -> AmdPluginResult<Vec<RowAnswer<'a>>> {
    use tenta_device::plugin::repr::{SAMPLED_KIND_GREEDY, SAMPLED_KIND_ROW, SAMPLED_KIND_SAMPLED};
    let malformed = || AmdPluginRefusal::MalformedStepPayload("a verify_speculative answer list");
    let (mut row, mut picked, mut drawn, mut judged) = (
        rows.iter_mut(),
        greedy.iter_mut(),
        sampled.iter_mut(),
        speculative.iter_mut(),
    );
    let mut next_proposal = proposals.iter();
    let mut answers = Vec::new();
    for (((_, _, tokens), kind), entry) in runs.iter().zip(kinds).zip(params) {
        let last = tokens.len().saturating_sub(1);
        for offset in 0..tokens.len() {
            let at = entry.at_row(offset as u64);
            answers.push(match *kind {
                SAMPLED_KIND_ROW => RowAnswer::Row(row.next().ok_or_else(malformed)?),
                SAMPLED_KIND_GREEDY => RowAnswer::Pick(picked.next().ok_or_else(malformed)?),
                SAMPLED_KIND_SAMPLED => RowAnswer::Sampled(at, drawn.next().ok_or_else(malformed)?),
                _ => {
                    let proposal = if offset == last {
                        None
                    } else {
                        Some(*next_proposal.next().ok_or_else(malformed)?)
                    };
                    RowAnswer::Speculative(at, proposal, judged.next().ok_or_else(malformed)?)
                }
            });
        }
    }
    if row.next().is_some()
        || picked.next().is_some()
        || drawn.next().is_some()
        || judged.next().is_some()
        || next_proposal.next().is_some()
    {
        return Err(malformed());
    }
    Ok(answers)
}

/// **ABI 46 group 42's `draft_sampled`**: the drafter's proposals for the seat after `last_token`,
/// each drawn from its candidates under `params` moved to its row.
pub(crate) fn draft_sampled_unlocked(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    last_token: u32,
    params: &tenta_device::plugin::repr::SamplingParamsRepr,
    out: &mut [tenta_device::plugin::repr::DraftProposalRepr],
) -> AmdPluginResult<u64> {
    let (drafted, mut guard) = step_unlocked(
        seat.model.0.raw,
        |state| state.admit_step(executable, seat, GroupFunction::DraftSampled),
        |model| Ok(model.draft_drawn(seat.slot, last_token, params, out)),
    );
    match drafted {
        Ok(drafted) => guard.settle_draft(seat.model.0.raw, drafted),
        Err(refusal) => Err(refusal),
    }
}

/// **ABI 32 group 33's `prefill_greedy`** (ADR-0063): `prefill_rows_unlocked` with a flag a
/// chunk, `1` only on a deciding chunk; a flagged chunk answers its pick.
pub(crate) fn prefill_greedy_unlocked(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    chunks: &[crate::plugin::resident::SeatPrefillChunk],
    flags: &[u8],
    rows: &mut [&mut [f32]],
    picks: &mut [tenta_device::plugin::repr::GreedyPickRepr],
) -> AmdPluginResult<u64> {
    // the flags of the deciding chunks, in chunk order: the answers' own order
    if flags.len() != chunks.len()
        || chunks
            .iter()
            .zip(flags)
            .any(|(chunk, flag)| *flag > 1 || (*flag == 1 && !chunk.decides))
    {
        return refused_unstepped(
            seat.model.0.raw,
            AmdPluginRefusal::MalformedStepPayload(
                "a prefill_greedy flag past one or on a chunk that does not decide",
            ),
        );
    }
    let deciding: Vec<u8> = chunks
        .iter()
        .zip(flags)
        .filter(|(chunk, _)| chunk.decides)
        .map(|(_, flag)| *flag)
        .collect();
    let feed = std::cell::RefCell::new(None);
    let raw = seat.model.0.raw;
    let (result, mut guard) = step_unlocked(
        raw,
        |state| {
            state.admit_step(executable, seat, GroupFunction::PrefillGreedy)?;
            let calls: Vec<(u32, u64, &[u32])> = chunks
                .iter()
                .map(|chunk| (chunk.slot, chunk.first, chunk.tokens.as_slice()))
                .collect();
            *feed.borrow_mut() = state.image_feed(raw, &calls)?;
            Ok(())
        },
        |model| {
            let feed = feed.borrow();
            model.with_image_feed(feed.as_ref(), |model| {
                let whole = tenta_device::hot_trace::Span::inner();
                let vocabulary = model.vocabulary;
                let mut answers = greedy_answers(&deciding, rows, picks, vocabulary)?;
                let written = if model.picks_on_card(answers.len()) {
                    model.prefill_answers(chunks, &mut answers)?
                } else {
                    resident::with_rows_for_picks(&mut answers, vocabulary, |rows| {
                        model.prefill_rows(chunks, rows)
                    })?
                };
                whole.stop(tenta_device::hot_trace::Point::AmdPrefillRows);
                Ok(written as u64)
            })
        },
    );
    if result.is_ok() && feed.borrow().is_some() {
        guard.mirror_attached(raw);
    }
    result
}

/// **ABI 33 group 33's `verify_greedy`** (ADR-0063): `verify_rows_unlocked`'s admission under the
/// word's own name, then every row of a run flagged `1` answered as its pick, the others as rows,
/// in run order then token order.
pub(crate) fn verify_greedy_unlocked(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    runs: &[(u32, u64, Vec<u32>)],
    flags: &[u8],
    rows: &mut [&mut [f32]],
    picks: &mut [tenta_device::plugin::repr::GreedyPickRepr],
) -> AmdPluginResult<u64> {
    if flags.len() != runs.len() || flags.iter().any(|flag| *flag > 1) {
        return refused_unstepped(
            seat.model.0.raw,
            AmdPluginRefusal::MalformedStepPayload("a verify_greedy flag a run, each zero or one"),
        );
    }
    // a run's flag is each of its rows'
    let per_row: Vec<u8> = runs
        .iter()
        .zip(flags)
        .flat_map(|((_, _, tokens), flag)| std::iter::repeat_n(*flag, tokens.len()))
        .collect();
    step_unlocked(
        seat.model.0.raw,
        |state| {
            state.admit_step(executable, seat, GroupFunction::VerifyGreedy)?;
            state.admit_image_steps(seat.model.0.raw, runs.iter().map(|(slot, _, _)| *slot))
        },
        |model| {
            let vocabulary = model.vocabulary;
            let mut answers = greedy_answers(&per_row, rows, picks, vocabulary)?;
            // **The pair answers a verify's picks on its first card** (L12), as its steps do
            let written = if model.decode_picks_on_card(answers.len()) {
                model.verify_answers(runs, &mut answers)?
            } else {
                resident::with_rows_for_picks(&mut answers, vocabulary, |rows| {
                    model.verify_rows(runs, rows)
                })?
            };
            Ok(written as u64)
        },
    )
    .0
}

// ---- ABI 36 group 35: asynchronous steps (ADR-0064) --------------------------------------------

/// The refusal of a ticket the book does not admit: a number live on the executable (`INVALID`) or
/// one past `max_in_flight` (`BUSY`).
fn ticket_refusal(status: Status) -> AmdPluginRefusal {
    if status == Status::BUSY {
        // (the contract's name: a second ticket of an executable waits on its one step in flight)
        AmdPluginRefusal::StepInFlight(tenta_pool_runtime::tickets::STEP_IN_FLIGHT)
    } else {
        AmdPluginRefusal::MalformedStepPayload("a ticket number live on this executable")
    }
}

/// **ABI 36 group 35's `enqueue_step_rows`** (ADR-0064): the admission `step_rows` makes (and a
/// ticket the book admits), then — on a model whose engine leaves a pass in flight
/// ([`LoadedModel::defers_steps`]) — the batch admitted and its pass submitted and left on the
/// card, the model back in the state and the lock released when this returns. Any other model runs
/// the synchronous word here and keeps its answer for the collect. Every refusal has no effect; a
/// step that fails after it was accepted is the ticket's failure.
pub(crate) fn enqueue_step_rows_async(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    steps: &[BatchedStepRepr],
    ticket: u64,
) -> AmdPluginResult<()> {
    use super::async_step::TicketAnswer;
    let key = (executable.0.raw, ticket);
    let raw = seat.model.0.raw;
    let marks = steps.len();
    let triples: Vec<(u32, u32, u64)> = steps
        .iter()
        .map(|step| (step.slot, step.token, step.position))
        .collect();
    let (answer, mut guard) = step_unlocked(
        raw,
        |state| {
            state.tickets.admit(key).map_err(ticket_refusal)?;
            state.admit_step_rows(executable, seat, steps, marks)
        },
        |model| {
            if model.defers_steps() {
                model.submit_step_rows(key, &triples)?;
                return Ok(TicketAnswer::OnModel(raw));
            }
            // The synchronous word, its rows kept in staging of the backend's own.
            model.admit_batch(&triples)?;
            let vocabulary = model.vocabulary;
            let mut flat = vec![0.0_f32; steps.len().saturating_mul(vocabulary)];
            let mut presence = vec![0_u8; marks];
            let stepped = {
                let mut rows: Vec<&mut [f32]> = flat.chunks_mut(vocabulary.max(1)).collect();
                AmdBackend::step_rows_on(model, steps, &mut rows, &mut presence)
            };
            Ok(match stepped {
                Ok(written) => TicketAnswer::Staged(super::async_step::AmdStaged::Rows {
                    rows: flat,
                    vocabulary,
                    steps: steps.len(),
                    written,
                }),
                Err(refusal) => TicketAnswer::Failed(refusal),
            })
        },
    );
    match answer {
        Ok(answer) => {
            guard.tickets.insert(key, answer);
            Ok(())
        }
        Err(refusal) => {
            // A pass left on the card by a word answered as the device's afterwards (a fault
            // consumed meanwhile) has no ticket: it is completed and forgotten.
            if let Some(model) = guard.models.get_mut(&raw) {
                model.abandon_in_flight(key);
            }
            Err(refusal)
        }
    }
}

/// **ABI 36 group 35's `enqueue_encode_features`** (ADR-0064): the encode runs here, complete on
/// return, and its positions are kept for the collect. **Synchronous at enqueue**: the Whisper and
/// vision encoders submit and wait window by window inside their own engines, so nothing of an
/// encode is left in flight; the ticket still lets the host order its words as it would for one.
pub(crate) fn enqueue_encode_features_async(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    window: &crate::kernels::vision_model::ImageWindow,
    values: &[f32],
    ticket: u64,
) -> AmdPluginResult<()> {
    let key = (executable.0.raw, ticket);
    {
        let mut guard = locked();
        if let Err(status) = guard.tickets.admit(key) {
            // **the ticket's refusal is its device's last reason** (ABI 42 group 39), as every
            // refused word's
            let refusal = ticket_refusal(status);
            let device = guard.device_of_model(seat.model.0.raw);
            guard.note_refusal(device, &refusal);
            return Err(refusal);
        }
    }
    let positions = encode_features_unlocked(executable, seat, window, values)?;
    locked().tickets.insert(
        key,
        super::async_step::TicketAnswer::Staged(super::async_step::AmdStaged::Encode(positions)),
    );
    Ok(())
}

/// **ABI 36 group 35's `poll_step`**: what the ticket's answer is now, without waiting — a pass on
/// the card is asked of its completion signal under the state's lock, which no step holds across
/// its work. A model out with another word (which completes the pass first) answers pending.
pub(crate) fn poll_step_async(
    executable: ExecutableHandle,
    ticket: u64,
) -> Result<super::async_step::StepPoll, Status> {
    use super::async_step::{RELEASED_MODEL, StepPoll};
    let key = (executable.0.raw, ticket);
    let mut guard = locked();
    let polled = guard.tickets.poll(key, |raw| {
        if guard.stepping.contains_key(&raw) {
            return Some(StepPoll::Pending);
        }
        guard.models.get(&raw).map(|model| {
            model
                .poll_in_flight(key)
                .or_else(|| model.poll_chained(key))
                .unwrap_or(StepPoll::Failed(RELEASED_MODEL))
        })
    });
    // **a ticket the book does not hold is a refused word** (ABI 42 group 39): no record of its
    // own, so it sets the executable's device's to none
    if polled.is_err() {
        let device = guard.device_of_executable(executable);
        guard.note_no_record(device);
    }
    polled
}

/// **ABI 36 group 35's `collect_step`**: the ticket's answer written into the caller's rows and
/// presence bytes (or an encode's positions, with no destinations), then the ticket retired. A
/// ticket on a model waits for its pass with the model out of the state, as a step word runs, and
/// answers exactly what `step_rows` would have; destinations of the wrong shape are refused and
/// leave the ticket live. A ticket whose model was released answers `CANCELLED`.
pub(crate) fn collect_step_async(
    executable: ExecutableHandle,
    ticket: u64,
    rows: &mut [&mut [f32]],
    presence: &mut [u8],
) -> Result<u64, Status> {
    use super::async_step::{RELEASED_MODEL, TicketAnswer};
    let key = (executable.0.raw, ticket);
    // **every refusal of the collect sets its device's group 39 record** (ABI 42): a refusal its
    // own record, a ticket the book does not hold or destinations of the wrong shape none
    let raw = {
        let mut guard = locked();
        let device = guard.device_of_executable(executable);
        match guard.tickets.get(key) {
            // a chained greedy round is collected by its own word (ABI 44 group 41)
            None | Some(TicketAnswer::Chained(_)) => {
                guard.note_no_record(device);
                return Err(Status::INVALID);
            }
            Some(TicketAnswer::OnModel(raw)) => *raw,
            Some(TicketAnswer::Failed(refusal)) => {
                let refusal = refusal.clone();
                guard.tickets.remove(key);
                guard.note_refusal(device, &refusal);
                return Err(refusal.status());
            }
            Some(TicketAnswer::Staged(super::async_step::AmdStaged::Encode(positions))) => {
                if !rows.is_empty() || !presence.is_empty() {
                    guard.note_no_record(device);
                    return Err(Status::INVALID);
                }
                let positions = *positions;
                guard.tickets.remove(key);
                return Ok(positions);
            }
            Some(TicketAnswer::Staged(super::async_step::AmdStaged::Rows {
                rows: flat,
                vocabulary,
                steps,
                written,
            })) => {
                if rows.len() != *steps
                    || presence.len() != *steps
                    || rows.iter().any(|row| row.len() != *vocabulary)
                {
                    guard.note_no_record(device);
                    return Err(Status::INVALID);
                }
                for (row, source) in rows.iter_mut().zip(flat.chunks((*vocabulary).max(1))) {
                    row.copy_from_slice(source);
                }
                presence.fill(1);
                let written = *written;
                guard.tickets.remove(key);
                return Ok(written);
            }
        }
    };
    let (collected, mut guard) = step_unlocked_as(
        raw,
        |_| Ok(()),
        |model| model.collect_in_flight(key, rows, presence),
    );
    let held = guard
        .models
        .get(&raw)
        .is_some_and(|model| model.in_flight.seats_of(key).is_some());
    let device = guard
        .device_of_model(raw)
        .or_else(|| guard.device_of_executable(executable));
    match collected {
        Ok(written) => {
            guard.tickets.remove(key);
            Ok(written)
        }
        // destinations of the wrong shape: the ticket stays live
        Err(refusal) if held && refusal.status() == Status::INVALID => {
            guard.note_refusal(device, &refusal);
            Err(Status::INVALID)
        }
        Err(refusal) => {
            guard.tickets.remove(key);
            match guard.models.get_mut(&raw) {
                None => {
                    guard.note_no_record(device);
                    Err(RELEASED_MODEL)
                }
                Some(model) => {
                    // refused before the model was reached (a consumed fault): the pass is
                    // completed and its answer dropped with the ticket
                    model.abandon_in_flight(key);
                    guard.note_refusal(device, &refusal);
                    Err(refusal.status())
                }
            }
        }
    }
}

// ---- ABI 44 group 41: chained greedy rounds ------------------------------------------------------

/// **The text profiles whose models chain greedy rounds** (ABI 44 group 41): the mixed engine's
/// recurrent models, and Gemma 4's and the Llama family's programs on the dense engine. Every other
/// profile (encoders, Whisper, vision, voice, routed) steps one round at a time.
const CHAINED_PROFILES: [&str; 5] = [
    "amd-qwen38-mixed",
    "amd-qwen36-nvfp4",
    "amd-qwen38-mxfp4",
    "amd-dense-native",
    tenta_execution_artifact::GEMMA4_TEXT_PROFILE_NAME,
];

/// **How many chained rounds a model of `profile` may hold in flight**, a seat's included: two on a
/// hybrid text profile, one on every other.
fn chained_rounds(profile: &ProfileRefRepr) -> u32 {
    if profile
        .name()
        .is_ok_and(|name| CHAINED_PROFILES.contains(&name))
    {
        super::async_step::AMD_TICKET_LIMITS.chained as u32
    } else {
        1
    }
}

/// **ABI 44 group 41's `enqueue_step_greedy`, and ABI 70's `enqueue_step_picks`**: the admission
/// `step_greedy` makes (the seat, the executable's binding, every step's shape, a seat with
/// unconsumed image rows refused) and a chained ticket the book admits, then the model's own round
/// queued on the card behind the round in flight, the model back in the state and the lock
/// released when this returns. `draws[i]` is step `i`'s sampling parameters where it answers its
/// sampled pick (`None` its greedy pick; every step `None` for `enqueue_step_greedy`). Nothing in
/// flight is completed first: a round chains behind it. Every refusal has no effect; a round that
/// fails at its submission is the ticket's failure.
pub(crate) fn enqueue_chained_async(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    steps: &[tenta_device::plugin::repr::ChainedStepRepr],
    draws: &[Option<tenta_device::plugin::repr::SamplingParamsRepr>],
    ticket: u64,
    function: GroupFunction,
) -> AmdPluginResult<()> {
    use super::async_step::TicketAnswer;
    let key = (executable.0.raw, ticket);
    let raw = seat.model.0.raw;
    for step in steps {
        if step.admit(function).is_err() {
            return refused_unstepped(raw, AmdPluginRefusal::MalformedStruct("ChainedStepRepr"));
        }
    }
    let batched: Vec<BatchedStepRepr> = steps
        .iter()
        .map(|step| BatchedStepRepr {
            struct_size: std::mem::size_of::<BatchedStepRepr>(),
            slot: step.slot,
            token: step.token,
            position: step.position,
        })
        .collect();
    let (answer, mut guard) = step_unlocked_as(
        raw,
        |state| {
            state.tickets.admit_chained(key).map_err(ticket_refusal)?;
            state.admit_step_rows_as(executable, seat, &batched, batched.len(), function)
        },
        |model| {
            let word = if function == GroupFunction::EnqueueStepPicks {
                tenta_pool_runtime::ChainedWord::Picks
            } else {
                tenta_pool_runtime::ChainedWord::Greedy
            };
            model.enqueue_chained(key, word, steps, draws)
        },
    );
    match answer {
        Ok(()) => {
            guard.tickets.insert(key, TicketAnswer::Chained(raw));
            Ok(())
        }
        // **A refused round names its rule** (ABI 42 group 39): every `BUSY` of this word is a
        // chained round the backend cannot queue now, recorded as the device's last reason with the
        // rule (and the card) that refused it; the host runs the round unchained
        Err(refusal) => {
            let refusal = match refusal {
                AmdPluginRefusal::StepInFlight(reason) => {
                    AmdPluginRefusal::ChainedRoundBusy(reason.to_owned())
                }
                // the model's answer for good keeps its whole sentence (ABI 70)
                AmdPluginRefusal::ChainedPicksAbsent => AmdPluginRefusal::ChainedPicksAbsent,
                other if other.status() == Status::BUSY => {
                    AmdPluginRefusal::ChainedRoundBusy(other.to_string())
                }
                other => other,
            };
            let device = guard.device_of_model(raw);
            guard.note_refusal(device, &refusal);
            Err(refusal)
        }
    }
}

/// **Poisons a seat's recurrent state with `NaN`** on the mixed engine of model `raw`, for the card
/// tests of a row with no number in it (ABI 44 group 41).
#[cfg(test)]
pub(crate) fn poison_seat_state_for_a_test(raw: u64, seat: usize) -> std::io::Result<()> {
    let mut guard = backend();
    let model = guard
        .models
        .get_mut(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    // every card of a tensor group holds its own heads of the seat's state
    for card in std::iter::once(&mut model.engine).chain(model.stages.iter_mut()) {
        match card {
            resident::ResidentEngine::Mixed(engine) => engine.poison_state_for_a_test(seat)?,
            _ => return Err(std::io::Error::other("not the mixed engine")),
        }
    }
    Ok(())
}

/// **Every card's state records and their one byte budget** of the mixed engine of model `raw`
/// (`ScheduleEngine::record_budget`: records mapped, `P_effective`, free bytes), in rank order;
/// `None` for a card whose records are backed at the cut.
#[cfg(test)]
pub(crate) fn record_budgets_for_a_test(
    raw: u64,
) -> std::io::Result<Vec<Option<(usize, u64, u64)>>> {
    let guard = backend();
    let model = guard
        .models
        .get(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    std::iter::once(&model.engine)
        .chain(model.stages.iter())
        .map(|card| match card {
            resident::ResidentEngine::Mixed(engine) => Ok(engine.record_budget()),
            _ => Err(std::io::Error::other("not the mixed engine")),
        })
        .collect()
}

/// **The most blocks the one byte budget's account of model `raw` could ever hand out**
/// (`ScheduleEngine::one_budget_reach_blocks`), on its first card; `None` for a pool cut at its size.
#[cfg(test)]
pub(crate) fn one_budget_reach_for_a_test(raw: u64) -> std::io::Result<Option<usize>> {
    let guard = backend();
    let model = guard
        .models
        .get(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    match &model.engine {
        resident::ResidentEngine::Mixed(engine) => Ok(engine.one_budget_reach_blocks()),
        _ => Err(std::io::Error::other("not the mixed engine")),
    }
}

/// **Every card's key/value backing under the one byte budget** (`ScheduleEngine::kv_backing`:
/// extents backed, blocks the table may hand out, the budget's free bytes), in rank order.
#[cfg(test)]
pub(crate) fn kv_backing_for_a_test(raw: u64) -> std::io::Result<Vec<Option<(usize, usize, u64)>>> {
    let guard = backend();
    let model = guard
        .models
        .get(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    std::iter::once(&model.engine)
        .chain(model.stages.iter())
        .map(|card| match card {
            resident::ResidentEngine::Mixed(engine) => Ok(engine.kv_backing()),
            _ => Err(std::io::Error::other("not the mixed engine")),
        })
        .collect()
}

/// A card test's reading of a pool's account: own mapped bytes, what it may still take, the card's
/// mapped bytes, whether another workspace shares the card.
#[cfg(test)]
type AccountReading = (u64, u64, u64, bool);

/// **Every card's account of its card's one budget** of the mixed engine of model `raw`
/// (`ScheduleEngine::account_reading`: own mapped bytes, what it may still take, the card's mapped
/// bytes, whether another workspace shares the card), in rank order.
#[cfg(test)]
pub(crate) fn account_for_a_test(raw: u64) -> std::io::Result<Vec<Option<AccountReading>>> {
    let guard = backend();
    let model = guard
        .models
        .get(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    std::iter::once(&model.engine)
        .chain(model.stages.iter())
        .map(|card| match card {
            resident::ResidentEngine::Mixed(engine) => Ok(engine.account_reading()),
            _ => Err(std::io::Error::other("not the mixed engine")),
        })
        .collect()
}

/// **Moves every card's single-holder blocks out of its top extent and gives the extents no block
/// holds back** (`ScheduleEngine::relocate_kv`, `give_back_kv`): per card, the blocks moved and the
/// extents given back, and the time the two took over every card.
#[cfg(test)]
pub(crate) fn relocate_kv_for_a_test(
    raw: u64,
) -> std::io::Result<(Vec<(usize, usize)>, std::time::Duration)> {
    let mut guard = backend();
    let model = guard
        .models
        .get_mut(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    let started = std::time::Instant::now();
    let mut answers = Vec::new();
    for card in std::iter::once(&mut model.engine).chain(model.stages.iter_mut()) {
        match card {
            resident::ResidentEngine::Mixed(engine) => {
                let moved = engine.relocate_kv()?;
                let given = engine.give_back_kv()?;
                answers.push((moved, given));
            }
            _ => return Err(std::io::Error::other("not the mixed engine")),
        }
    }
    Ok((answers, started.elapsed()))
}

/// **Model `raw`'s own credit of its given-back records on its first card, nothing of another
/// model settled** (the committed queue's card test): the records still waiting for the card.
#[cfg(test)]
pub(crate) fn own_credit_for_a_test(raw: u64) -> std::io::Result<usize> {
    let mut guard = backend();
    let model = guard
        .models
        .get_mut(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    match &mut model.engine {
        resident::ResidentEngine::Mixed(engine) => Ok(engine.credit_given_back_records().waiting),
        _ => Err(std::io::Error::other("not the mixed engine")),
    }
}

/// **Whether a card of model `raw` holds a given-back piece of any account not yet credited**
/// (`LoadedModel::card_parked`: what opens the parked branch of `get_seat_capacity`).
#[cfg(test)]
pub(crate) fn card_parked_for_a_test(raw: u64) -> std::io::Result<bool> {
    let guard = backend();
    let model = guard
        .models
        .get(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    Ok(model.card_parked())
}

/// **Whether model `raw`'s last seat supply left records given back waiting for a card**
/// (`LoadedModel::records_waiting`).
#[cfg(test)]
pub(crate) fn records_waiting_for_a_test(raw: u64) -> std::io::Result<bool> {
    let guard = backend();
    let model = guard
        .models
        .get(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    Ok(model.records_waiting())
}

/// **Model `raw`'s copy queue on its first card, and whether the card's retention owner counts it
/// committed** (`None` where the card made no copy queue for the model).
#[cfg(test)]
pub(crate) fn copy_queue_committed_for_a_test(raw: u64) -> std::io::Result<Option<(u64, bool)>> {
    let guard = backend();
    let model = guard
        .models
        .get(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    let resident::ResidentEngine::Mixed(engine) = &model.engine else {
        return Err(std::io::Error::other("not the mixed engine"));
    };
    let Some(serial) = engine.queue_serials().1 else {
        return Ok(None);
    };
    let committed = engine
        .blocking_queues_named()
        .split(',')
        .any(|named| named.split(':').next() == Some(serial.to_string().as_str()));
    Ok(Some((serial, committed)))
}

/// **Every card's blocks of `seat` (in the seat's order) and the blocks its pool holds** (the
/// windowed import's card tests: an import chain's seat does not move between windows).
#[cfg(test)]
pub(crate) fn seat_blocks_for_a_test(
    raw: u64,
    seat: usize,
) -> std::io::Result<Vec<(Vec<u32>, usize)>> {
    let guard = backend();
    let model = guard
        .models
        .get(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    std::iter::once(&model.engine)
        .chain(model.stages.iter())
        .map(|card| match card {
            resident::ResidentEngine::Mixed(engine) => engine.seat_blocks_for_a_test(seat),
            _ => Err(std::io::Error::other("not the mixed engine")),
        })
        .collect()
}

/// **Card `card`'s block limit of model `raw` set to `limit`** (`ScheduleEngine::limit_kv_for_a_test`,
/// `NativePrefillEngine::limit_kv_for_a_test` for the dense engine;
/// `None` reads it): the limit before and the extent its seats hold.
#[cfg(test)]
pub(crate) fn limit_kv_for_a_test(
    raw: u64,
    card: usize,
    limit: Option<usize>,
) -> std::io::Result<(usize, usize)> {
    let mut guard = backend();
    let model = guard
        .models
        .get_mut(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    match std::iter::once(&mut model.engine)
        .chain(model.stages.iter_mut())
        .nth(card)
    {
        Some(resident::ResidentEngine::Mixed(engine)) => engine.limit_kv_for_a_test(limit),
        Some(resident::ResidentEngine::Dense(engine)) => engine.limit_kv_for_a_test(limit),
        _ => Err(std::io::Error::other("no text engine on that card")),
    }
}

/// **Holds every free byte of every card's budget but `keep`** (or gives `held` back when `keep` is
/// `None`), for the card test of a round with no room for its shadows; answers what each card holds.
#[cfg(test)]
pub(crate) fn hold_budget_for_a_test(
    raw: u64,
    keep: Option<u64>,
    held: &[u64],
) -> std::io::Result<Vec<u64>> {
    let mut guard = backend();
    let model = guard
        .models
        .get_mut(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    let mut answers = Vec::new();
    for (card, engine) in std::iter::once(&mut model.engine)
        .chain(model.stages.iter_mut())
        .enumerate()
    {
        match engine {
            resident::ResidentEngine::Mixed(engine) => match keep {
                Some(keep) => answers.push(engine.hold_budget_for_a_test(keep)),
                None => {
                    engine.release_budget_for_a_test(held.get(card).copied().unwrap_or(0));
                    answers.push(0);
                }
            },
            _ => return Err(std::io::Error::other("not the mixed engine")),
        }
    }
    Ok(answers)
}

/// **Holds every free byte of card `card`'s budget but `keep`**, the other cards' left as they are (the
/// group report's card test of a fuller rank); answers the bytes held, which
/// [`hold_budget_for_a_test`] with `keep` `None` gives back.
#[cfg(test)]
pub(crate) fn hold_budget_on_card_for_a_test(
    raw: u64,
    card: usize,
    keep: u64,
) -> std::io::Result<u64> {
    let mut guard = backend();
    let model = guard
        .models
        .get_mut(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    match std::iter::once(&mut model.engine)
        .chain(model.stages.iter_mut())
        .nth(card)
    {
        Some(resident::ResidentEngine::Mixed(engine)) => Ok(engine.hold_budget_for_a_test(keep)),
        _ => Err(std::io::Error::other("no mixed engine on that card")),
    }
}

/// **Each mixed card's free blocks of a model** (the card's own, the figure the placement report's
/// `free` is the least of), in stage order.
#[cfg(test)]
pub(crate) fn card_free_blocks_for_a_test(raw: u64) -> Vec<usize> {
    let guard = backend();
    let Some(model) = guard.models.get(&raw) else {
        return Vec::new();
    };
    std::iter::once(&model.engine)
        .chain(model.stages.iter())
        .filter_map(|card| card.store_card().map(|card| card.card_free_blocks()))
        .collect()
}

/// **Each dense card's pool blocks of a model**, in stage order (the dense span's card test).
#[cfg(test)]
pub(crate) fn dense_pools_for_a_test(raw: u64) -> Vec<usize> {
    let guard = backend();
    let Some(model) = guard.models.get(&raw) else {
        return Vec::new();
    };
    std::iter::once(&model.engine)
        .chain(model.stages.iter())
        .filter_map(|card| match card {
            resident::ResidentEngine::Dense(engine) => Some(engine.kv_pool().blocks()),
            _ => None,
        })
        .collect()
}

/// **Each card's pool of a model, as its budget range was cut** (the span under one budget's card
/// test): `(pool blocks, attention layers, one block's key and value bytes, the id bound's whole
/// blocks)` of every mixed card in stage order.
#[cfg(test)]
pub(crate) fn pool_ranges_for_a_test(raw: u64) -> Vec<(usize, usize, usize, usize, usize)> {
    let guard = backend();
    let Some(model) = guard.models.get(&raw) else {
        return Vec::new();
    };
    std::iter::once(&model.engine)
        .chain(model.stages.iter())
        .filter_map(|card| match card {
            resident::ResidentEngine::Mixed(engine) => engine.pool_range_reading(),
            _ => None,
        })
        .collect()
}

/// **Whether every card of the model has no transfer job pending, and the backend's own answer to
/// unregistering each of `regions`** (the A1 review's H2 card test: asked of the backend, past a
/// host that fenced the model).
#[cfg(test)]
pub(crate) fn transfers_settled_for_a_test(raw: u64, regions: &[u64]) -> (bool, Vec<bool>) {
    let mut guard = backend();
    let Some(model) = guard.models.get_mut(&raw) else {
        return (false, Vec::new());
    };
    let idle = model.transfer_jobs_idle();
    let given = regions
        .iter()
        .map(|id| model.unregister_region(*id).is_ok())
        .collect();
    (idle, given)
}

/// **Window `ticket` of model `raw` fails alone** (`LoadedModel::fail_window_for_a_test`): its jobs
/// stop on every card, the rest of its chain untouched.
#[cfg(test)]
pub(crate) fn fail_window_for_a_test(raw: u64, ticket: u64) {
    if let Some(model) = backend().models.get_mut(&raw) {
        model.fail_window_for_a_test(ticket);
    }
}

/// **Every card's host tier and one seat's blocks in it** (`ScheduleEngine::host_tier`,
/// `host_tier_seat`), and the bytes one extent of every arena takes on the card, in rank order.
#[cfg(test)]
#[allow(clippy::type_complexity)]
pub(crate) fn host_tier_for_a_test(
    raw: u64,
    seat: usize,
) -> std::io::Result<
    Vec<(
        Option<(usize, usize, u64, u64, u64)>,
        (usize, usize, usize),
        u64,
    )>,
> {
    let guard = backend();
    let model = guard
        .models
        .get(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    std::iter::once(&model.engine)
        .chain(model.stages.iter())
        .map(|card| match card {
            resident::ResidentEngine::Mixed(engine) => Ok((
                engine.host_tier(),
                engine.host_tier_seat(seat)?,
                engine.kv_extent_bytes(),
            )),
            resident::ResidentEngine::Dense(engine) => Ok((
                engine.host_tier(),
                engine.host_tier_seat(seat)?,
                engine.kv_extent_bytes(),
            )),
            _ => Err(std::io::Error::other("an engine with no key/value pool")),
        })
        .collect()
}

/// **Model `raw`'s disk tier below its host store and `seat`'s blocks in it**
/// (`ScheduleEngine::disk_tier_seat`), of its one card.
#[cfg(test)]
pub(crate) fn disk_tier_for_a_test(
    raw: u64,
    seat: usize,
) -> std::io::Result<(usize, usize, usize, u64)> {
    let guard = backend();
    let model = guard
        .models
        .get(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    match &model.engine {
        resident::ResidentEngine::Mixed(engine) => engine.disk_tier_seat(seat),
        resident::ResidentEngine::Dense(engine) => engine.disk_tier_seat(seat),
        _ => Err(std::io::Error::other("an engine with no key/value pool")),
    }
}

/// **The spills dense model `raw`'s pool has in flight on its one card**
/// (`NativePrefillEngine::spill_jobs_in_flight`).
#[cfg(test)]
pub(crate) fn dense_spill_jobs_for_a_test(raw: u64) -> std::io::Result<usize> {
    let guard = backend();
    let model = guard
        .models
        .get(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    match &model.engine {
        resident::ResidentEngine::Dense(engine) => Ok(engine.spill_jobs_in_flight()),
        _ => Err(std::io::Error::other("no dense engine")),
    }
}

/// **How many of `seat`'s leading blocks lie in model `raw`'s disk tier**
/// (`ScheduleEngine::deep_leading_seat`), of its one card.
#[cfg(test)]
pub(crate) fn deep_leading_for_a_test(raw: u64, seat: usize) -> std::io::Result<usize> {
    let guard = backend();
    let model = guard
        .models
        .get(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    match &model.engine {
        resident::ResidentEngine::Mixed(engine) => engine.deep_leading_seat(seat),
        resident::ResidentEngine::Dense(engine) => engine.deep_leading_seat(seat),
        _ => Err(std::io::Error::other("an engine with no key/value pool")),
    }
}

/// **Model `raw`'s stage window read through its arenas** (`ScheduleEngine::stage_window_probe`),
/// of its one card.
#[cfg(test)]
pub(crate) fn stage_window_for_a_test(raw: u64) -> std::io::Result<Option<(usize, usize)>> {
    let mut guard = backend();
    let model = guard
        .models
        .get_mut(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    match &mut model.engine {
        resident::ResidentEngine::Mixed(engine) => engine.stage_window_probe(),
        _ => Err(std::io::Error::other("not the mixed engine")),
    }
}

/// **Attaches the published DSpine drafter at `dir` to model `raw`'s drafting card** (a card test's
/// stand-in for the host's drafter load): converted as the host converts it (`Q8_0`, block 16), its
/// rings records of the one byte budget, made for `seats` seats over a 2,048-row pass.
#[cfg(test)]
pub(crate) fn attach_dspine_for_a_test(
    raw: u64,
    dir: &std::path::Path,
    seats: usize,
) -> std::io::Result<()> {
    let config = std::fs::read(dir.join("config.json"))?;
    let weights = std::fs::read(dir.join("model.safetensors"))?;
    let image = tenta_serving::dspine::DSpineImage::convert(
        &config,
        &weights,
        tenta_execution_artifact::DSpineEncoding::Q8_0,
        16,
    )
    .map_err(|error| std::io::Error::other(error.to_string()))?;
    drop(weights);
    let mut guard = backend();
    let model = guard
        .models
        .get_mut(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    let resident::ResidentEngine::Mixed(engine) = model.last_stage_for_a_test() else {
        return Err(std::io::Error::other("not the mixed engine"));
    };
    let drafter = crate::kernels::dspine::DSpineDrafter::new_with_rings(
        engine.card(),
        image.shape.clone(),
        &image.bytes,
        (seats, crate::kernels::precision::FP8_PROMPT_PASS, seats),
        crate::kernels::ring_cache::RingMode::Records,
    )?;
    engine
        .attach_drafter(Box::new(crate::kernels::drafter::Drafter::DSpine(drafter)))
        .map_err(|(error, _)| error)
}

/// **Attaches the catalogue's DFlash drafter `id`, read from `dir`, to model `raw`'s drafting card**, cut for that engine's
/// seats and prompt pass.
#[cfg(test)]
pub(crate) fn attach_pinned_dflash_for_a_test(
    raw: u64,
    id: &str,
    dir: &std::path::Path,
) -> std::io::Result<()> {
    let entry = tenta_serving::dflash::drafter_by_id(tenta_serving::dflash::CATALOGUE, id)
        .ok_or_else(|| std::io::Error::other("no such catalogue drafter"))?;
    let image = tenta_serving::dflash::load_pinned(entry, dir, 8)
        .map_err(|error| std::io::Error::other(error.to_string()))?;
    let mut guard = backend();
    let model = guard
        .models
        .get_mut(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    let resident::ResidentEngine::Mixed(engine) = model.last_stage_for_a_test() else {
        return Err(std::io::Error::other("not the mixed engine"));
    };
    engine.attach_dflash_image(image.shape.clone(), &image.bytes)
}

/// **A DSpine drafter model of the published drafter in `dir`, as the drafter load leaves it** (a
/// [`resident::LoadedDrafter`] on the drafting card of `target`'s model, beside a workspace record that
/// names it), answering its seat context: the card test's road to `attach_drafter` through the word,
/// whose split over a tensor group the host's drafter load reaches (TF-P02-104, 2026-11-20).
#[cfg(test)]
pub(crate) fn lend_dspine_for_a_test(
    target: &SeatContextRepr,
    dir: &std::path::Path,
    seats: usize,
) -> std::io::Result<SeatContextRepr> {
    lend_dspine(target, dir, seats, false).map(|(context, _)| context)
}

/// **[`lend_dspine_for_a_test`] made as the plugin's drafter load makes it** (`LoadedModel`'s drafter
/// seal, `resident_with_rings`): the image's card part written into a buffer of its own, `seats` seats
/// drafting [`crate::kernels::dspine::dspine_pool_rings`] of them a pass, every ring a record, the head's
/// rows in its logits buffer and no append rows housed (one whole card lends its target's at the attach,
/// a split rank houses its own): what `tenta serve` attaches, and the figure the host's drafter plan
/// charges. Answers its seat context and its shape.
#[cfg(test)]
pub(crate) fn load_dspine_for_a_test(
    target: &SeatContextRepr,
    dir: &std::path::Path,
    seats: usize,
) -> std::io::Result<(SeatContextRepr, tenta_execution_artifact::DSpineShape)> {
    lend_dspine(target, dir, seats, true)
}

#[cfg(test)]
fn lend_dspine(
    target: &SeatContextRepr,
    dir: &std::path::Path,
    seats: usize,
    as_loaded: bool,
) -> std::io::Result<(SeatContextRepr, tenta_execution_artifact::DSpineShape)> {
    let config = std::fs::read(dir.join("config.json"))?;
    let weights = std::fs::read(dir.join("model.safetensors"))?;
    let image = tenta_serving::dspine::DSpineImage::convert(
        &config,
        &weights,
        // the load's MLP is the one the server converts (MXFP4); the lend keeps its Q8_0 MLP
        if as_loaded {
            tenta_serving::dspine::DSPINE_SERVED_MLP
        } else {
            tenta_execution_artifact::DSpineEncoding::Q8_0
        },
        16,
    )
    .map_err(|error| std::io::Error::other(error.to_string()))?;
    drop(weights);
    let mut guard = backend();
    let record = guard
        .workspaces
        .get(&target.workspace.0.raw)
        .map(|record| (record.device, record.security, record.policy))
        .ok_or_else(|| std::io::Error::other("no such workspace"))?;
    let model = guard
        .models
        .get_mut(&target.model.0.raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    let resident::ResidentEngine::Mixed(engine) = model.last_stage_for_a_test() else {
        return Err(std::io::Error::other("not the mixed engine"));
    };
    let card = engine.card().clone();
    let drafter = if as_loaded {
        let layout = tenta_execution_artifact::DSpineLayout::of(&image.shape)
            .map_err(|error| std::io::Error::other(error.to_string()))?;
        let (on_card, table) = image.bytes.split_at(layout.device_bytes());
        let mut weights = crate::memory::MemoryBuffer::allocate(
            &card,
            crate::kernels::qwen::allocation_bytes(on_card.len() as u64),
            crate::memory::MemoryKind::DeviceData,
        )?;
        weights.hold_as(crate::memory::ChargedAs::Weights);
        weights.write(0, on_card)?;
        crate::kernels::dspine::DSpineDrafter::resident_with_rings(
            &card,
            image.shape.clone(),
            weights,
            table.to_vec(),
            (
                seats,
                crate::kernels::precision::FP8_PROMPT_PASS,
                crate::kernels::dspine::dspine_pool_rings(seats),
            ),
            image.shape.vocabulary as usize,
            crate::kernels::ring_cache::RingMode::Records,
        )?
    } else {
        crate::kernels::dspine::DSpineDrafter::new_with_rings(
            &card,
            image.shape.clone(),
            &image.bytes,
            (seats, crate::kernels::precision::FP8_PROMPT_PASS, seats),
            crate::kernels::ring_cache::RingMode::Records,
        )?
    };
    let (raw, generation) = guard.raw();
    guard.drafters.insert(
        raw,
        resident::LoadedDrafter {
            device: record.0,
            physical: u64::from(card.gpu_id()),
            snapshot: ContentHashRepr::ZERO,
            shape: resident::ResidentDrafterShape::DSpine(image.shape.clone()),
            drafter: Some(Box::new(crate::kernels::drafter::Drafter::DSpine(drafter))),
            gemma4: None,
            nano: None,
        },
    );
    let device = DeviceHandle::new(record.0, generation);
    let workspace = guard.workspace_for_a_test(device, raw, record.1, record.2);
    Ok((
        SeatContextRepr {
            model: ModelHandle::new(raw, generation),
            workspace,
            ..*target
        },
        image.shape,
    ))
}

/// **The shared DFlash 2 drafter of `dir`** (a reference export's `config.json` and `model.safetensors`, converted as the
/// server converts it, `DFlashImage::convert_dflash2`) loaded beside `target`'s mixed engine as the drafter load seals it
/// (`kernels::gemma4::dflash::Gemma4Drafter`, its image on the target's card and its codebooks in host memory), for
/// `seats` seats over a window of `window` positions. Answers its seat context and its shape.
#[cfg(test)]
pub(crate) fn load_shared_dflash_for_a_test(
    target: &SeatContextRepr,
    dir: &std::path::Path,
    seats: usize,
    window: usize,
) -> std::io::Result<(SeatContextRepr, tenta_execution_artifact::DFlashShape)> {
    let config = std::fs::read(dir.join("config.json"))?;
    let weights = std::fs::read(dir.join("model.safetensors"))?;
    let image = tenta_serving::dflash::DFlashImage::convert_dflash2(&config, &weights, 16)
        .map_err(|error| std::io::Error::other(error.to_string()))?;
    drop(weights);
    seal_gemma_drafter_for_a_test(
        target,
        &image,
        (seats, window, crate::kernels::precision::FP8_PROMPT_PASS),
    )
}

/// **The catalogue's pinned drafter `id`, fetched under `dir`** (`tenta_serving::dflash::load_pinned`: Meta's `Q4_K`
/// GGUF drafter of Muse Glimmer kept in its blocks) loaded beside `target`'s Gemma program as the drafter load seals it,
/// for `seats` seats over a window of `window` positions, capturing the target's 256-row prompt passes. Answers its seat
/// context and its shape.
#[cfg(test)]
pub(crate) fn load_pinned_dflash_for_a_test(
    target: &SeatContextRepr,
    (id, dir): (&str, &std::path::Path),
    seats: usize,
    window: usize,
) -> std::io::Result<(SeatContextRepr, tenta_execution_artifact::DFlashShape)> {
    let entry = tenta_serving::dflash::drafter_by_id(tenta_serving::dflash::CATALOGUE, id)
        .ok_or_else(|| std::io::Error::other("no such catalogue drafter"))?;
    let image = tenta_serving::dflash::load_pinned(entry, dir, 8)
        .map_err(|error| std::io::Error::other(error.to_string()))?;
    seal_gemma_drafter_for_a_test(
        target,
        &image,
        (seats, window, crate::kernels::working::CHUNK_TOKENS),
    )
}

/// **`image` made a drafter on `target`'s last card** (`kernels::gemma4::dflash::Gemma4Drafter`, its card part written
/// into a buffer there and its tables in host memory), as the drafter load seals it, for `(seats, window, capture rows)`.
#[cfg(test)]
fn seal_gemma_drafter_for_a_test(
    target: &SeatContextRepr,
    image: &tenta_serving::dflash::DFlashImage,
    (seats, window, rows): (usize, usize, usize),
) -> std::io::Result<(SeatContextRepr, tenta_execution_artifact::DFlashShape)> {
    let projections = image.layout.projections();
    let mut guard = backend();
    let record = guard
        .workspaces
        .get(&target.workspace.0.raw)
        .map(|record| (record.device, record.security, record.policy))
        .ok_or_else(|| std::io::Error::other("no such workspace"))?;
    let model = guard
        .models
        .get_mut(&target.model.0.raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    let card = match model.last_stage_for_a_test() {
        resident::ResidentEngine::Mixed(engine) => engine.card().clone(),
        resident::ResidentEngine::Dense(engine) => engine.card().clone(),
        _ => {
            return Err(std::io::Error::other(
                "no engine a Gemma drafter drafts beside",
            ));
        }
    };
    let (on_card, tables) = image.bytes.split_at(image.layout.device_bytes());
    let mut on = crate::memory::MemoryBuffer::allocate(
        &card,
        crate::kernels::qwen::allocation_bytes(on_card.len() as u64),
        crate::memory::MemoryKind::DeviceData,
    )?;
    on.hold_as(crate::memory::ChargedAs::Weights);
    on.write(0, on_card)?;
    let drafter = crate::kernels::gemma4::dflash::Gemma4Drafter::new(
        &card,
        (image.shape.clone(), projections),
        (std::rc::Rc::new(on), tables.to_vec()),
        (seats, window, rows),
    )?;
    let (raw, generation) = guard.raw();
    guard.drafters.insert(
        raw,
        resident::LoadedDrafter {
            device: record.0,
            physical: u64::from(card.gpu_id()),
            snapshot: ContentHashRepr::ZERO,
            shape: resident::ResidentDrafterShape::DFlash(image.shape.clone(), projections),
            drafter: None,
            gemma4: Some(Box::new(drafter)),
            nano: None,
        },
    );
    let device = DeviceHandle::new(record.0, generation);
    let workspace = guard.workspace_for_a_test(device, raw, record.1, record.2);
    Ok((
        SeatContextRepr {
            model: ModelHandle::new(raw, generation),
            workspace,
            ..*target
        },
        image.shape.clone(),
    ))
}

/// **Every card of model `raw`, as a split drafter leaves it**: `(whether it drafts with a split rank,
/// whether it keeps one detached, its free bytes now)`, in rank order.
#[cfg(test)]
pub(crate) fn split_drafter_for_a_test(raw: u64) -> std::io::Result<Vec<(bool, bool, u64)>> {
    let mut guard = backend();
    let model = guard
        .models
        .get_mut(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    let mut cards = Vec::new();
    for engine in model.mixed_cards_for_a_test() {
        engine.retire_released();
        cards.push((
            engine.drafts_split_only(),
            engine.kept_rank().is_some(),
            engine.card().device_memory()?.available(),
        ));
    }
    Ok(cards)
}

/// **What the drafting card of model `raw` reads of the ring rule** over its first `seats` seats
/// (`ScheduleEngine::ring_ride_for_a_test`); `None` without a drafter.
#[cfg(test)]
pub(crate) fn ring_ride_for_a_test(
    raw: u64,
    seats: usize,
) -> std::io::Result<Option<crate::kernels::schedule::RingRideReading>> {
    let mut guard = backend();
    let model = guard
        .models
        .get_mut(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    match model.last_stage_for_a_test() {
        resident::ResidentEngine::Mixed(engine) => Ok(engine.ring_ride_for_a_test(seats)),
        _ => Err(std::io::Error::other("not the mixed engine")),
    }
}

/// **Every card's KV ring** (`ScheduleEngine::kv_ring`): `(passes streamed, layer blocks copied,
/// bytes of P its banks hold)`, `None` for a card that cut none.
#[cfg(test)]
pub(crate) fn kv_ring_for_a_test(raw: u64) -> std::io::Result<Vec<Option<(u64, u64, u64)>>> {
    let guard = backend();
    let model = guard
        .models
        .get(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    std::iter::once(&model.engine)
        .chain(model.stages.iter())
        .map(|card| match card {
            resident::ResidentEngine::Mixed(engine) => Ok(engine.kv_ring()),
            _ => Err(std::io::Error::other("not the mixed engine")),
        })
        .collect()
}

/// **The image an export of `handle` writes, read by the copy program on every card**
/// ([`resident::LoadedModel::reference_image`]): the card tests' reference for the banks' image.
#[cfg(test)]
pub(crate) fn reference_image_for_a_test(raw: u64, handle: u64) -> std::io::Result<Vec<u8>> {
    let mut guard = backend();
    let model = guard
        .models
        .get_mut(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    model.settle_in_flight();
    model.reference_image(handle)
}

/// **Maps every free card block to `seat` on every card** (`ScheduleEngine::drain_free_kv_blocks_for_a_test`):
/// the free blocks before and after, card by card.
#[cfg(test)]
pub(crate) fn drain_free_kv_blocks_for_a_test(
    raw: u64,
    seat: usize,
) -> std::io::Result<Vec<(usize, usize)>> {
    let mut guard = backend();
    let model = guard
        .models
        .get_mut(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    std::iter::once(&mut model.engine)
        .chain(model.stages.iter_mut())
        .map(|card| match card {
            resident::ResidentEngine::Mixed(engine) => engine.drain_free_kv_blocks_for_a_test(seat),
            _ => Err(std::io::Error::other("not the mixed engine")),
        })
        .collect()
}

/// **Gives back every card's spare state records** (`ScheduleEngine::give_back_spare_records`).
#[cfg(test)]
pub(crate) fn give_back_spare_records_for_a_test(raw: u64) -> std::io::Result<()> {
    let mut guard = backend();
    let model = guard
        .models
        .get_mut(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    for card in std::iter::once(&mut model.engine).chain(model.stages.iter_mut()) {
        match card {
            resident::ResidentEngine::Mixed(engine) => engine.give_back_spare_records()?,
            _ => return Err(std::io::Error::other("not the mixed engine")),
        }
    }
    Ok(())
}

/// **Every scratch buffer of a model's passes filled with `NaN`** on every card of its group, for
/// the card tests that padding rows reach no real row (`ScheduleEngine::fill_scratch_for_a_test`),
/// or with zeros to clear what an earlier fill left.
#[cfg(test)]
pub(crate) fn fill_scratch_for_a_test(
    raw: u64,
    only: Option<&str>,
    byte: u8,
) -> std::io::Result<()> {
    let mut guard = backend();
    let model = guard
        .models
        .get_mut(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    for card in std::iter::once(&mut model.engine).chain(model.stages.iter_mut()) {
        match card {
            resident::ResidentEngine::Mixed(engine) => {
                engine.fill_scratch_for_a_test(only, byte)?
            }
            _ => return Err(std::io::Error::other("not the mixed engine")),
        }
    }
    Ok(())
}

/// **Every key and value of a model's cache filled with NaN** on every card of its group, for the
/// card tests that a row reads no cache position past its own (`ScheduleEngine::fill_cache_for_a_test`).
#[cfg(test)]
pub(crate) fn poison_cache_for_a_test(raw: u64) -> std::io::Result<()> {
    fill_cache_for_a_test(raw, 0xff)
}

/// Every key and value of a model's cache filled with `byte` on every card of its group.
#[cfg(test)]
pub(crate) fn fill_cache_for_a_test(raw: u64, byte: u8) -> std::io::Result<()> {
    let mut guard = backend();
    let model = guard
        .models
        .get_mut(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    for card in std::iter::once(&mut model.engine).chain(model.stages.iter_mut()) {
        match card {
            resident::ResidentEngine::Mixed(engine) => engine.fill_cache_for_a_test(byte)?,
            _ => return Err(std::io::Error::other("not the mixed engine")),
        }
    }
    Ok(())
}

/// **The last layer every card of a model's passes runs** (`None`: every layer), for the card tests
/// that find the first layer whose residual is not a number (`ScheduleEngine::set_layer_cut_for_a_test`).
#[cfg(test)]
pub(crate) fn set_layer_cut_for_a_test(raw: u64, cut: Option<usize>) -> std::io::Result<()> {
    let mut guard = backend();
    let model = guard
        .models
        .get_mut(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    for card in std::iter::once(&mut model.engine).chain(model.stages.iter_mut()) {
        match card {
            resident::ResidentEngine::Mixed(engine) => engine.set_layer_cut_for_a_test(cut),
            _ => return Err(std::io::Error::other("not the mixed engine")),
        }
    }
    Ok(())
}

/// **Forces the exchange algorithm of every card of a model's tensor group** (a card test's
/// instrument, TF-P02-104: a two-shot forced on the real pair, held to one-shot's bits).
#[cfg(test)]
pub(crate) fn set_exchange_for_a_test(
    raw: u64,
    algorithm: tenta_tensor_parallel::partition::ExchangeAlgorithm,
) -> std::io::Result<()> {
    let mut guard = backend();
    let model = guard
        .models
        .get_mut(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    let ranks = 1 + model.stages.len();
    let choice = tenta_tensor_parallel::exchange::ExchangeChoice::forced(ranks, algorithm)
        .map_err(|error| std::io::Error::other(error.to_string()))?;
    for card in std::iter::once(&mut model.engine).chain(model.stages.iter_mut()) {
        match card {
            resident::ResidentEngine::Mixed(engine) => engine.tensor_set_exchange(choice)?,
            resident::ResidentEngine::Dense(engine) => engine.tensor_set_exchange(choice)?,
            _ => return Err(std::io::Error::other("not a tensor group's engine")),
        }
    }
    Ok(())
}

/// **What a card test reads of every card of a model after a pass**: the residual row `row`, its
/// W4A8 token scales and the scratch census of each card (`ScheduleEngine`'s readbacks), with the
/// first card's layer kinds.
#[cfg(test)]
pub(crate) struct CardReadback {
    pub(crate) hidden: Vec<f32>,
    pub(crate) scales: Vec<f32>,
    pub(crate) census: Vec<crate::kernels::schedule::BufferCensus>,
}

/// The readbacks of every card of a model (`census` only when asked) and the layer kinds.
#[cfg(test)]
pub(crate) fn readback_for_a_test(
    raw: u64,
    row: usize,
    census: bool,
) -> std::io::Result<(Vec<CardReadback>, Vec<bool>)> {
    let mut guard = backend();
    let model = guard
        .models
        .get_mut(&raw)
        .ok_or_else(|| std::io::Error::other("no such model"))?;
    let mut cards = Vec::new();
    let mut kinds = Vec::new();
    for card in std::iter::once(&mut model.engine).chain(model.stages.iter_mut()) {
        match card {
            resident::ResidentEngine::Mixed(engine) => {
                if kinds.is_empty() {
                    kinds = engine.layer_kinds_for_a_test();
                }
                cards.push(CardReadback {
                    hidden: engine.hidden_row_for_a_test(row)?,
                    scales: engine.w4a8_token_scales_for_a_test(row)?,
                    census: if census {
                        engine.scratch_census_for_a_test()?
                    } else {
                        Vec::new()
                    },
                });
            }
            _ => return Err(std::io::Error::other("not the mixed engine")),
        }
    }
    Ok((cards, kinds))
}

/// **ABI 44 group 41's `collect_step_greedy`, and ABI 70's `collect_step_picks`**: the oldest
/// chained round of the executable's model waited for with the model out of the state, as a step
/// word runs, one record a step written into the destination of its kind (`greedy`, `sampled`; no
/// sampled destination for `collect_step_greedy`), and the ticket retired. A destination of the
/// wrong length, and a ticket that is not the model's oldest, are refused and leave the ticket
/// live; a ticket of another word (`word` names the collect's, which must match the enqueue's) is
/// `INVALID` and stays live; a ticket whose model was released answers
/// `CANCELLED`.
pub(crate) fn collect_chained_async(
    executable: ExecutableHandle,
    ticket: u64,
    word: tenta_pool_runtime::ChainedWord,
    greedy: &mut [tenta_device::plugin::repr::GreedyPickRepr],
    sampled: &mut [tenta_device::plugin::repr::SampledPickRepr],
) -> Result<u64, Status> {
    use super::async_step::{RELEASED_MODEL, TicketAnswer};
    let key = (executable.0.raw, ticket);
    // **every refusal of the collect sets its device's group 39 record** (ABI 42), as
    // `collect_step`'s do
    let raw = {
        let mut guard = locked();
        match guard.tickets.get(key) {
            Some(TicketAnswer::Chained(raw)) => *raw,
            _ => {
                let device = guard.device_of_executable(executable);
                guard.note_no_record(device);
                return Err(Status::INVALID);
            }
        }
    };
    let (collected, mut guard) = step_unlocked_as(
        raw,
        |_| Ok(()),
        |model| model.collect_chained(key, word, greedy, sampled),
    );
    let held = guard
        .models
        .get(&raw)
        .is_some_and(|model| model.chained.holds(key));
    let device = guard
        .device_of_model(raw)
        .or_else(|| guard.device_of_executable(executable));
    match collected {
        Ok(written) => {
            guard.tickets.remove(key);
            Ok(written)
        }
        // a destination of the wrong length, or not the oldest round: the ticket stays live
        Err(refusal) if held && refusal.status() == Status::INVALID => {
            guard.note_refusal(device, &refusal);
            Err(Status::INVALID)
        }
        Err(refusal) => {
            guard.tickets.remove(key);
            match guard.models.get_mut(&raw) {
                None => {
                    guard.note_no_record(device);
                    Err(RELEASED_MODEL)
                }
                Some(model) => {
                    // refused before the model was reached (a consumed fault): the passes are
                    // completed and this round's answer dropped with the ticket
                    model.abandon_chained(key);
                    guard.note_refusal(device, &refusal);
                    Err(refusal.status())
                }
            }
        }
    }
}

/// **ABI 20 group 22's `verify_rows`**: the seat's workspace and the executable's binding to the
/// `(model, workspace)` pair, then the model's own verify pass, every row into its own
/// destination, complete on return — with the lock released across the pass ([`step_unlocked`]).
pub(crate) fn verify_rows_unlocked(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    runs: &[(u32, u64, Vec<u32>)],
    rows: &mut [&mut [f32]],
) -> AmdPluginResult<u64> {
    step_unlocked(
        seat.model.0.raw,
        |state| {
            state.admit_step(executable, seat, GroupFunction::VerifyRows)?;
            // a verify writes generated tokens: a seat with unconsumed image rows takes none
            state.admit_image_steps(seat.model.0.raw, runs.iter().map(|(slot, _, _)| *slot))
        },
        |model| Ok(model.verify_rows(runs, rows)? as u64),
    )
    .0
}

/// **ABI 30 group 31's `prefill_rows`** (ADR-0058): the admission `verify_rows` makes, then the
/// model's own chunks, every deciding chunk's row into its own destination, complete on return —
/// with the lock released across the chunks ([`step_unlocked`]).
pub(crate) fn prefill_rows_unlocked(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    chunks: &[crate::plugin::resident::SeatPrefillChunk],
    rows: &mut [&mut [f32]],
) -> AmdPluginResult<u64> {
    // **The image rows of the call** (ABI 38): planned and read under the lock, with the
    // admission, so the tower's regions are read while nothing writes them; staged on the text
    // model's engine and copied into the passes while the lock is released.
    let feed = std::cell::RefCell::new(None);
    let raw = seat.model.0.raw;
    let (result, mut guard) = step_unlocked(
        raw,
        |state| {
            state.admit_step(executable, seat, GroupFunction::PrefillRows)?;
            let calls: Vec<(u32, u64, &[u32])> = chunks
                .iter()
                .map(|chunk| (chunk.slot, chunk.first, chunk.tokens.as_slice()))
                .collect();
            *feed.borrow_mut() = state.image_feed(raw, &calls)?;
            Ok(())
        },
        |model| {
            let feed = feed.borrow();
            model.with_image_feed(feed.as_ref(), |model| {
                AmdBackend::prefill_rows_on(model, chunks, rows)
            })
        },
    );
    if result.is_ok() && feed.borrow().is_some() {
        guard.mirror_attached(raw);
    }
    result
}

/// **ABI 72 group 48's `prefill_chunk_run`** (the ADR-0013 amendments of 2026-12-04 and 2026-12-08): the admission
/// `prefill_rows` makes, then the model's run of one seat's chunks ([`crate::plugin::resident::ResidentModel`]'s
/// `prefill_chunk_run`), with the lock released across it ([`step_unlocked`]). Answers the chunks written whole and
/// the run's answer. NemoChonk Nano takes image rows in the blocks its chunks join to; of any other text model with a
/// tower the call is refused before any effect: the host then runs its chunks one a word.
pub(crate) fn prefill_chunk_run_unlocked(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    chunks: &[crate::plugin::resident::SeatPrefillChunk],
    rows: &mut [&mut [f32]],
) -> (u64, AmdPluginResult<()>) {
    let completed = std::cell::Cell::new(0_usize);
    let feed = std::cell::RefCell::new(None);
    let raw = seat.model.0.raw;
    let (result, mut guard) = step_unlocked(
        raw,
        |state| {
            state.admit_step(executable, seat, GroupFunction::PrefillChunkRun)?;
            let calls: Vec<(u32, u64, &[u32])> = chunks
                .iter()
                .map(|chunk| (chunk.slot, chunk.first, chunk.tokens.as_slice()))
                .collect();
            let read = state.image_feed(raw, &calls)?;
            let joins =
                |model: &LoadedModel| matches!(model.engine, resident::ResidentEngine::Nano(_));
            if read.is_some() && !state.models.get(&raw).is_some_and(joins) {
                return Err(AmdPluginRefusal::MalformedStepPayload(
                    "a prompt chunk run carries image rows",
                ));
            }
            *feed.borrow_mut() = read;
            Ok(())
        },
        |model| {
            let feed = feed.borrow();
            let answer = model.with_image_feed(feed.as_ref(), |model| {
                model.prefill_chunk_run(chunks, rows, &completed)
            });
            // the chunks written before a refusal stay written, and so do the rows they took
            if let (Err(_), Some(feed)) = (&answer, feed.as_ref()) {
                model.consume_image_rows(feed.seats.iter().take(completed.get()));
            }
            answer
        },
    );
    if feed.borrow().is_some() {
        guard.mirror_attached(raw);
    }
    (completed.get() as u64, result)
}

/// **ABI 20 group 22's `draft`** (TF-P02-021): the admission `verify_rows` makes, then up to
/// `out.len()` proposals after `last_token` on the seat's attached drafter, with the lock released
/// across the drafter's pass ([`step_unlocked`]); a failed pass gives the drafter back with the lock
/// held again ([`AmdBackend::settle_draft`]).
pub(crate) fn draft_unlocked(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    last_token: u32,
    out: &mut [u32],
) -> AmdPluginResult<u64> {
    let (drafted, mut guard) = step_unlocked(
        seat.model.0.raw,
        |state| state.admit_step(executable, seat, GroupFunction::Draft),
        |model| Ok(model.draft(seat.slot, last_token, out)),
    );
    match drafted {
        Ok(drafted) => guard.settle_draft(seat.model.0.raw, drafted),
        Err(refusal) => Err(refusal),
    }
}

/// Resets the process-global state to an initial empty state.
pub fn reset() {
    let mut guard = backend();
    *guard = AmdBackend::new();
    // a card test's span takes a fresh peer link, never one an earlier test left idle (a pooled link
    // larger than a later span's would hold that span's seam past what its answer prices)
    #[cfg(test)]
    crate::kernels::stage::forget_idle_links_for_a_test();
}

/// The lock a test takes before configuring the process-global plugin.
pub fn plugin_lock() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    let cell = LOCK.get_or_init(|| Mutex::new(()));
    match cell.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

#[cfg(test)]
mod stepping_tests {
    use super::*;
    use std::time::Duration;

    /// **While a model is out stepping (TF-P02-117), a word naming another model takes the state at
    /// once, and a word naming it or no model waits for its return.** The model out is stood in
    /// for by its entry alone, as a step on a card leaves it; its return wakes the waiter.
    ///
    /// **Mutation.** Make `backend` wait for nothing: the waiter takes the state while model 41
    /// is out and the first `recv_timeout` succeeds. Make `backend_naming` wait for every model:
    /// the word naming model 42 never returns.
    #[test]
    fn another_models_word_runs_while_one_steps_and_every_other_word_waits() {
        let _serial = plugin_lock();
        reset();
        backend().stepping.insert(41, 7);
        drop(backend_naming(42));
        let (sent, received) = std::sync::mpsc::channel();
        let naming = sent.clone();
        let waiters = [
            std::thread::spawn(move || {
                let state = backend();
                sent.send(state.stepping.len()).expect("the test listens");
            }),
            std::thread::spawn(move || {
                let state = backend_naming(41);
                naming.send(state.stepping.len()).expect("the test listens");
            }),
        ];
        assert!(
            received.recv_timeout(Duration::from_millis(200)).is_err(),
            "a word took the state while the model it must see was out"
        );
        drop(returned(41, None));
        for _ in 0..2 {
            let seen = received
                .recv_timeout(Duration::from_secs(10))
                .expect("woken by the model's return");
            assert_eq!(seen, 0);
        }
        for waiter in waiters {
            waiter.join().expect("a waiter");
        }
    }

    /// **A `prefill_rows` call whose chunks decide nothing reaches the backend** (TF-P02-117): it
    /// has no destination row, and the empty list used to be refused `INVALID` before anything was
    /// admitted, so every chunk of a prompt but its last went the lone road. Now it is admitted
    /// exactly as a deciding call is: both name a seat of no live generation and both are refused
    /// for that, with the same status.
    ///
    /// **Mutation.** Drop the empty-destination branch in `tables::prefill_rows`: the call that
    /// decides nothing answers `INVALID` and differs from the deciding one.
    #[test]
    fn a_prefill_call_that_decides_nothing_is_admitted_as_a_deciding_one() {
        use tenta_device::plugin::repr::{
            ModelHandle, MutSliceRepr, OpaqueHandle, PrefillChunkRepr, SecurityEnvelope, SliceRepr,
            WorkspaceHandle,
        };
        let _serial = plugin_lock();
        reset();
        let prefill = crate::plugin::tables::batched_prefill_table()
            .prefill_rows
            .expect("the AMD backend offers prefill_rows");
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: SecurityEnvelope {
                security_context: 7,
                tenant: 11,
            },
            device_incarnation: 99,
            model: ModelHandle(OpaqueHandle::new(5, 99)),
            workspace: WorkspaceHandle(OpaqueHandle::new(6, 99)),
            slot: 0,
            waiting: 0,
        };
        let tokens = [1_u32, 2, 3];
        let status_of = |decides: bool| {
            let chunk = PrefillChunkRepr {
                struct_size: std::mem::size_of::<PrefillChunkRepr>(),
                slot: 0,
                decides: u32::from(decides),
                first_position: 0,
                tokens: SliceRepr::of(&tokens),
                prompt_end: tokens.len() as u64,
            };
            let mut row = vec![0.0_f32; 8];
            let destinations = if decides {
                vec![MutSliceRepr::of(row.as_mut_slice())]
            } else {
                Vec::new()
            };
            let mut out = 0_u64;
            prefill(
                ExecutableHandle(OpaqueHandle::new(4, 99)),
                &seat,
                SliceRepr::of(std::slice::from_ref(&chunk)),
                SliceRepr::of(&destinations),
                &mut out,
            )
        };
        let deciding = status_of(true);
        let deciding_nothing = status_of(false);
        assert_ne!(deciding, Status::OK);
        assert_eq!(deciding_nothing, deciding);
        assert_ne!(
            deciding_nothing,
            Status::INVALID,
            "refused before admission"
        );
    }

    /// **After this process consumed a fault, every card's step is the device's refusal**
    /// (TF-P02-121): the kernel does not say which card faulted, so no card keeps serving once the
    /// host may fence one card alone. A step admitted before the fault and answered after it is
    /// refused too.
    ///
    /// **Mutation.** Drop the check in `step_unlocked`: the first assertion answers
    /// `NoResidentModel`.
    #[test]
    fn a_consumed_fault_refuses_every_step_as_the_device_s() {
        let _serial = plugin_lock();
        reset();
        FAULT_SEEN_FOR_TEST.with(|seen| seen.set(true));
        let (result, guard) = step_unlocked(99, |_| Ok(()), |_| Ok(()));
        let status = result.as_ref().map_err(AmdPluginRefusal::status);
        drop(guard);
        let late = after_fault(Ok(3_u64));
        FAULT_SEEN_FOR_TEST.with(|seen| seen.set(false));
        assert!(
            matches!(result, Err(AmdPluginRefusal::Device(_))),
            "{result:?}"
        );
        assert_eq!(status, Err(Status::DEVICE_LOST));
        assert!(matches!(late, Err(AmdPluginRefusal::Device(_))));
        assert_eq!(after_fault(Ok(3_u64)), Ok(3));
    }

    /// **A step of a model that is not resident is refused under the lock and leaves nothing out.**
    #[test]
    fn a_step_of_no_model_is_refused_and_leaves_nothing_out() {
        let _serial = plugin_lock();
        reset();
        let (result, guard) = step_unlocked(99, |_| Ok(()), |_| Ok(()));
        assert!(matches!(result, Err(AmdPluginRefusal::NoResidentModel(_))));
        assert!(guard.stepping.is_empty());
        drop(guard);
        let (result, guard) = step_unlocked(
            99,
            |_| Err(AmdPluginRefusal::MalformedStepPayload("refused before")),
            |_| Ok(()),
        );
        assert_eq!(
            result,
            Err(AmdPluginRefusal::MalformedStepPayload("refused before"))
        );
        assert!(guard.stepping.is_empty());
    }
}

#[cfg(test)]
mod source_registration_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tenta_device::plugin::repr::{SourceOperationContext, SourceParentEndpoint};

    static CALLBACK_ENTRIES: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn unexpected_install_callback(
        _context: *mut core::ffi::c_void,
        _request: *const tenta_device::plugin::repr::SourceParentRequest,
        _reply: *mut tenta_device::plugin::repr::SourceParentReply,
    ) -> Status {
        CALLBACK_ENTRIES.fetch_add(1, Ordering::AcqRel);
        Status::INVALID
    }

    fn original_device(state: &mut AmdBackend, raw: u64) -> DeviceHandle {
        state
            .admit(ActiveResource::Lease)
            .expect("fixture device lease");
        state.devices.insert(
            raw,
            OpenDevice {
                physical: 0,
                security: SecurityEnvelope {
                    security_context: 7,
                    tenant: 11,
                },
                backend: 13,
                last_refusal: tenta_device::plugin::refusal::DeviceRefusalRecord::new(),
            },
        );
        DeviceHandle::new(raw, state.generation)
    }

    fn installation() -> SourceOperationContext {
        SourceOperationContext {
            struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
            revision: 1,
            reserved: 0,
            endpoint_id: 23,
            parent_incarnation: 29,
            row_id: 0,
            row_incarnation: 0,
            transport_incarnation: 19,
            operation_nonce: 0,
        }
    }

    #[test]
    fn native_installation_retains_exact_nonowning_borrow_until_its_device_closes() {
        fn require_send<T: Send>() {}
        require_send::<AmdBackend>();
        let mut state = AmdBackend::isolated();
        state.generation = 19;
        let device = original_device(&mut state, 17);
        let unrelated = original_device(&mut state, 31);
        let gate = std::sync::Arc::new(AtomicUsize::new(0));
        let endpoint = SourceParentEndpoint {
            struct_size: std::mem::size_of::<SourceParentEndpoint>(),
            revision: 1,
            reserved: 0,
            context: std::sync::Arc::as_ptr(&gate).cast_mut().cast(),
            callback: Some(unexpected_install_callback),
        };
        let context = installation();
        state
            .install_source_parent(device, &endpoint, &context)
            .expect("borrowed installation");
        let original = state
            .source_registrations
            .iter()
            .flatten()
            .next()
            .expect("retained record");
        assert_eq!(original.device, device);
        assert_eq!(original.context.load(Ordering::Acquire), endpoint.context);
        assert_eq!(original.installation, context);
        assert!(std::ptr::fn_addr_eq(
            original.callback.expect("actual callback"),
            endpoint.callback.expect("supplied callback")
        ));
        assert!(original.native_borrow);
        assert!(original.first_cause.is_none());
        assert_eq!(std::sync::Arc::strong_count(&gate), 1);
        assert_eq!(CALLBACK_ENTRIES.load(Ordering::Acquire), 0);
        let phase = state.lifecycle.phase();
        assert!(matches!(
            state.release_devices(),
            Err(AmdPluginRefusal::StillHeld(AmdHandleKind::Device))
        ));
        assert_eq!(state.lifecycle.phase(), phase);
        assert!(state.devices.contains_key(&device.0.raw));
        assert!(state.devices.contains_key(&unrelated.0.raw));
        assert!(
            state.source_registrations[0]
                .as_ref()
                .unwrap()
                .native_borrow
        );
        state
            .close_device(unrelated)
            .expect("unrelated device closes");
        assert!(
            state
                .install_source_parent(device, &endpoint, &context)
                .is_err()
        );
        assert_eq!(state.source_registrations.iter().flatten().count(), 1);
        // Closing the installed device retires exactly its native borrow, without a callback.
        state
            .close_device(device)
            .expect("the installed device closes");
        assert!(!state.devices.contains_key(&device.0.raw));
        assert_eq!(state.source_registrations.iter().flatten().count(), 0);
        assert_eq!(std::sync::Arc::strong_count(&gate), 1);
        assert_eq!(CALLBACK_ENTRIES.load(Ordering::Acquire), 0);
    }

    #[test]
    fn malformed_native_installation_retains_actual_cause_without_claiming_native_borrow() {
        let mut state = AmdBackend::isolated();
        state.generation = 19;
        let device = original_device(&mut state, 17);
        let endpoint = SourceParentEndpoint {
            struct_size: std::mem::size_of::<SourceParentEndpoint>(),
            revision: 1,
            reserved: 0,
            context: std::ptr::null_mut(),
            callback: None,
        };
        assert!(
            state
                .install_source_parent(device, &endpoint, &installation())
                .is_err()
        );
        let original = state
            .source_registrations
            .iter()
            .flatten()
            .next()
            .expect("retained failed record");
        assert!(!original.native_borrow);
        assert!(matches!(
            original.first_cause.as_ref(),
            Some(
                tenta_device::plugin::error::PluginRefusal::MalformedBuffer {
                    function: GroupFunction::InstallSourceParent
                }
            )
        ));
        let cause = std::ptr::from_ref(original.first_cause.as_ref().expect("first raw cause"));
        assert!(
            state
                .install_source_parent(device, &endpoint, &installation())
                .is_err()
        );
        let original = state
            .source_registrations
            .iter()
            .flatten()
            .next()
            .expect("same failed record");
        assert_eq!(
            cause,
            std::ptr::from_ref(original.first_cause.as_ref().expect("same raw cause"))
        );
        state
            .close_device(device)
            .expect("no native borrow was entered");
        // The refused record is retired with the device it named.
        assert!(state.source_registrations[0].is_none());
    }
}

#[cfg(test)]
mod drafter_attach_tests {
    /// **A refused `attach_drafter` has no effect** (ABI 20; TF-P02-021 review M3): every check —
    /// the drafter's generation fence, its workspace record, the security contexts and whether it
    /// can attach now (a drafter lent elsewhere or a target with live seats is `BUSY`) — stands
    /// before the one place the target's current drafter is given back. The behaviour needs two
    /// models resident on the card; this pins the order of the code that carries it.
    ///
    /// **Mutation caught:** moving `return_drafter` above any of the checks, or dropping the
    /// `admit_drafter` question.
    #[test]
    fn every_attach_check_stands_before_the_current_drafter_is_given_back() {
        let source = include_str!("executor.rs");
        let body = source
            .split_once("    pub fn attach_drafter(")
            .expect("the attach word")
            .1
            .split_once("\n    }\n")
            .expect("its body ends")
            .0;
        let given_back = body
            .find("self.return_drafter(model_raw);")
            .expect("the current drafter is given back in one place");
        for check in [
            "self.fence(drafter.model.generation())?",
            "AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable)",
            "AmdPluginRefusal::CrossContext",
            ".admit_drafter(loaded)?",
        ] {
            let at = body.find(check).unwrap_or_else(|| panic!("checks {check}"));
            assert!(
                at < given_back,
                "{check} stands after the drafter is given back"
            );
        }
        assert_eq!(body.matches("detach_drafter").count(), 0);
    }
}

#[cfg(test)]
mod settle_beside_tests {
    use super::models_beside;

    /// **Only the other models of the asking model's cards are settled** (the committed queue of
    /// 2026-11-20): a model on another card, and the asking model itself, are left alone; a model of
    /// a group that shares one card of the asking model's is settled.
    ///
    /// **Mutation.** Drop the card test, or keep the asking model: this fails.
    #[test]
    fn only_the_other_models_of_the_asking_models_cards_are_settled() {
        let models = [
            (1, vec![7]),    // the asking model, card 7
            (2, vec![7]),    // beside it on card 7
            (3, vec![9]),    // another card
            (4, vec![9, 7]), // a group over cards 9 and 7
            (5, Vec::new()), // a model with no mixed card
        ];
        assert_eq!(models_beside(1, &[7], models.clone()), vec![2, 4]);
        assert_eq!(models_beside(3, &[9], models.clone()), vec![4]);
        assert!(models_beside(2, &[11], models).is_empty());
    }

    /// The body of the word `signature` names, its last line excluded, in this file's source.
    fn body(signature: &str) -> &'static str {
        include_str!("executor.rs")
            .split_once(signature)
            .unwrap_or_else(|| panic!("`{signature}` is not in this file"))
            .1
            .split_once("\n    }\n")
            .expect("its body ends")
            .0
    }

    /// **A promise that came back short beside a parked piece credits it and asks once more** (the
    /// two-model cell of 2026-11-26): `reserve_seat` asks the model, and only where the answer is a
    /// shortfall and a card of the model holds a parked piece it settles the models beside, credits
    /// the card's parked pieces and, where bytes were credited, asks the model again; and a dense
    /// card's parked piece counts and is credited as a mixed card's is; a try that credited
    /// nothing is not made again while the same pieces stand. Structure only: the
    /// behaviour is the served cell's (`evidence/TF-P02-104/amd-several-models-store-20261126.md`).
    ///
    /// **Mutations (run).** The second ask taken out; a dense card answering `false` to
    /// `card_parked`: each fails here.
    #[test]
    fn a_short_promise_credits_the_cards_parked_pieces_and_asks_again() {
        let flat = |text: &str| text.split_whitespace().collect::<Vec<_>>().join(" ");
        let reserve = flat(body("    pub fn reserve_seat("));
        let ask = "reserve_seat_beside(";
        let order = [
            "let mut shortfall = self.resident_model(raw)? .reserve_seat_beside(slot, positions, seat.waiting)?;",
            "if shortfall.is_some() && positions != 0 && self.observed_model(raw)?.card_parked() {",
            "if self.promise_credit_dry.get(&raw) != Some(&parked) {",
            "self.settle_beside(raw, \"reserve_seat\");",
            "let credited = self.observed_model(raw)?.credit_card_parked();",
            "if credited > 0 {",
            "shortfall = self.resident_model(raw)?.reserve_seat_beside( slot, positions, seat.waiting, )?;",
            "self.promise_credit_dry.insert(raw, left);",
        ];
        let mut from = 0;
        for step in order {
            let at = reserve[from..]
                .find(step)
                .unwrap_or_else(|| panic!("`{step}` is not in the promise's word, in order"));
            from += at + step.len();
        }
        assert_eq!(
            reserve.matches(ask).count(),
            2,
            "asked once, and once more after a credit"
        );
        let resident = flat(include_str!("resident.rs"));
        assert!(
            resident.contains(
                "pub(crate) fn card_parked(&self) -> bool { self.cards().any(|engine| match engine { \
                 ResidentEngine::Mixed(engine) => engine.card_parked(), ResidentEngine::Dense(engine) => \
                 engine.card_parked(),"
            ),
            "a dense card's parked piece is not read"
        );
        assert!(
            resident.contains(
                "ResidentEngine::Mixed(engine) => engine.credit_card_parked(), \
                 ResidentEngine::Dense(engine) => engine.credit_card_parked(),"
            ),
            "a dense card's parked piece is not credited"
        );
    }

    /// **Every word that names a model advances the other models of its cards** (ADR-0069 step 3,
    /// slice 3a-3b, the card-wide advance): `advance_beside` is asked at exactly two places, the
    /// first line of `observed_model` (so every word through it or `resident_model` advances them,
    /// a step left in flight standing) and `step_unlocked` once the stepped model is back under the
    /// lock, before the word answers; and what it asks of each model, `advance_left_work`, reads and
    /// feeds and waits for nothing (no `wait` in its body), while `settle_left_work` waits first and
    /// then asks the same.
    ///
    /// **Mutation.** Drop either call, move the step's call before the model is back, or make the
    /// advance wait: this fails.
    #[test]
    fn every_word_advances_the_models_beside_it() {
        let source = include_str!("executor.rs");
        let production = source
            .split_once(concat!("\n#[cfg(", "test)]\nmod settle_beside_tests"))
            .expect("this module")
            .0;
        assert_eq!(
            production.matches("advance_beside(raw);").count(),
            2,
            "advance_beside is asked at exactly two places"
        );
        let observed = body("    pub(super) fn observed_model(");
        assert!(
            observed.contains("{\n        self.advance_beside(raw);\n        self.models"),
            "{observed}"
        );
        assert!(body("    pub(super) fn resident_model(").contains("self.observed_model(raw)?"));
        let step = production
            .split_once("pub(crate) fn step_unlocked<T>(")
            .expect("step_unlocked")
            .1
            .split_once("\n}\n")
            .expect("its body ends")
            .0;
        let back = step
            .find("let (result, mut guard) = step_unlocked_as(")
            .expect("the step");
        let advanced = step
            .find("guard.advance_beside(raw);")
            .expect("the advance");
        let answered = step.rfind("(result, guard)").expect("the answer");
        assert!(back < advanced && advanced < answered, "{step}");
        let resident = include_str!("resident.rs");
        let advance = resident
            .split_once("    pub(crate) fn advance_left_work(&mut self) {")
            .expect("advance_left_work")
            .1
            .split_once("\n    }\n")
            .expect("its body ends")
            .0;
        assert!(!advance.contains("wait"), "{advance}");
        let settle = resident
            .split_once("    pub(crate) fn settle_left_work(&mut self) {")
            .expect("settle_left_work")
            .1
            .split_once("\n    }\n\n")
            .expect("its body ends")
            .0;
        let waited = settle.find("wait_left_work()").expect("the wait");
        let then = settle
            .find("self.advance_left_work();")
            .expect("the advance");
        assert!(waited < then, "{settle}");
    }

    /// **The other models are settled only where records given back still wait after the asking
    /// model's own credit, never on the ordinary seating road** (condition (ii) of the coordinator's
    /// ruling of 2026-11-20): `settle_beside` is called by `get_seat_supply`
    /// and `acquire_seat`, each call inside a branch its model's `records_waiting()` opened after
    /// that model's own supply credited, and an acquire only after it came back dry for a state
    /// record (`records_waiting()` counts a neighbour's parked pieces on the card too); and by
    /// `get_seat_capacity` (the placement read of 2026-11-20) only inside the braces of the branch a
    /// card's parked piece (`card_parked()`) opened, so a report with nothing parked waits nothing;
    /// and by `reserve_seat` (the two-model cell of 2026-11-26) only where the promise came back
    /// short beside a parked piece (`a_short_promise_credits_the_cards_parked_pieces_and_asks_again`),
    /// so a granted promise and a shortfall with nothing parked wait nothing.
    ///
    /// **Mutation.** Call `settle_beside` before the supply's credit or outside the waiting branch,
    /// or from another word, or outside the placement read's parked branch: this fails.
    #[test]
    fn the_models_beside_are_settled_only_when_records_wait() {
        let source = include_str!("executor.rs");
        let production = source
            .split_once(concat!("\n#[cfg(", "test)]\nmod settle_beside_tests"))
            .expect("this module")
            .0;
        assert_eq!(
            production.matches("self.settle_beside(").count(),
            4,
            "settle_beside is asked by exactly four words"
        );
        let report = body("    pub fn get_seat_capacity(");
        let opens = "if self.observed_model(raw)?.card_parked() {";
        let parked = report.find(opens).expect("the parked branch") + opens.len();
        // the branch's own braces: the settle sits inside them, never after the branch closes
        let mut depth = 1_usize;
        let close = parked
            + report[parked..]
                .char_indices()
                .find(|&(_, c)| {
                    match c {
                        '{' => depth += 1,
                        '}' => depth -= 1,
                        _ => {}
                    }
                    depth == 0
                })
                .expect("the branch closes")
                .0;
        let settled = report
            .find("self.settle_beside(raw, \"get_seat_capacity\")")
            .expect("the settle");
        let read = report.find("model.seat_capacity(slot)").expect("the read");
        assert!(
            parked < settled && settled < close && close < read,
            "{report}"
        );
        let supply = body("    pub fn get_seat_supply(");
        let credited = supply.find(".seat_supply()?").expect("the own credit");
        let waiting = supply
            .find(".records_waiting()")
            .expect("the waiting branch");
        let settled = supply
            .find("self.settle_beside(raw, \"get_seat_supply\")")
            .expect("the settle");
        assert!(credited < waiting && waiting < settled, "{supply}");
        let acquire = body("    pub fn acquire_seat(");
        let first = acquire.find(".acquire_seat()?").expect("the first acquire");
        let dry = acquire
            .find("answer.seat == no_seat && matches!(record, Some(AmdPluginRefusal::RecordsShort")
            .expect("the dry state record");
        let credited = acquire
            .find("model.seat_supply().is_ok()")
            .expect("the own credit");
        let waiting = acquire
            .find("model.records_waiting()")
            .expect("the waiting test");
        let settled = acquire
            .find("self.settle_beside(raw, \"acquire_seat\")")
            .expect("the settle");
        assert!(
            first < dry && dry < credited && credited < waiting && waiting < settled,
            "{acquire}"
        );
    }
}

/// Exercise the real consumed load handle and workspace publication around a
/// card-free fixture whose seal reaches a failing second rank.
#[cfg(test)]
pub(super) fn rejected_seal_for_a_test(
    session: PendingLoad,
    policy: WorkspacePolicyRepr,
) -> AmdPluginRefusal {
    use tenta_device::plugin::repr::SourceOperationContext;
    let mut state = AmdBackend::isolated();
    state.generation = session.incarnation;
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: session.security,
        device_incarnation: session.incarnation,
        source_operation: SourceOperationContext {
            struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
            revision: 1,
            reserved: 0,
            endpoint_id: 23,
            parent_incarnation: 29,
            row_id: 1,
            row_incarnation: 1,
            transport_incarnation: 19,
            operation_nonce: 1,
        },
    };
    let load = ModelLoadHandle::new(2, state.generation);
    let workspace = WorkspaceHandle::new(session.workspace, state.generation);
    state.workspaces.insert(
        session.workspace,
        WorkspaceRecord {
            device: session.device,
            security: session.security,
            model: None,
            policy,
            released: false,
        },
    );
    state.loads.insert(load.0.raw, session);
    let refusal = state
        .seal_model(load, workspace, &context)
        .expect_err("second rank refused");
    assert!(state.loads.is_empty());
    assert!(state.models.is_empty());
    assert_eq!(state.workspaces[&workspace.0.raw].model, None);
    assert!(matches!(
        state.seal_model(load, workspace, &context),
        Err(AmdPluginRefusal::UnknownHandle(AmdHandleKind::Executable))
    ));
    refusal
}
