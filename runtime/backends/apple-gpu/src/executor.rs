// =============================================================================
// File: executor.rs
// Description: The plugin's state: the backend, its opened Metal devices, their buffers, queues
//              and events, and the rules each is refused by. No pointers here — that is `plugin.rs`.
// Example: executor::backend().alloc(device, 1 << 20)?
// =============================================================================

//! A C plugin's context lives behind its own handles and its functions capture nothing, so the
//! state is one process-global behind a mutex. Two rules run through all of it, as on the CPU
//! backend: a handle is resolved against the live generation before it is used, and the security
//! envelope a device was opened under is compared on every submission that carries one.
//!
//! **What a device is here.** `open_device` opens the system default Metal device, refuses it
//! unless its `registryID` is the physical device asked for, and keeps it with its own command
//! queue for as long as the handle lives. Its facts — read from it, never from a constant — are
//! what `get_capabilities` reports and what `alloc` and the placement report enforce.

use crate::capability::{self, DeviceFacts};
use crate::model_load::{self, ModelLoad, SealedModel};
use crate::placement::{self, MetalPlacementFigures};
use crate::platform::{self, PlatformBuffer, PlatformDevice, PlatformEngine};
use crate::refusal::{AppleHandleKind, AppleIdentityDefect, AppleRefusal, AppleResult};
use crate::tiers;
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, OnceLock};
pub use tenta_device::plugin::api::CoreCompletionCallback;
use tenta_device::plugin::api::{
    BackendCreateInfo, BindInfoRepr, CapabilityBlobRepr, DeviceEntryRepr, ExecuteResultRepr,
    HealthRepr,
};
use tenta_device::plugin::conformance::precondition_digest;
use tenta_device::plugin::error::ActiveResource;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::hosting::ExecutionBuffers;
use tenta_device::plugin::lifecycle::{BackendLifecycle, LifecyclePhase};
use tenta_device::plugin::repr::{
    ArtifactRepr, BackendHandle, BackendSubmitIdentity, ContentHashRepr, DeviceHandle, EventHandle,
    ExecutableHandle, ExecutionBufferRepr, ModelArtifactLoadCapabilityRepr, ModelHandle,
    ModelLoadContextRepr, ModelLoadHandle, ModelLoadWorkspacePairRepr, ModelSnapshotRepr,
    PlacementCapabilitiesRepr, ProfileRefRepr, QueueHandle, STEP_PAYLOAD_HEADER_BYTES,
    STEP_PAYLOAD_MAGIC, STEP_PAYLOAD_SEAT_HEADER_BYTES, STEP_PAYLOAD_SEAT_MAGIC,
    STEP_PAYLOAD_SEAT_OFFSET, STEP_PAYLOAD_SEAT_RESERVED_OFFSET, SeatContextRepr, SecurityEnvelope,
    SourceOperationContext, SourceParentEndpoint, StateRepresentationRequirementRepr,
    WorkspaceCapacityRepr, WorkspaceHandle, WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;

mod async_words;
pub(crate) use async_words::APPLE_TICKET_LIMITS;
mod chained_words;
pub(crate) use chained_words::waits_behind_a_round;
pub(crate) mod encode_words;
pub(crate) use async_words::{collect_step, poll_step};
pub(crate) mod graph_words;
mod park_words;
mod patch_words;
mod resident_table;
mod seat_image_words;
mod seat_words;
pub(crate) use seat_words::PlannedChunk;
mod share_words;
mod snapshot_words;
pub(crate) mod speech_words;
mod tower_words;
pub(crate) mod transfer_async_words;
mod transfer_words;
pub(crate) mod voice_words;
use resident_table::{RESIDENT_CONTROL_SLOTS, ResidentTable};

/// The adapter path this backend is reached through.
pub const APPLE_ADAPTER_PATH_KIND: &[u8] = b"apple-metal";
/// The version of that adapter path.
pub const APPLE_ADAPTER_PATH_VERSION: u32 = 1;

/// The identity of one submission, owned: the fields `BackendSubmitIdentity::same_submission`
/// compares, as data a map can hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct AppleSubmissionKey {
    submission_intent: u64,
    snapshot_digest: [u8; 32],
    snapshot_schema: [u8; 32],
    snapshot_schema_version: u32,
    snapshot_schema_len: u32,
    operation_kind: u32,
    sequence: u32,
    incarnation: u64,
    recovery_domain: u64,
    portable_digest: [u8; 32],
    portable_schema: [u8; 32],
    portable_schema_version: u32,
    portable_schema_len: u32,
    security_context: u64,
    tenant: u64,
}

impl AppleSubmissionKey {
    /// The key of one identity.
    #[must_use]
    pub(crate) fn of(identity: &BackendSubmitIdentity) -> Self {
        Self {
            submission_intent: identity.submission_intent,
            snapshot_digest: identity.snapshot_hash.digest,
            snapshot_schema: identity.snapshot_hash.schema_name,
            snapshot_schema_version: identity.snapshot_hash.schema_version,
            snapshot_schema_len: identity.snapshot_hash.schema_name_len,
            operation_kind: identity.attempt.operation_kind,
            sequence: identity.attempt.sequence,
            incarnation: identity.attempt.incarnation,
            recovery_domain: identity.attempt.recovery_domain,
            portable_digest: identity.attempt.portable_identity.digest,
            portable_schema: identity.attempt.portable_identity.schema_name,
            portable_schema_version: identity.attempt.portable_identity.schema_version,
            portable_schema_len: identity.attempt.portable_identity.schema_name_len,
            security_context: identity.security.security_context,
            tenant: identity.security.tenant,
        }
    }
}

struct DeviceRecord {
    backend: u64,
    security: SecurityEnvelope,
    facts: DeviceFacts,
    device: PlatformDevice,
    /// What the device had free when it was opened, before this backend allocated anything on it:
    /// the placement ledger's `card_before`, as the AMD backend reads its card's.
    opened_with: u64,
}

struct AllocationRecord {
    device: u64,
    buffer: PlatformBuffer,
}

struct QueueRecord {
    device: u64,
}

/// One workspace handed out by `begin_model_load` (ABI group 13).
struct WorkspaceRecord {
    device: u64,
    security: SecurityEnvelope,
    /// The raw handle of the model sealed into it, once one is.
    model: Option<u64>,
    policy: WorkspacePolicyRepr,
    released: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LoadState {
    Loading,
    Poisoned,
    Aborted,
    Sealed { model: u64, released: bool },
}

struct LoadAck {
    device: u64,
    workspace: u64,
    context: ModelLoadContextRepr,
    state: LoadState,
}

/// The source parent a host installed on one device (ABI 16): the installation context it was
/// installed under, and whether the endpoint was admitted. The endpoint itself is not kept: this
/// backend never calls back into the parent, it only holds `get_model_load_capability` to the
/// installation, as the AMD backend does.
struct SourceRegistration {
    installation: SourceOperationContext,
    admitted: bool,
}

/// One executable region (ABI group 4). The region is the model's own step: it is compiled from
/// no artifact, as on the AMD backend (PM answer Q4, 2026-10-06), and what it runs is decided at
/// `execute` by the one model resident on its device.
#[derive(Clone, Debug)]
struct ExecutableRecord {
    device: u64,
    artifact_hash: ContentHashRepr,
    constraint: Option<ProfileRefRepr>,
    /// The windows `bind` admitted: a batched decode writes its rows into the writable one.
    allocations: Vec<ExecutionBufferRepr>,
    rebind_candidate: bool,
    invalidated: bool,
    /// The event and bytes each submission was answered with, until its event is waited on: a
    /// repeat gets the same answer and runs nothing.
    executed: BTreeMap<AppleSubmissionKey, (u64, u64)>,
    /// The highest submission intent whose execution was waited on, per `(incarnation, recovery
    /// domain)`: one word per attempt domain, not one per step. A repeat at or below it with no
    /// live record is refused, never run again (ADR-0018, ADR-0036).
    observed: BTreeMap<(u64, u64), u64>,
}

impl ExecutableRecord {
    fn already_observed(&self, key: &AppleSubmissionKey) -> bool {
        self.observed
            .get(&(key.incarnation, key.recovery_domain))
            .is_some_and(|&highest| key.submission_intent <= highest)
    }

    /// Drops the replay record of `key`, whose event was waited on, and raises the watermark.
    fn observe(&mut self, key: AppleSubmissionKey) {
        self.executed.remove(&key);
        let highest = self
            .observed
            .entry((key.incarnation, key.recovery_domain))
            .or_insert(key.submission_intent);
        *highest = (*highest).max(key.submission_intent);
    }
}

/// The engine cut for one sealed model, with the window and the prompt pass its workspace
/// policy named.
struct EngineRecord {
    engine: PlatformEngine,
    /// Positions a step may reach: the policy's selected context.
    window: u64,
    /// The longest prompt pass, from the policy's prefill chunk.
    chunk: usize,
    /// **The prefix handles this model's seats published** (ABI 26 group 28, ADR-0052), by the
    /// host's number: each holds one reference on its blocks until the host drops it.
    shares: BTreeMap<u64, share_words::SharedPrefix>,
    /// **The host bytes this model's snapshot store may hold** (ABI 27 group 29, ADR-0053): zero
    /// until the host sets it, so a seat that folds a recurrence publishes nothing.
    snapshot_budget: u64,
    /// **The transfer image being read out and the one being received** (ABI 28 group 30,
    /// ADR-0054): at most one of each per model.
    transfer: transfer_words::TransferState,
    /// **The seats and prefixes parked in host memory** (group 16, ADR-0055).
    parked: park_words::ParkedStore,
    /// **The group 44 moves** (ABI 54, ADR-0069 step 3): the shared book, the card's one job table and the
    /// registered host regions.
    moves: transfer_async_words::AsyncMoves,
    /// **The chained greedy rounds on the device** (ABI 44 group 41, `executor::chained_words`): the shared book of
    /// the model's live rounds, the lane the next takes and the seats each holds.
    chained: chained_words::ModelChains,
}

/// **A record goes with its rounds drained first** (a release, an unload, the backend made anew): a round's command
/// buffers name the engine's buffers without holding them, so every round waiting for side rows is let go and every
/// round on the device completed before the engine's buffers are freed, whatever order the fields drop in.
impl Drop for EngineRecord {
    fn drop(&mut self) {
        self.chained.cancel_and_drain(&mut self.engine);
    }
}

/// **Every event this backend has handed out, held so that serving does not grow it** (ADR-0036;
/// TF-P02-077 review M-2). Every event is complete when it is made. A submission's event is
/// *outstanding* — its request, and the state read leases it pinned, held — until it is waited on;
/// every other event (a copy's, an execute's) is retired when it is made. A retired event is held
/// as part of a run of consecutive raw handles, not as a record: handles are monotonic and never
/// reused, so a step's consecutive events extend one run instead of adding records. The AMD
/// backend's ledger, the same rule.
#[derive(Debug, Default)]
struct EventLedger {
    /// Outstanding submissions: raw handle → the leases its request pinned.
    outstanding: BTreeMap<u64, usize>,
    /// Every other event, as runs `start → end` (both inclusive) of consecutive raw handles.
    retired: BTreeMap<u64, u64>,
}

impl EventLedger {
    /// Records `raw` as retired, extending or joining the runs beside it.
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
        self.outstanding.contains_key(&raw) || self.is_retired(raw)
    }

    /// Entries held: outstanding events plus retired runs.
    fn entries(&self) -> usize {
        self.outstanding.len() + self.retired.len()
    }
}

/// Everything this plugin owns.
pub struct AppleBackend {
    generation: u64,
    next_raw: u64,
    lifecycle: BackendLifecycle,
    backends: BTreeMap<u64, BackendHandle>,
    devices: BTreeMap<u64, DeviceRecord>,
    physical_baseline: Option<(u64, u64)>,
    /// The resident control tables' charge, a promise of the device's ledger while the tables stand.
    control_promise: Option<platform::PlatformPromise>,
    allocations: BTreeMap<u64, AllocationRecord>,
    queues: BTreeMap<u64, QueueRecord>,
    events: EventLedger,
    submissions: BTreeMap<AppleSubmissionKey, u64>,
    callback: Option<CoreCompletionCallback>,
    callback_context: u64,
    delivered: Vec<AppleSubmissionKey>,
    pending: Option<(CoreCompletionCallback, u32)>,
    last_callback_status: Option<Status>,
    outstanding_device_lists: BTreeMap<u64, usize>,
    loads: ResidentTable<ModelLoad<PlatformBuffer>>,
    load_acks: ResidentTable<LoadAck>,
    models: ResidentTable<SealedModel<PlatformBuffer>>,
    workspaces: ResidentTable<WorkspaceRecord>,
    /// Keyed by the raw device handle.
    sources: BTreeMap<u64, SourceRegistration>,
    executables: BTreeMap<u64, ExecutableRecord>,
    /// Execute events not yet waited on: event → (executable, its submission key).
    live_executions: BTreeMap<u64, (u64, AppleSubmissionKey)>,
    /// Keyed by the raw model handle: the engine each sealed model runs on.
    engines: ResidentTable<EngineRecord>,
    /// **Which `(model, workspace)` an executable's steps are for** (group 15's `bind_model`), by
    /// the raw executable handle. A bound executable steps a seat its `TFS2` payload names; an
    /// unbound one steps the one resident model's first seat (`TFS1`, Stage 1's rule).
    model_bindings: ResidentTable<(u64, u64)>,
    /// **Sealed drafter images** (the model's own MTP head), by raw model handle: each owns its
    /// arena; it is not a resident model and has no engine.
    drafters: BTreeMap<u64, model_load::SealedDrafter<PlatformBuffer>>,
    /// **Which drafter each target model has lent**: target raw model handle → drafter raw model
    /// handle. A linked drafter is pinned.
    drafter_links: BTreeMap<u64, u64>,
    /// **Which vision tower each text model reads image rows from** (ABI 38 group 36): text raw
    /// model handle → tower raw model handle. A linked tower is pinned.
    tower_links: BTreeMap<u64, u64>,
    /// **The tensor-graph loads** (ABI 18 group 21, ADR-0045).
    graphs: crate::graph_host::MetalGraphState,
    /// **Whether a chained round may be on the device** (ABI 44 group 41): every word but the group's own and
    /// `poll_step` completes them first ([`backend`]).
    chains_live: bool,
}

impl AppleBackend {
    fn new() -> Self {
        Self {
            generation: 0,
            next_raw: 1,
            lifecycle: BackendLifecycle::active(),
            backends: BTreeMap::new(),
            devices: BTreeMap::new(),
            physical_baseline: None,
            control_promise: None,
            allocations: BTreeMap::new(),
            queues: BTreeMap::new(),
            events: EventLedger::default(),
            submissions: BTreeMap::new(),
            callback: None,
            callback_context: 0,
            delivered: Vec::new(),
            pending: None,
            last_callback_status: None,
            outstanding_device_lists: BTreeMap::new(),
            loads: ResidentTable::new(),
            load_acks: ResidentTable::new(),
            models: ResidentTable::new(),
            workspaces: ResidentTable::new(),
            sources: BTreeMap::new(),
            executables: BTreeMap::new(),
            live_executions: BTreeMap::new(),
            engines: ResidentTable::new(),
            model_bindings: ResidentTable::new(),
            drafters: BTreeMap::new(),
            drafter_links: BTreeMap::new(),
            tower_links: BTreeMap::new(),
            graphs: crate::graph_host::MetalGraphState::default(),
            chains_live: false,
        }
    }

    /// Drops every load, model and workspace: their arenas zero and release themselves.
    fn release_models(&mut self) {
        self.loads.clear();
        self.load_acks.clear();
        self.engines.clear();
        self.model_bindings.clear();
        self.executables.clear();
        self.live_executions.clear();
        self.models.clear();
        self.workspaces.clear();
        self.sources.clear();
        self.physical_baseline = None;
        self.control_promise = None;
    }

    fn resident_controls(&mut self, device: u64) -> AppleResult<()> {
        if self.load_acks.allocated_bytes() != 0 {
            return Ok(());
        }
        let record = self
            .devices
            .get(&device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
        let page =
            platform::page_bytes().ok_or(AppleRefusal::PlacementUnanswered("no page size"))?;
        let charge = planned_control_charge(page)?;
        // **The tables are host memory the device's own counter never shows**: their charge is a promise of the
        // device's fixed class that is never mapped (ADR-0069 step 2a), held to the device's room here (the working
        // set's free bytes and what the kernel reclaims without compressing, ADR-0039 amendment of 2026-10-09) and
        // off the room every later admission is held to for as long as the tables stand.
        let promise = record.device.promise_fixed(charge).map_err(|room| {
            record.device.named(AppleRefusal::OutOfDeviceMemory {
                charged: charge,
                free: room,
            })
        })?;
        let prepared = (|| {
            self.loads.prepare()?;
            self.load_acks.prepare()?;
            self.models.prepare()?;
            self.workspaces.prepare()?;
            self.engines.prepare()?;
            self.model_bindings.prepare()
        })();
        if prepared.is_err() {
            self.loads.clear();
            self.load_acks.clear();
            self.models.clear();
            self.workspaces.clear();
            self.engines.clear();
            self.model_bindings.clear();
        } else {
            self.control_promise = Some(promise);
        }
        prepared
    }

    fn control_charge(&self, page: u64) -> u64 {
        self.resident_control_backings()
            .into_iter()
            .map(|bytes| placement::charged(bytes as u64, page))
            .sum()
    }

    fn load_ack(
        &self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        function: GroupFunction,
    ) -> AppleResult<&LoadAck> {
        self.admit_context(context, function)?;
        self.fence(load.generation())?;
        let ack = self
            .load_acks
            .get(&load.0.raw)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        Self::same_envelope(ack.context.security, context)?;
        if ack.context.device_incarnation != context.device_incarnation {
            return Err(AppleRefusal::StaleGeneration {
                expected: ack.context.device_incarnation,
                observed: context.device_incarnation,
            });
        }
        Self::same_source(&ack.context.source_operation, &context.source_operation)?;
        Ok(ack)
    }

    fn same_source(
        owner: &SourceOperationContext,
        observed: &SourceOperationContext,
    ) -> AppleResult<()> {
        if (
            owner.endpoint_id,
            owner.parent_incarnation,
            owner.row_id,
            owner.row_incarnation,
            owner.transport_incarnation,
        ) != (
            observed.endpoint_id,
            observed.parent_incarnation,
            observed.row_id,
            observed.row_incarnation,
            observed.transport_incarnation,
        ) {
            return Err(AppleRefusal::ModelManifest(
                "the model owner belongs to a different original source affiliation".to_owned(),
            ));
        }
        Ok(())
    }

    fn workspace_owner(
        &self,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
        function: GroupFunction,
    ) -> AppleResult<()> {
        let load = self
            .load_acks
            .iter()
            .find(|(_, ack)| ack.workspace == workspace.0.raw)
            .map(|(load, _)| *load)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        self.load_ack(
            ModelLoadHandle::new(load, workspace.generation()),
            context,
            function,
        )?;
        Ok(())
    }

    fn raw(&mut self) -> (u64, u64) {
        let raw = self.next_raw;
        self.next_raw = self.next_raw.saturating_add(1);
        (raw, self.generation)
    }

    /// Whether this phase serves a call of this function's kind, by the ABI's own classification.
    pub(crate) fn admit_call(&self, function: GroupFunction) -> AppleResult<()> {
        if self.lifecycle.phase().admits(function.draining_admission()) {
            return Ok(());
        }
        Err(AppleRefusal::NotAcceptingWork(self.lifecycle.phase()))
    }

    fn admit(&mut self, kind: ActiveResource) -> AppleResult<()> {
        if !self.lifecycle.phase().accepts_work() {
            return Err(AppleRefusal::NotAcceptingWork(self.lifecycle.phase()));
        }
        self.lifecycle
            .admit(kind)
            .map_err(|_| AppleRefusal::NotAcceptingWork(self.lifecycle.phase()))
    }

    fn retire(&mut self, kind: ActiveResource) {
        // The counters are this backend's own; a mismatch is a defect of this file.
        let _ = self.lifecycle.retire(kind);
    }

    fn resolve<T>(
        handle_generation: u64,
        live: u64,
        kind: AppleHandleKind,
        found: Option<T>,
    ) -> AppleResult<T> {
        if handle_generation != live {
            return Err(AppleRefusal::StaleGeneration {
                expected: live,
                observed: handle_generation,
            });
        }
        found.ok_or(AppleRefusal::UnknownHandle(kind))
    }

    fn backend_raw(&self, backend: BackendHandle) -> AppleResult<u64> {
        let owner = self
            .backends
            .get(&backend.0.raw)
            .filter(|known| **known == backend)
            .map(|_| backend.0.raw);
        Self::resolve(
            backend.generation(),
            self.generation,
            AppleHandleKind::Backend,
            owner,
        )
    }

    // ---- lifecycle -----------------------------------------------------------------------------

    /// Where the backend is in its life.
    #[must_use]
    pub fn phase(&self) -> LifecyclePhase {
        self.lifecycle.phase()
    }

    /// Moves the backend to the phase the core named. `Active` is refused: there is no way back.
    pub fn set_lifecycle_phase(
        &mut self,
        backend: BackendHandle,
        phase: LifecyclePhase,
    ) -> AppleResult<()> {
        self.backend_raw(backend)?;
        if self.backends.len() > 1 {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Backend));
        }
        let out_of_order = |_| AppleRefusal::LifecycleOutOfOrder;
        match phase {
            LifecyclePhase::Draining => self.lifecycle.begin_draining().map_err(out_of_order),
            LifecyclePhase::Quiesced => {
                // The order first: a quiesce is reached from `Draining` only, whatever is held.
                if self.lifecycle.phase() != LifecyclePhase::Draining {
                    return Err(AppleRefusal::LifecycleOutOfOrder);
                }
                if let Some((held, _)) = self.lifecycle.held().first_held() {
                    return Err(AppleRefusal::StillHeldResource(held));
                }
                // a chained round (group 41) is a request the device runs until its collect, and one waiting for its
                // side rows holds the queue
                if self.chained_live() {
                    return Err(AppleRefusal::StillHeldResource(
                        tenta_device::plugin::error::ActiveResource::Request,
                    ));
                }
                // a graph call in flight (ABI 67) is a request the device still runs
                if self
                    .graphs
                    .loads
                    .values()
                    .any(|load| !load.tickets.is_empty())
                {
                    return Err(AppleRefusal::StillHeldResource(
                        tenta_device::plugin::error::ActiveResource::Request,
                    ));
                }
                self.lifecycle.quiesce().map_err(out_of_order)
            }
            LifecyclePhase::Released => {
                self.lifecycle.release_devices().map_err(out_of_order)?;
                // Dropping the records releases the Metal buffers, queues and devices.
                self.release_models();
                self.allocations.clear();
                self.queues.clear();
                self.devices.clear();
                Ok(())
            }
            LifecyclePhase::Detached => {
                if !self.outstanding_device_lists.is_empty() {
                    return Err(AppleRefusal::StillHeld(AppleHandleKind::Device));
                }
                self.lifecycle.detach().map_err(out_of_order)
            }
            // `Active`, and any phase a later ABI adds: this build cannot know what it would owe.
            _ => Err(AppleRefusal::LifecycleOutOfOrder),
        }
    }

    /// How many resources of one kind are still outstanding.
    #[must_use]
    pub fn held(&self, kind: ActiveResource) -> usize {
        self.lifecycle.held().count(kind)
    }

    // ---- core ----------------------------------------------------------------------------------

    /// Creates a backend front in the live incarnation; another generation is refused while a front lives.
    pub fn create(&mut self, info: &BackendCreateInfo) -> AppleResult<BackendHandle> {
        self.admit_call(GroupFunction::Create)?;
        if !self.backends.is_empty() && u64::from(info.generation) != self.generation {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Backend));
        }
        if info.struct_size != std::mem::size_of::<BackendCreateInfo>() {
            return Err(AppleRefusal::MalformedStruct("BackendCreateInfo"));
        }
        if info.abi_version != tenta_device::plugin::version::PLUGIN_ABI_VERSION {
            return Err(AppleRefusal::MalformedStruct(
                "BackendCreateInfo.abi_version",
            ));
        }
        if info.security.security_context == 0 || info.security.tenant == 0 {
            return Err(AppleRefusal::Identity(AppleIdentityDefect::SecurityContext));
        }
        self.generation = u64::from(info.generation);
        let (raw, generation) = self.raw();
        let handle = BackendHandle::new(raw, generation);
        self.backends.insert(raw, handle);
        Ok(handle)
    }

    /// Destroys a backend front after its own devices and lent device lists have been returned.
    pub fn destroy(&mut self, backend: BackendHandle) -> AppleResult<()> {
        let raw = self.backend_raw(backend)?;
        if self
            .outstanding_device_lists
            .get(&raw)
            .copied()
            .unwrap_or(0)
            > 0
            || self.devices.values().any(|device| device.backend == raw)
        {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Device));
        }
        self.backends.remove(&raw);
        if self.backends.is_empty() {
            self.release_models();
            self.allocations.clear();
            self.queues.clear();
            self.events = EventLedger::default();
        }
        Ok(())
    }

    /// The devices this backend has, as a buffer the plugin owns until `free_device_list`. With no
    /// device there is no list to lend — the boundary does not carry an empty one — so the probe is
    /// refused by name.
    pub fn probe(&mut self, backend: BackendHandle) -> AppleResult<&[DeviceEntryRepr]> {
        self.backend_raw(backend)?;
        let list = probe_list();
        if list.is_empty() {
            return Err(AppleRefusal::Device(crate::error::MetalError::NoDevice));
        }
        let lent = self
            .outstanding_device_lists
            .entry(backend.0.raw)
            .or_insert(0);
        *lent = lent.saturating_add(1);
        Ok(list)
    }

    /// The caller is done with a device list. One give-back per lent list: a give-back with
    /// nothing lent is refused, never counted below zero.
    pub fn free_device_list(&mut self, backend: BackendHandle) -> AppleResult<()> {
        self.backend_raw(backend)?;
        let lent = self
            .outstanding_device_lists
            .get_mut(&backend.0.raw)
            .ok_or(AppleRefusal::MalformedStruct("a device list nobody lent"))?;
        *lent = lent
            .checked_sub(1)
            .ok_or(AppleRefusal::MalformedStruct("a device list nobody lent"))?;
        if *lent == 0 {
            self.outstanding_device_lists.remove(&backend.0.raw);
        }
        Ok(())
    }

    /// Opens the Metal device whose `registryID` is `physical`, under one security envelope.
    pub fn open_device(
        &mut self,
        backend: BackendHandle,
        physical: u64,
        security: SecurityEnvelope,
    ) -> AppleResult<DeviceHandle> {
        self.admit_call(GroupFunction::OpenDevice)?;
        self.backend_raw(backend)?;
        if security.security_context == 0 || security.tenant == 0 {
            return Err(AppleRefusal::Identity(AppleIdentityDefect::SecurityContext));
        }
        Self::admit_single_context(
            self.devices.values().map(|record| record.security),
            security,
        )?;
        let device = PlatformDevice::open_default()?;
        let facts = device.facts();
        if facts.registry_id != physical {
            return Err(AppleRefusal::UnknownHandle(AppleHandleKind::Device));
        }
        let (raw, generation) = self.raw();
        let mut record = DeviceRecord {
            backend: backend.0.raw,
            security,
            facts,
            device,
            opened_with: 0,
        };
        // A device whose free figure cannot be read opens all the same: the ledger then says the
        // device had nothing free, and its derived figures follow from that.
        let observed =
            placement::report(&self.figures(&record)).map_or(0, |report| report.device_free);
        match self.physical_baseline {
            Some((registry, before)) if registry == facts.registry_id => {
                record.opened_with = before;
            }
            Some(_) => {
                return Err(AppleRefusal::NotComputed(
                    "this backend incarnation already owns another physical-card baseline"
                        .to_owned(),
                ));
            }
            None => {
                self.physical_baseline = Some((facts.registry_id, observed));
                record.opened_with = observed;
            }
        }
        self.devices.insert(raw, record);
        // a device that opens has refused nothing yet: its own record is `NONE` (group 39)
        crate::reason::opened(raw);
        Ok(DeviceHandle::new(raw, generation))
    }

    /// Closes a device, refusing while a queue, a buffer or the callback of it is still held.
    pub fn close_device(&mut self, device: DeviceHandle) -> AppleResult<()> {
        let raw = self.device_raw(device)?;
        if self.queues.values().any(|queue| queue.device == raw) {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Queue));
        }
        if self.allocations.values().any(|record| record.device == raw) {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Allocation));
        }
        if self.executables.values().any(|record| record.device == raw) {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Executable));
        }
        // A poisoned acknowledgement holds nothing physical: its arena and staging were freed when
        // it was poisoned (ADR-0012). It answers replay and abort while the device is open, and the
        // device close retires it with the other terminal acknowledgements, so a host that keeps a
        // refused seal for replay can still close the device.
        if self.loads.values().any(|load| load.device == raw)
            || self
                .load_acks
                .values()
                .any(|ack| ack.device == raw && ack.state == LoadState::Loading)
            || self.models.values().any(|model| model.device == raw)
            || self
                .workspaces
                .values()
                .any(|record| record.device == raw && !record.released)
        {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        if self.graphs.device_holds_loads(raw) {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        if self.callback.is_some() {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Device));
        }
        self.devices.remove(&raw);
        self.sources.remove(&raw);
        self.workspaces.retain(|_, record| record.device != raw);
        self.load_acks.retain(|_, record| record.device != raw);
        // a closed device keeps no record, and its slot is free for the next (group 39)
        crate::reason::closed(raw);
        Ok(())
    }

    /// The descriptor of one opened device.
    pub fn descriptor(&self, device: DeviceHandle) -> AppleResult<DeviceEntryRepr> {
        let physical = self.record(device)?.facts.registry_id;
        probe_list()
            .iter()
            .find(|entry| entry.physical_device == physical)
            .copied()
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))
    }

    /// What this device declares, from its own facts.
    pub fn capabilities(&self, device: DeviceHandle) -> AppleResult<CapabilityBlobRepr> {
        let facts = self.record(device)?.facts;
        Ok(CapabilityBlobRepr::new(
            capability::declared_predicates(Some(&facts)).bits(),
            capability::apple_scopes(Some(&facts)).flags().bits(),
        ))
    }

    /// Whether the device is alive.
    pub fn health(&self, device: DeviceHandle) -> AppleResult<HealthRepr> {
        self.device_raw(device)?;
        Ok(HealthRepr {
            struct_size: std::mem::size_of::<HealthRepr>(),
            healthy: u32::from(self.lifecycle.phase().accepts_work()),
            incarnation: self.generation,
            reset_count: 0,
        })
    }

    /// What this backend was told to do to its own answers: nothing. No environment variable or
    /// probe changes what it computes.
    pub fn wrong_answer_declaration(
        &self,
        device: DeviceHandle,
    ) -> AppleResult<(bool, Vec<&'static str>)> {
        self.admit_call(GroupFunction::WrongAnswerProbes)?;
        self.device_raw(device)?;
        Ok((false, Vec::new()))
    }

    /// Accepts a subscription for a device that exists. Everything this backend does completes
    /// inside the call that asked for it, so a subscriber is never woken.
    pub fn subscribe_events(&self, device: DeviceHandle) -> AppleResult<()> {
        self.admit_call(GroupFunction::SubscribeEvents)?;
        self.device_raw(device).map(|_| ())
    }

    /// Whether this handle names a device this incarnation has open.
    pub fn device_is_open(&self, device: DeviceHandle) -> AppleResult<()> {
        self.device_raw(device).map(|_| ())
    }

    fn device_raw(&self, device: DeviceHandle) -> AppleResult<u64> {
        let found = self
            .devices
            .get_key_value(&device.0.raw)
            .map(|(raw, _)| *raw);
        let raw = Self::resolve(
            device.generation(),
            self.generation,
            AppleHandleKind::Device,
            found,
        )?;
        // the word is this device's: its refusal is written to this device's record (group 39)
        crate::reason::word_device(raw);
        Ok(raw)
    }

    /// Notes the word in flight as the device's that holds the sealed model `model` (its refusal record, group 39).
    pub(crate) fn word_of_model(&self, model: u64) {
        if let Some(sealed) = self.models.get(&model) {
            crate::reason::word_device(sealed.device);
        }
    }

    fn record(&self, device: DeviceHandle) -> AppleResult<&DeviceRecord> {
        let raw = self.device_raw(device)?;
        self.devices
            .get(&raw)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))
    }

    /// **The identity of the device a handle was opened on** (ADR-0031, ABI 29): its Metal registry
    /// ID, the number the platform gave the device, read from the facts taken when it was opened.
    /// Descriptive, never authority. A registry ID of zero is no identity (`INVALID`, unfenced).
    pub fn opened_device_identity(
        &self,
        device: DeviceHandle,
    ) -> AppleResult<tenta_device::plugin::api::OpenedDeviceIdentityReport> {
        self.admit_call(GroupFunction::GetOpenedDeviceIdentity)?;
        let record = self.record(device)?;
        tenta_device::plugin::api::OpenedDeviceIdentityReport::apple_registry(
            record.facts.registry_id,
        )
        .map_err(|_| AppleRefusal::NotComputed("this device has no registry ID".to_owned()))
    }

    // ---- placement (ADR-0039, ABI 14 group 18) --------------------------------------------------

    fn figures(&self, record: &DeviceRecord) -> MetalPlacementFigures {
        let working_set = record.facts.recommended_working_set_bytes;
        MetalPlacementFigures {
            working_set: Some(working_set),
            allocated: working_set.saturating_sub(reported_free(&record.device, working_set)),
            page: platform::page_bytes(),
            kernel_reserve: platform::kernel_reserve_bytes(),
        }
    }

    /// **What this device is, for placement, now.** `crate::placement` says where each figure
    /// comes from.
    pub fn placement_capabilities(
        &mut self,
        device: DeviceHandle,
    ) -> AppleResult<PlacementCapabilitiesRepr> {
        self.admit_call(GroupFunction::GetPlacementCapabilities)?;
        let raw = self.device_raw(device)?;
        self.resident_controls(raw)?;
        placement::report(&self.figures(self.record(device)?))
    }

    /// **ABI 19's cache-encoding row**: fp16/fp16, the Metal engine's paged cache
    /// ([`placement::cache_encodings`]).
    pub fn cache_encodings(
        &self,
        device: DeviceHandle,
    ) -> AppleResult<tenta_device::plugin::repr::CacheEncodingRowRepr> {
        self.admit_call(GroupFunction::GetCacheEncodings)?;
        self.device_raw(device)?;
        Ok(placement::cache_encodings())
    }

    /// **What one pool block costs for a shape** ([`placement::kv_block_bytes`]).
    pub fn kv_block_bytes(
        &self,
        device: DeviceHandle,
        shape: &tenta_device::plugin::repr::ModelShapeRepr,
        key_encoding: u32,
        value_encoding: u32,
    ) -> AppleResult<tenta_device::plugin::repr::KvBlockBytesRepr> {
        self.admit_call(GroupFunction::GetKvBlockBytes)?;
        self.device_raw(device)?;
        placement::kv_block_bytes(shape, key_encoding, value_encoding)
    }

    /// **The working set of the engine that runs a shape** ([`placement::working_set`]), at the
    /// device's page.
    pub fn working_set_bytes(
        &mut self,
        device: DeviceHandle,
        shape: &tenta_device::plugin::repr::ModelShapeRepr,
        seats: u64,
        positions: u64,
        chunk_tokens: u64,
    ) -> AppleResult<tenta_device::plugin::repr::WorkingSetRepr> {
        self.admit_call(GroupFunction::WorkingSetBytes)?;
        self.working_set_with_controls(
            placement::PoolMode::Seats,
            device,
            shape,
            seats,
            positions,
            chunk_tokens,
        )
    }

    /// [`Self::working_set_bytes`] under the accounting `mode` (ABI 50: one budget where a plan
    /// names `pool-accounting`), the word already admitted.
    fn working_set_with_controls(
        &mut self,
        mode: placement::PoolMode,
        device: DeviceHandle,
        shape: &tenta_device::plugin::repr::ModelShapeRepr,
        seats: u64,
        positions: u64,
        chunk_tokens: u64,
    ) -> AppleResult<tenta_device::plugin::repr::WorkingSetRepr> {
        let page = self
            .figures(self.record(device)?)
            .page
            .ok_or(AppleRefusal::PlacementUnanswered("no page size"))?;
        let working = placement::working_set(mode, shape, seats, positions, chunk_tokens, page)?;
        // the resident control tables are made before the first answer (ADR-0039 amendment of 2026-10-08): host memory,
        // held for the backend's life and admitted against the host's free pages, outside Metal's count, so no part of the
        // device's working set (the host's RAM line reads them)
        self.resident_controls(device.0.raw)?;
        Ok(working)
    }

    // ---- compute precision (ADR-0050, ABI 22 group 24) ---------------------------------------

    /// **The roles this backend computes**, on any device it has open.
    pub fn get_precision_capabilities(
        &mut self,
        device: DeviceHandle,
    ) -> AppleResult<Vec<tenta_device::plugin::repr::PrecisionCapabilityRepr>> {
        self.admit_call(GroupFunction::GetPrecisionCapabilities)?;
        self.record(device)?;
        Ok(crate::precision::capability_rows())
    }

    /// **A load's plan, before its first write and once** (ADR-0050): the outer refusal crosses as
    /// its own status; the inner `Err` is a required entry this backend does not compute, which
    /// crosses as `UNSUPPORTED`. A plan for a prompt pass shorter than the workspace policy's cut is
    /// refused with nothing changed (decision 8).
    pub fn set_precision_plan(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
    ) -> AppleResult<Result<Vec<tenta_device::plugin::repr::PrecisionRoleRepr>, String>> {
        let session = self.load_mut(load, context, GroupFunction::SetPrecisionPlan)?;
        let (workspace_raw, shape) = (session.workspace, session.snapshot().shape);
        let schedule_class = session.manifest().schedule_class;
        let policy = self
            .workspaces
            .get(&workspace_raw)
            .map(|record| record.policy)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        let mut precision =
            match crate::precision::resolve_plan_of(plan, Some(&shape), Some(schedule_class)) {
                Ok(precision) => precision,
                Err(why) => return Ok(Err(why)),
            };
        let session = self.load_mut(load, context, GroupFunction::SetPrecisionPlan)?;
        let source = crate::nano_price::NanoSource::of_snapshot(session.snapshot());
        if let Err(why) = precision.decide_nano(session.manifest(), source) {
            return Ok(Err(why));
        }
        if let Some(pass) = precision.pass
            && pass < policy.prefill_chunk_tokens
        {
            return Err(AppleRefusal::PrecisionRefused(format!(
                "the plan cuts prompt passes of {pass} rows, shorter than the policy's {}",
                policy.prefill_chunk_tokens
            )));
        }
        // **A wide word is the Stream program's or NemoChonk Nano's** (`prompt-pass` `parameters[2]`): offered to any other
        // schedule class it is refused by name, nothing changed
        if let Some(offered) = precision.offered
            && !precision.runs_offered(schedule_class)
        {
            return Err(AppleRefusal::PrecisionRefused(format!(
                "the plan offers a seat a prompt word of {offered} rows, which only the Metal Stream program (schedule \
                 class {}) and NemoChonk Nano's prompt on the matrix units run; this model's class is {schedule_class}",
                tenta_execution_artifact::STREAM_SCHEDULE_CLASS
            )));
        }
        // **The plan's accounting is the workspace's** (ABI 50): either mismatch is refused with
        // nothing changed.
        placement::accounting_is_the_workspaces(precision.pool_mode(), &policy)?;
        let answers = precision.answers.clone();
        self.loads
            .get_mut(&load.0.raw)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?
            .set_precision(precision)?;
        Ok(Ok(answers))
    }

    /// **[`Self::working_set_bytes`] under a plan**: the prompt pass is the plan's, or the engine's
    /// longest. The FP8 cache adds no buffer outside the pool, so the rest is the same; the inner
    /// `Err` is a required entry this backend does not compute (`UNSUPPORTED`).
    pub fn plan_working_set_bytes(
        &mut self,
        device: DeviceHandle,
        shape: &tenta_device::plugin::repr::ModelShapeRepr,
        seats: u64,
        positions: u64,
        plan: &[tenta_device::plugin::repr::PrecisionRoleRepr],
        model: Option<(&[u8], &[u8])>,
    ) -> AppleResult<Result<tenta_device::plugin::repr::WorkingSetRepr, String>> {
        self.admit_call(GroupFunction::PlanWorkingSetBytes)?;
        // the manifest's schedule class, where the word is asked beside one: the FP8 cache is held to the engines that
        // cut it, as the load's plan is
        // (decoded only where the plan asks an FP8 cache: no other answer reads it)
        let asks_fp8_cache = plan.iter().any(|entry| {
            matches!(
                entry.role,
                tenta_device::plugin::repr::precision_role::KV_CACHE_KEY
                    | tenta_device::plugin::repr::precision_role::KV_CACHE_VALUE
            ) && entry.encoding == tenta_core_types::encoding_code::PLAN_FP8_E4M3
        });
        let schedule_class = model.filter(|_| asks_fp8_cache).and_then(|(manifest, _)| {
            tenta_execution_artifact::ExecutionManifest::decode(manifest)
                .ok()
                .map(|manifest| manifest.schedule_class)
        });
        let mut precision =
            match crate::precision::resolve_plan_of(plan, Some(shape), schedule_class) {
                Ok(precision) => precision,
                Err(why) => return Ok(Err(why)),
            };
        if precision.prompt_units.is_some()
            && let Some((manifest, metadata)) = model
        {
            let decided = tenta_execution_artifact::ExecutionManifest::decode(manifest)
                .map_err(|error| error.to_string())
                .and_then(|manifest| {
                    let source = crate::nano_price::NanoSource::of_metadata(metadata, &manifest);
                    precision.decide_nano(&manifest, source)
                });
            if let Err(why) = decided {
                return Ok(Err(why));
            }
        }
        // **A vision tower holds its largest window and its own tables** (kinds 10 and 20, `crate::vision`): asked beside
        // its manifest, it is priced from the vision block and by nothing below, for it offers no prompt word
        if let Some((manifest, metadata)) = model
            && let Ok(manifest) = tenta_execution_artifact::ExecutionManifest::decode(manifest)
            && crate::model_load::is_tower(&manifest.profile.name)
        {
            let page = self
                .figures(self.record(device)?)
                .page
                .ok_or(AppleRefusal::PlacementUnanswered("no page size"))?;
            let arena = manifest
                .spans
                .iter()
                .try_fold(0_u64, |sum, span| sum.checked_add(span.length));
            let priced =
                tenta_execution_artifact::ResidentMetadata::decode_named(metadata, &manifest)
                    .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))
                    .and_then(|metadata| {
                        platform::tower_working_set(
                            &metadata,
                            arena.ok_or(AppleRefusal::OutOfRange)?,
                            precision.prompt_exact,
                            page,
                        )
                    });
            return Ok(priced.map_err(|refusal| refusal.to_string()));
        }
        let chunk = precision.pass.unwrap_or(placement::METAL_PROMPT_PASS);
        // **A wide word is the Stream program's or NemoChonk Nano's** (`prompt-pass` `parameters[2]`): asked beside a
        // manifest of any other schedule class, or beside none (nothing to price it for), it is refused by name
        if let Some(offered) = precision.offered
            && !model.is_some_and(|(manifest, _)| {
                tenta_execution_artifact::ExecutionManifest::decode(manifest)
                    .is_ok_and(|manifest| precision.runs_offered(manifest.schedule_class))
            })
        {
            return Ok(Err(format!(
                "the plan offers a seat a prompt word of {offered} rows, which only the Metal Stream program (schedule \
                 class {}) and NemoChonk Nano's prompt on the matrix units run, priced beside their manifest",
                tenta_execution_artifact::STREAM_SCHEDULE_CLASS
            )));
        }
        // **The plan is the accounting's only channel** (ABI 50): no workspace exists yet, so
        // `pool-accounting` alone says one budget, and nothing here is refused for it.
        let mut working = self.working_set_with_controls(
            precision.pool_mode(),
            device,
            shape,
            seats,
            positions,
            chunk,
        )?;
        // **NemoChonk Nano's prompt on the matrix units** holds a wide pass's rows beside its decode rows'
        if precision.prompt_units.is_some() {
            let page = self
                .figures(self.record(device)?)
                .page
                .ok_or(AppleRefusal::PlacementUnanswered("no page size"))?;
            let short = precision.nano_asked().codes.is_some()
                && model.is_some_and(|(manifest, _)| {
                    tenta_execution_artifact::ExecutionManifest::decode(manifest)
                        .is_ok_and(|manifest| crate::nano_price::short_read(&manifest))
                });
            let units = if short {
                crate::nano_price::PromptUnits::HalfAndShort
            } else {
                crate::nano_price::PromptUnits::Half
            };
            (working, _) =
                crate::nano_price::working_set(precision.pool_mode(), seats, page, units)?;
        }
        // **A routed-stream model's weights are the Metal Stream program's own arena** (schedule class 5,
        // `crate::stream_program`): the buffer its load reserves at the first weights write, the plan's arena and its
        // vector arena (ABI 57 `device_weight_bytes`), not the manifest's arena of the file's tensors as stored. **Its
        // working set is the program's**: the landed vector arena and the pass scratch at the widest pass over the window
        // (`stream_program::stream_pass_scratch_buffers`) in place of the hybrid engine's.
        if let Some((manifest, metadata)) = model
            && let Ok(manifest) = tenta_execution_artifact::ExecutionManifest::decode(manifest)
            && manifest.schedule_class == tenta_execution_artifact::STREAM_SCHEDULE_CLASS
        {
            let page = self
                .figures(self.record(device)?)
                .page
                .ok_or(AppleRefusal::PlacementUnanswered("no page size"))?;
            let priced =
                tenta_execution_artifact::ResidentMetadata::decode_named(metadata, &manifest)
                    .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))
                    .and_then(|metadata| crate::stream_program::stream_program_plan(&metadata))
                    // the records a cut pass walks are a seat's, its state `f32` on the bf16 road, which runs where the
                    // metadata runs it (the load's own decision, `LoadPrecision::decide_stream_road`); a required road it
                    // does not run is the plan's refusal, by name
                    .and_then(|program| {
                        let state_f32 = precision
                            .stream_road_runs(program.bf16_road_serves())
                            .map_err(AppleRefusal::PrecisionRefused)?;
                        program.with_recurrent_state(state_f32)
                    })
                    .and_then(|program| {
                        // the pass scratch at the widest pass the load runs: the offered word where one is (a fixed
                        // part of the working set, the coordinator's ruling of 2026-12-10), else the chunk
                        let held = crate::stream_program::stream_held(
                            &program,
                            usize::try_from(shape.rotary_dim)
                                .map_err(|_| AppleRefusal::OutOfRange)?,
                            (
                                chunk,
                                precision
                                    .offered
                                    .map_or(chunk, |offered| offered.max(chunk)),
                            ),
                            positions,
                        )?;
                        let mut priced = placement::stream_working_set(
                            precision.pool_mode(),
                            shape,
                            seats,
                            positions,
                            chunk,
                            page,
                            &held,
                        )?;
                        priced.device_weight_bytes = program.weights_bytes()?;
                        Ok(priced)
                    });
            match priced {
                Ok(priced) => working = priced,
                Err(refusal) => return Ok(Err(refusal.to_string())),
            }
        }
        // **A post-norm encoder's working set is its own** (kind 15, `crate::post_norm`): the vectors and one pass's
        // rows (`tenta_execution_artifact::post_norm_pass_rows` of the window), the same for any number of seats. Read off the manifest's profile the word is asked
        // beside; asked from the shape alone the shape's engine is priced.
        if let Some((manifest, _)) = model
            && tenta_execution_artifact::ExecutionManifest::decode(manifest).is_ok_and(|manifest| {
                manifest.profile.name == tenta_execution_artifact::POST_NORM_PROFILE_NAME
            })
        {
            let page = self
                .figures(self.record(device)?)
                .page
                .ok_or(AppleRefusal::PlacementUnanswered("no page size"))?;
            working = placement::post_norm_working_set(shape, seats, positions, page)?;
        }
        // **VoxCPM2's working set is its engine's own** (schedule class 6, `crate::voxcpm2_price`): the set's step buffers,
        // the reference encoder's one window and the derived values its load lays out beside the arena, the list its load
        // allocates; the generic engine's estimate of its base LM's shape is not what it holds. Read off the manifest's
        // profile the word is asked beside.
        if let Some((manifest, metadata)) = model
            && let Ok(manifest) = tenta_execution_artifact::ExecutionManifest::decode(manifest)
            && manifest.profile.name == tenta_execution_artifact::VOXCPM2_PROFILE_NAME
        {
            let page = self
                .figures(self.record(device)?)
                .page
                .ok_or(AppleRefusal::PlacementUnanswered("no page size"))?;
            let arena = manifest
                .spans
                .iter()
                .try_fold(0_u64, |sum, span| sum.checked_add(span.length))
                .ok_or(AppleRefusal::OutOfRange)?;
            let priced =
                tenta_execution_artifact::ResidentMetadata::decode_named(metadata, &manifest)
                    .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))
                    .and_then(|metadata| {
                        crate::voxcpm2_price::voxcpm2_working_set(&metadata, arena, seats, page)
                    });
            match priced {
                Ok(priced) => working = priced,
                Err(refusal) => return Ok(Err(refusal.to_string())),
            }
        }
        // **The key/value disk tier's stream window and its own seals** (`kv-disk-store`, ADR-0050 amendment of
        // 2026-11-22): priced where the plan names the tier, in the one memory beside the pass scratch; the seals and the
        // copy thread's scratch are the crate's figure (`KvDiskGeometry::resident_bytes`).
        if let Some(disk_bytes) = precision.kv_disk_bytes {
            // a tier that holds no slot for this shape is the plan's refusal, by its sentence
            let held = match crate::pool_copies::disk_tier_held_bytes(
                shape,
                precision.cache,
                disk_bytes,
            ) {
                Ok(held) => held,
                Err(refusal) => return Ok(Err(refusal.to_string())),
            };
            // the pass's stream window, cut with the store by the dense and the hybrid engine alike (one attention
            // layer's blocks: a recurrent shape's recurrent layers hold none)
            let stream = match crate::pool_copies::stream_window_bytes(
                shape,
                precision.cache,
                positions,
                chunk,
            ) {
                Ok(window) => window,
                Err(refusal) => return Ok(Err(refusal.to_string())),
            };
            let window = stream.checked_add(held).ok_or(AppleRefusal::OutOfRange)?;
            working.bytes = working
                .bytes
                .checked_add(window)
                .ok_or(AppleRefusal::OutOfRange)?;
            working.budgeted = working
                .budgeted
                .checked_add(window)
                .ok_or(AppleRefusal::OutOfRange)?;
            working.pass_scratch_bytes = working
                .pass_scratch_bytes
                .checked_add(window)
                .ok_or(AppleRefusal::OutOfRange)?;
        }
        Ok(Ok(working))
    }

    /// **The effective plan of the model a seat names** (ADR-0050): one entry for each role this
    /// backend computes, with what the sealed model's engine runs.
    pub fn get_precision_plan(
        &mut self,
        seat: &SeatContextRepr,
    ) -> AppleResult<Vec<tenta_device::plugin::repr::PrecisionRoleRepr>> {
        let model = self.admit_seat(seat, GroupFunction::GetPrecisionPlan)?;
        let record = self
            .engines
            .get(&model)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        let precision = &self
            .models
            .get(&model)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?
            .precision;
        Ok(precision.effective(
            record.chunk as u64,
            record.engine.prompt_product(),
            record.engine.verify_lanes(),
        ))
    }

    // ---- weight streaming (ADR-0040, ABI 15 group 19) -----------------------------------------

    /// **What a window of `slots` staging slots costs for `manifest`, and what of its arena never
    /// streams** (`crate::tiers::streaming_window`): read off the manifest, at the device's page.
    pub fn streaming_window_bytes(
        &self,
        device: DeviceHandle,
        manifest: &[u8],
        manifest_hash: ContentHashRepr,
        slots: u64,
    ) -> AppleResult<tenta_device::plugin::repr::StreamingWindowRepr> {
        self.admit_call(GroupFunction::StreamingWindowBytes)?;
        let record = self.record(device)?;
        let manifest = model_load::addressed_manifest(manifest, manifest_hash)?;
        let page = self
            .figures(record)
            .page
            .ok_or(AppleRefusal::PlacementUnanswered("no page size"))?;
        tiers::streaming_window(&manifest, slots, page)
    }

    /// **Sets a load's tiers before its first write** (ADR-0040): the run of top layers that
    /// streams is decided (`crate::tiers::plan`) against the ceiling the policy leaves the resident
    /// weights — `--weights-on-card`, or the device's free memory less its headroom and the host
    /// ceiling (the window and the tail) — and the arena is placed as the resident buffer, the tail
    /// buffer and an unnamed spill file in the host's directory. A host-only tier (no disk) changes
    /// nothing on a device with one memory.
    pub fn set_weight_tiers(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        tiers: &tenta_device::plugin::repr::WeightTiersRepr,
    ) -> AppleResult<()> {
        tiers
            .admit()
            .map_err(|_| AppleRefusal::MalformedStruct("WeightTiersRepr"))?;
        let session = self.load_mut(load, context, GroupFunction::SetWeightTiers)?;
        let (device_raw, workspace_raw) = (session.device, session.workspace);
        let placed = session.placed_bytes();
        let cache = session.precision().cache;
        let shape = session.snapshot().shape;
        let (manifest, weights_span, arena_bytes) = (
            session.manifest().clone(),
            session.weights_span()?,
            session.arena_bytes(),
        );
        let policy = self
            .workspaces
            .get(&workspace_raw)
            .map(|record| record.policy)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        let record = self
            .devices
            .get(&device_raw)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
        let Some(directory) = tiers
            .spill_dir()
            .map_err(|_| AppleRefusal::MalformedStruct("WeightTiersRepr"))?
        else {
            return if placed > 0 {
                Ok(())
            } else {
                Err(AppleRefusal::WeightTiers(
                    "a model past the device's memory needs a disk tier, and the tiers name none"
                        .to_owned(),
                ))
            };
        };
        let page =
            platform::page_bytes().ok_or(AppleRefusal::PlacementUnanswered("no page size"))?;
        // **The host's own accounting** (the amendment, point 2): the resident layers take what the
        // host's weight fit gives them over this backend's reports, less the window and the tail —
        // `tenta_serving::placement::disk_tier_of_reports`' carve. The free memory is read as the
        // host read it, before an arena placed whole was charged: the baseline less the holdings without
        // the arena's charged pages (`placement::free_without`), never the report plus the arena.
        let working_set = record.facts.recommended_working_set_bytes;
        let headroom = platform::kernel_reserve_bytes()
            .unwrap_or(0)
            .min(working_set);
        let placed = if placed == 0 {
            0
        } else {
            placement::charged(placed, page)
        };
        let figures = MetalPlacementFigures {
            working_set: Some(working_set),
            allocated: working_set.saturating_sub(placement::free_without(
                record.device.report_baseline(headroom, working_set),
                record.device.backed(),
                record.device.promised(),
                placed,
            )),
            page: Some(page),
            kernel_reserve: platform::kernel_reserve_bytes(),
        };
        let report = placement::report(&figures)?;
        let (key_encoding, value_encoding) = cache.encodings();
        let blocks = placement::kv_block_bytes(&shape, key_encoding, value_encoding)?;
        let working = placement::working_set(
            placement::pool_mode(&policy),
            &shape,
            u64::from(policy.seats),
            policy.selected_context,
            policy.prefill_chunk_tokens,
            page,
        )?;
        let weights_end = tenta_schedule::manifest::resident_tail(&manifest.tensors)
            .map_err(|error| AppleRefusal::ModelManifest(error.to_string()))?
            .1;
        let on_device = tiers::resident_ceiling(
            &policy,
            &report,
            &blocks,
            &working,
            weights_end,
            tiers.host_bytes,
        )?;
        let plan = tiers::plan(&manifest, weights_span, arena_bytes, tiers, on_device, page)?;
        let device = &record.device;
        let max_buffer = record.facts.max_buffer_bytes;
        let session = self
            .loads
            .get_mut(&load.0.raw)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        if !plan.streams() {
            return if placed > 0 {
                Ok(())
            } else {
                Err(AppleRefusal::WeightTiers(format!(
                    "the tiers stream no layer, and the arena of {arena_bytes} bytes is past what \
                     the device's memory holds whole"
                )))
            };
        }
        // **An engine that holds every layer in memory streams nothing** (review M-5): a host that set a
        // disk tier on a speech model or a vision tower anyway is refused here, before the first
        // write, by name. The dense and the hybrid engine stream.
        tiers::refuse_streaming_a_resident_engine(manifest.schedule_class)?;
        tiers::refuse_streaming_an_encoder(&shape)?;
        tiers::refuse_streaming_a_resident_profile(&manifest.profile.name)?;
        // The arena placed whole goes first: its memory is what the parts are placed in. A part that
        // cannot be placed after that fails the load, which then holds no arena.
        session.set_tiers_pending()?;
        let placed_parts =
            (|| -> AppleResult<tenta_pool_runtime::weights::StreamArena<PlatformBuffer>> {
                let allocate = |bytes: u64| -> AppleResult<PlatformBuffer> {
                    let length =
                        placement::admit_allocation(bytes, max_buffer, &figures, device.room_now())
                            .map_err(|refusal| device.named(refusal))?;
                    Ok(device.allocate_as(platform::HeldAs::Weights, length)?)
                };
                // every layer may stream: the part below the run is then empty, and an empty buffer is no
                // allocation Metal makes (the smallest one stands in; nothing reads it)
                let resident = allocate(plan.resident_end().max(1))?;
                let tail = allocate(plan.arena_bytes - plan.tail_start())?;
                let spill = tenta_spill::SpillFile::create(
                    std::path::Path::new(directory),
                    plan.decision.disk(),
                )
                .map_err(|error| AppleRefusal::WeightTiers(error.to_string()))?;
                Ok(tenta_pool_runtime::weights::StreamArena::streamed(
                    resident, tail, spill, plan,
                ))
            })();
        match placed_parts {
            Ok(arena) => session.set_tiers(arena),
            Err(refusal) => {
                session.fail();
                Err(refusal)
            }
        }
    }

    // ---- disk directory (ADR-0013 amendment of 2026-11-22, ABI 66 group 46) --------------------

    /// **Sets the directory a load's own unnamed disk files are made in** (today the key/value disk tier's, plan role
    /// `kv-disk-store`), before the first write and once, as [`Self::set_weight_tiers`]. Policy input, never authority:
    /// an unnamed file is made and dropped there at the word ([`model_load::probe_disk_directory`]), and a directory that
    /// refuses it is refused by name; no other directory is tried.
    pub fn set_disk_directory(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        directory: &tenta_device::plugin::repr::DiskDirectoryRepr,
    ) -> AppleResult<()> {
        let directory = std::path::PathBuf::from(
            directory
                .directory()
                .map_err(|_| AppleRefusal::MalformedStruct("DiskDirectoryRepr"))?,
        );
        let session = self.load_mut(load, context, GroupFunction::SetDiskDirectory)?;
        session.admits_disk_directory()?;
        model_load::probe_disk_directory(&directory)?;
        session.set_disk_directory(directory)
    }

    /// **The bytes of a sealed model's weights the disk streams**, by the seat that names it: zero
    /// for a model placed whole.
    pub fn get_weights_on_disk(
        &self,
        seat: &tenta_device::plugin::repr::SeatContextRepr,
    ) -> AppleResult<tenta_device::plugin::repr::WeightsOnDiskRepr> {
        self.admit_call(GroupFunction::GetWeightsOnDisk)?;
        self.fence(seat.model.generation())?;
        let model = self
            .models
            .get(&seat.model.0.raw)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        if model.security.security_context != seat.security.security_context
            || model.security.tenant != seat.security.tenant
        {
            return Err(AppleRefusal::Identity(AppleIdentityDefect::SecurityContext));
        }
        Ok(tenta_device::plugin::repr::WeightsOnDiskRepr {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::WeightsOnDiskRepr>(),
            weights_on_disk: model.arena.weights_on_disk(),
        })
    }

    // ---- model artifact load (ABI group 13) ---------------------------------------------------

    fn fence(&self, generation: u64) -> AppleResult<()> {
        if generation == self.generation {
            return Ok(());
        }
        Err(AppleRefusal::StaleGeneration {
            expected: self.generation,
            observed: generation,
        })
    }

    /// A model-load context checked against the device it names: the struct, the envelope the
    /// device was opened under and the device's incarnation.
    fn model_context(
        &self,
        device: DeviceHandle,
        context: &ModelLoadContextRepr,
        function: GroupFunction,
    ) -> AppleResult<u64> {
        self.admit_call(function)?;
        context
            .admit(function)
            .map_err(|_| AppleRefusal::MalformedStruct("ModelLoadContextRepr"))?;
        let raw = self.device_raw(device)?;
        let record = self
            .devices
            .get(&raw)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
        if record.security != context.security {
            return Err(AppleRefusal::Identity(AppleIdentityDefect::SecurityContext));
        }
        if context.device_incarnation != device.generation() {
            return Err(AppleRefusal::StaleGeneration {
                expected: device.generation(),
                observed: context.device_incarnation,
            });
        }
        Ok(raw)
    }

    /// **One security context per process**, as the declaration says (`single_context` execution
    /// isolation) and as the AMD backend enforces: a device asked for under a context other than the
    /// one every open device holds is refused `DENIED`. A free function over the envelopes, so the
    /// rule is reached by a test without a Metal device.
    pub(crate) fn admit_single_context(
        open: impl Iterator<Item = SecurityEnvelope>,
        asked: SecurityEnvelope,
    ) -> AppleResult<()> {
        for held in open {
            if held.security_context != asked.security_context {
                return Err(AppleRefusal::Identity(AppleIdentityDefect::SecurityContext));
            }
        }
        Ok(())
    }

    /// **A model, a load or a workspace answers only the envelope it was begun under.** Every call
    /// after `begin_model_load` compares the context it carries with the record's own envelope.
    ///
    /// **A consistency check, not an authorization.** The envelope is the caller's own claim: a
    /// caller that copies the owner's numbers passes. What it stops is a call carrying another
    /// context or tenant by mistake or by a stale handle; what keeps a second context out of this
    /// process is [`Self::admit_single_context`] at `open_device`, and the authenticated model
    /// owner remains ADR-0034's deliberately skipped step, as on the AMD backend.
    pub(crate) fn same_envelope(
        owner: SecurityEnvelope,
        context: &ModelLoadContextRepr,
    ) -> AppleResult<()> {
        if owner.security_context != context.security.security_context {
            return Err(AppleRefusal::Identity(AppleIdentityDefect::SecurityContext));
        }
        if owner.tenant != context.security.tenant {
            return Err(AppleRefusal::Identity(AppleIdentityDefect::Tenant));
        }
        Ok(())
    }

    /// Admits a context's struct and the backend's phase, for the calls that act on a handle.
    fn admit_context(
        &self,
        context: &ModelLoadContextRepr,
        function: GroupFunction,
    ) -> AppleResult<()> {
        self.admit_call(function)?;
        context
            .admit(function)
            .map_err(|_| AppleRefusal::MalformedStruct("ModelLoadContextRepr"))
    }

    /// **Installs a host's source parent on one device** (ABI 16): once per device; a malformed
    /// endpoint is recorded with its refusal, so the capability question stays refused for it.
    pub fn install_source_parent(
        &mut self,
        device: DeviceHandle,
        endpoint: &SourceParentEndpoint,
        context: &SourceOperationContext,
    ) -> AppleResult<()> {
        let function = GroupFunction::InstallSourceParent;
        self.admit_call(function)?;
        let raw = self.device_raw(device)?;
        if self.sources.contains_key(&raw) {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Device));
        }
        let admitted = endpoint.admit_for_installation(context, function).is_ok();
        self.sources.insert(
            raw,
            SourceRegistration {
                installation: *context,
                admitted,
            },
        );
        if admitted {
            Ok(())
        } else {
            Err(AppleRefusal::MalformedStruct("SourceParentEndpoint"))
        }
    }

    /// **What this backend loads for one profile**: the row `crate::model_load::capability_row`
    /// derives from the Metal kernels, asked under the source parent installed on the device.
    pub fn get_model_load_capability(
        &self,
        device: DeviceHandle,
        profile: &ProfileRefRepr,
        source_context: &SourceOperationContext,
    ) -> AppleResult<ModelArtifactLoadCapabilityRepr> {
        let function = GroupFunction::GetModelLoadCapability;
        self.admit_call(function)?;
        let raw = self.device_raw(device)?;
        source_context
            .admit_operation(function)
            .map_err(|_| AppleRefusal::MalformedStruct("SourceOperationContext"))?;
        let registration = self
            .sources
            .get(&raw)
            .ok_or(AppleRefusal::LifecycleOutOfOrder)?;
        if !registration.admitted
            || registration.installation.endpoint_id != source_context.endpoint_id
            || registration.installation.parent_incarnation != source_context.parent_incarnation
            || registration.installation.transport_incarnation
                != source_context.transport_incarnation
        {
            return Err(AppleRefusal::LifecycleOutOfOrder);
        }
        profile
            .admit()
            .map_err(|_| AppleRefusal::MalformedStruct("ProfileRefRepr"))?;
        model_load::capability_row(profile)
    }

    /// **Opens a model load**: the manifest admitted, the policy admitted against its arena, and
    /// the arena **charged against the device's working set and allocated** — before any chunk.
    pub fn begin_model_load(
        &mut self,
        device: DeviceHandle,
        context: &ModelLoadContextRepr,
        manifest_bytes: &[u8],
        artifact_hash: ContentHashRepr,
        snapshot: &ModelSnapshotRepr,
        policy: &WorkspacePolicyRepr,
    ) -> AppleResult<ModelLoadWorkspacePairRepr> {
        let raw = self.model_context(device, context, GroupFunction::BeginModelLoad)?;
        snapshot
            .admit()
            .map_err(|_| AppleRefusal::MalformedStruct("ModelSnapshotRepr"))?;
        policy
            .admit()
            .map_err(|_| AppleRefusal::MalformedStruct("WorkspacePolicyRepr"))?;
        let admitted = if snapshot.profile.name().is_ok_and(|name| {
            name == tenta_execution_artifact::MTP_PROFILE_NAME
                || name == tenta_execution_artifact::DFLASH_PROFILE_NAME
                || name == tenta_execution_artifact::DSPINE_PROFILE_NAME
                || name == tenta_execution_artifact::NANO_MTP_PROFILE_NAME
                || name == tenta_execution_artifact::NanoMixer::NAME
        }) {
            model_load::admit_drafter_manifest(manifest_bytes, artifact_hash, snapshot)?
        } else {
            model_load::admit_manifest(manifest_bytes, artifact_hash, snapshot)?
        };
        // **A full table recycles its oldest terminal slot, and only once nothing else can
        // refuse**: the victim is chosen here, before any effect, and removed just before the new
        // records are published, so a refused Begin leaves every acknowledgement as it was.
        let reclaim = self.slot_to_reclaim()?;
        self.resident_controls(raw)?;
        let record = self
            .devices
            .get(&raw)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
        // **Whole when it fits, later when it streams** (ADR-0040 and its amendment of
        // 2026-10-06): an arena the policy keeps whole and the device's memory holds is charged and
        // allocated now, before any chunk. One past either is placed when the host sets its disk
        // tier, before the first write — on a device with one memory, the only one that streams
        // here; elsewhere it is refused as before.
        let streams = record.facts.unified_memory;
        let whole = model_load::whole_on_device(policy, admitted.arena_bytes);
        // **A routed-stream load holds nothing yet** (schedule class 5, `crate::stream_program`): its arena is the Metal
        // Stream program's own layout, reserved at its first weights write; it never streams.
        let program =
            admitted.manifest.schedule_class == tenta_execution_artifact::STREAM_SCHEDULE_CLASS;
        if program && !whole {
            return Err(AppleRefusal::StreamedEngine(
                crate::stream_program::STREAMED_STREAM_PROGRAM,
            ));
        }
        if !whole && !streams {
            return Err(AppleRefusal::NotComputed(format!(
                "the policy holds {} of the arena's {} bytes on the device, and this device \
                 streams no weights from disk",
                policy.weights_on_card_value, admitted.arena_bytes
            )));
        }
        let arena = if whole && !program {
            match placement::admit_allocation(
                admitted.arena_bytes,
                record.facts.max_buffer_bytes,
                &self.figures(record),
                record.device.room_now(),
            ) {
                Ok(length) => Some(
                    record
                        .device
                        .allocate_as(platform::HeldAs::Weights, length)?,
                ),
                Err(
                    AppleRefusal::OutOfDeviceMemory { .. }
                    | AppleRefusal::AllocationTooLarge { .. },
                ) if streams => None,
                Err(refusal) => return Err(record.device.named(refusal)),
            }
        } else {
            None
        };
        let resident = record.device.resident_soon();
        if let Some(victim) = reclaim {
            self.reclaim_slot(victim);
        }
        let (load_raw, generation) = self.raw();
        let (workspace_raw, _) = self.raw();
        // a model's own writes are checked behind the call; a drafter's image is a few hundred megabytes and keeps the check in it
        let crew = arena
            .as_ref()
            .filter(|_| admitted.profile.is_some())
            .and_then(|arena| crate::load_check::LeafCrew::over(arena.load_memory()))
            .map(|crew| crew.beside(resident));
        self.loads.insert(
            load_raw,
            ModelLoad::begin(
                raw,
                context.security,
                context.device_incarnation,
                workspace_raw,
                snapshot,
                admitted,
                arena,
            )
            .checked_by(crew),
        );
        self.load_acks.insert(
            load_raw,
            LoadAck {
                device: raw,
                workspace: workspace_raw,
                context: *context,
                state: LoadState::Loading,
            },
        );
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
            workspace: WorkspaceHandle::new(workspace_raw, generation),
        })
    }

    /// **Whether one Begin's acknowledgement and workspace record are terminal and unreferenced**:
    /// the load aborted or poisoned, or sealed with its host reference released and its
    /// parameters, engine and every binding pin already dropped; its workspace released; no load
    /// session left. Nothing a live host reference, an executable or a step can reach still
    /// depends on the slot.
    ///
    /// A poisoned acknowledgement is a refusal state: both places that poison a load remove its
    /// session first, and the session owns the arena, so the arena is already dropped. A host that
    /// has not yet aborted a definite seal refusal would otherwise leave that refused seal occupying
    /// a slot until device close (the host refuses further Begins on the device until a confirmed
    /// Abort retires a definite refusal; an uncertain seal is reconciled only by a seal replay,
    /// until then abort, workspace release and device close are refused in-process, and in worker
    /// mode the client is fenced and recovery is a worker restart). One in-process exception: a
    /// seal that answers a malformed success fences the whole adapter, so no replay can reconcile
    /// it and recovery is a new adapter. Once recycled, its replay
    /// answers `UnknownHandle(Model)`, which is still a refusal (ADR-0012).
    fn slot_is_reclaimable(&self, load: u64, ack: &LoadAck) -> bool {
        let terminal = match ack.state {
            LoadState::Aborted | LoadState::Poisoned => true,
            LoadState::Sealed {
                model,
                released: true,
            } => {
                !self.models.contains_key(&model)
                    && !self.engines.contains_key(&model)
                    && !self
                        .model_bindings
                        .values()
                        .any(|(bound, _)| *bound == model)
            }
            LoadState::Loading | LoadState::Sealed { .. } => false,
        };
        terminal
            && !self.loads.contains_key(&load)
            && self
                .workspaces
                .get(&ack.workspace)
                .is_none_or(|record| record.released && record.model.is_none())
            && !self
                .model_bindings
                .values()
                .any(|(_, workspace)| *workspace == ack.workspace)
    }

    /// **The slot a new Begin may take when the acknowledgement table is full**: `None` while a
    /// free slot remains, the oldest reclaimable acknowledgement's load handle otherwise, and
    /// `StillHeld` when every slot is still owned. Terminal acknowledgements therefore keep their
    /// exact answers (stable Abort, `AlreadyReleased`, poisoned Seal) for as long as the table has
    /// room, and only the oldest of them is retired when a Begin needs its slot. Raw handles are
    /// monotonic and never reissued, so a retired handle never names the slot's next occupant.
    fn slot_to_reclaim(&self) -> AppleResult<Option<u64>> {
        if self.load_acks.len() < RESIDENT_CONTROL_SLOTS {
            return Ok(None);
        }
        self.load_acks
            .iter()
            .filter(|(load, ack)| self.slot_is_reclaimable(**load, ack))
            .map(|(load, _)| *load)
            .min()
            .map(Some)
            .ok_or(AppleRefusal::StillHeld(AppleHandleKind::Model))
    }

    /// Retires one reclaimable Begin's acknowledgement and workspace record. The fixed backing is
    /// not shrunk and nothing is refunded: the slot is reused by the Begin that asked for it.
    fn reclaim_slot(&mut self, load: u64) {
        if let Some(ack) = self.load_acks.remove(&load) {
            self.workspaces.remove(&ack.workspace);
        }
    }

    /// The load a handle names, fenced and checked against the context's envelope and incarnation.
    fn load_mut(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        function: GroupFunction,
    ) -> AppleResult<&mut ModelLoad<PlatformBuffer>> {
        let ack = self.load_ack(load, context, function)?;
        if ack.state != LoadState::Loading {
            return Err(AppleRefusal::ModelLoadPoisoned);
        }
        let session = self
            .loads
            .get_mut(&load.0.raw)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        // the word is the load's device's (its refusal record, group 39)
        crate::reason::word_device(session.device);
        Self::same_envelope(session.security, context)?;
        if session.incarnation != context.device_incarnation {
            return Err(AppleRefusal::StaleGeneration {
                expected: session.incarnation,
                observed: context.device_incarnation,
            });
        }
        Ok(session)
    }

    /// Places one chunk of one component of a load (`crate::model_load` says how it is checked).
    pub fn write_model_chunk(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        component: u32,
        offset: u64,
        bytes: &[u8],
        chunk_hash: ContentHashRepr,
    ) -> AppleResult<()> {
        // the word's admission (a refused context poisons nothing), then the reservation and the write, either of
        // whose refusals poisons the load
        self.load_mut(load, context, GroupFunction::WriteModelChunk)?;
        let result = if component == tenta_execution_artifact::COMPONENT_WEIGHTS {
            self.reserve_program(load.0.raw)
        } else {
            Ok(())
        }
        .and_then(|()| {
            self.loads
                .get_mut(&load.0.raw)
                .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?
                .write_chunk(component, offset, bytes, chunk_hash)
        });
        if result.is_err() {
            self.loads.remove(&load.0.raw);
            if let Some(ack) = self.load_acks.get_mut(&load.0.raw) {
                ack.state = LoadState::Poisoned;
            }
        }
        result
    }

    /// **Reserves a routed-stream load's arena at its first weights write** (the coordinator, 2026-12-09): the image
    /// planned for the Metal Stream program (`ModelLoad::program_due`), its bytes admitted against the device's room and
    /// allocated as weights, then placed; nothing for any other load or once placed. A refusal is the device's, by name,
    /// and the caller poisons the load. `load` is the raw handle of a load the word has admitted.
    fn reserve_program(&mut self, load: u64) -> AppleResult<()> {
        let session = self
            .loads
            .get_mut(&load)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        let Some(bytes) = session.program_due()? else {
            return Ok(());
        };
        let raw = session.device;
        let record = self
            .devices
            .get(&raw)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
        let buffer = placement::admit_allocation(
            bytes,
            record.facts.max_buffer_bytes,
            &self.figures(record),
            record.device.room_now(),
        )
        .and_then(|length| {
            record
                .device
                .allocate_as(platform::HeldAs::Weights, length)
                .map_err(Into::into)
        })
        .map_err(|refusal| record.device.named(refusal))?;
        self.loads
            .get_mut(&load)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?
            .place_program(buffer)
    }

    /// Finishes a load: the model becomes resident in its workspace, or the refusal says why not.
    ///
    /// A refused seal frees the arena and preserves a poisoned acknowledgement until abort, device
    /// close, or a Begin that needs its slot once its workspace is released.
    pub fn seal_model(
        &mut self,
        load: ModelLoadHandle,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> AppleResult<ModelHandle> {
        let ack = self.load_ack(load, context, GroupFunction::SealModel)?;
        if ack.workspace != workspace.0.raw {
            return Err(AppleRefusal::UnknownHandle(AppleHandleKind::Model));
        }
        self.fence(workspace.generation())?;
        match ack.state {
            LoadState::Sealed {
                model,
                released: false,
            } => {
                return Ok(ModelHandle::new(model, self.generation));
            }
            LoadState::Sealed { released: true, .. } => {
                return Err(AppleRefusal::ModelAlreadyReleased);
            }
            LoadState::Loading => {}
            LoadState::Poisoned | LoadState::Aborted => {
                return Err(AppleRefusal::ModelLoadPoisoned);
            }
        }
        let session = self
            .loads
            .remove(&load.0.raw)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        let workspace_raw = session.workspace;
        if let Some(ack) = self.load_acks.get_mut(&load.0.raw) {
            ack.state = LoadState::Poisoned;
        }
        let mut model = match session.seal_any()? {
            model_load::Sealed::Model(mut model) => {
                model.narrow_routers();
                model
            }
            model_load::Sealed::Drafter(mut drafter) => {
                drafter.lay_matrices()?;
                // A drafter image has no engine: the target that is lent it reads its arena.
                let (raw, generation) = self.raw();
                if let Some(record) = self.workspaces.get_mut(&workspace_raw) {
                    record.model = Some(raw);
                }
                self.drafters.insert(raw, drafter);
                if let Some(ack) = self.load_acks.get_mut(&load.0.raw) {
                    ack.state = LoadState::Sealed {
                        model: raw,
                        released: false,
                    };
                }
                return Ok(ModelHandle::new(raw, generation));
            }
        };
        // **A model is sealed with its engine cut** — the dense engine for the dense class, the
        // hybrid one for the mixed class — for the window and prompt pass its workspace policy
        // named; a refused cut refuses the seal, so no model is resident that cannot step.
        let policy = self
            .workspaces
            .get(&workspace_raw)
            .map(|record| record.policy)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        let mut engine = {
            let record = self
                .devices
                .get(&model.device)
                .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
            // **The device's figures after the arena was placed**: what a fitted pool is cut from,
            // and the report's headroom and page beside them (group 15, slice S2).
            let figures = self.figures(record);
            let report = placement::report(&figures).ok();
            let fit = FitFigures {
                free: report.map(|report| report.device_free),
                headroom: report.map_or(0, |report| report.driver_headroom),
                page: figures.page.unwrap_or(1),
            };
            cut_engine(&record.device, &model, &policy, fit, workspace_raw)?
        };
        // before anything reads the arena through the engine, or is lent it
        engine.engine.lay_token_int8(&mut model.arena)?;
        let (raw, generation) = self.raw();
        if let Some(record) = self.workspaces.get_mut(&workspace_raw) {
            record.model = Some(raw);
        }
        self.models.insert(raw, model);
        self.engines.insert(raw, engine);
        if let Some(ack) = self.load_acks.get_mut(&load.0.raw) {
            ack.state = LoadState::Sealed {
                model: raw,
                released: false,
            };
        }
        Ok(ModelHandle::new(raw, generation))
    }

    /// Abandons a load and keeps a stable acknowledgement; the workspace has its own release.
    pub fn abort_model_load(
        &mut self,
        load: ModelLoadHandle,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> AppleResult<()> {
        let ack = self.load_ack(load, context, GroupFunction::AbortModelLoad)?;
        if ack.workspace != workspace.0.raw {
            return Err(AppleRefusal::UnknownHandle(AppleHandleKind::Model));
        }
        self.fence(workspace.generation())?;
        if matches!(ack.state, LoadState::Sealed { .. }) {
            return Err(AppleRefusal::ModelLoadPoisoned);
        }
        self.loads.remove(&load.0.raw);
        if let Some(ack) = self.load_acks.get_mut(&load.0.raw) {
            ack.state = LoadState::Aborted;
        }
        Ok(())
    }

    /// Releases a sealed model: its arena zeroes and releases itself.
    pub fn release_model(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
    ) -> AppleResult<()> {
        self.admit_context(context, GroupFunction::ReleaseModel)?;
        self.fence(model.generation())?;
        let (load_raw, released) = self
            .load_acks
            .iter()
            .find_map(|(raw, ack)| match ack.state {
                LoadState::Sealed {
                    model: sealed,
                    released,
                } if sealed == model.0.raw => Some((*raw, released)),
                _ => None,
            })
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        self.load_ack(
            ModelLoadHandle::new(load_raw, model.generation()),
            context,
            GroupFunction::ReleaseModel,
        )?;
        if released {
            return Err(AppleRefusal::ModelAlreadyReleased);
        }
        if let Some(ack) = self.load_acks.get_mut(&load_raw) {
            ack.state = LoadState::Sealed {
                model: model.0.raw,
                released: true,
            };
        }
        self.finish_model_release(model.0.raw);
        Ok(())
    }

    fn model_host_released(&self, model: u64) -> bool {
        self.load_acks.values().any(|ack| {
            matches!(ack.state, LoadState::Sealed { model: held, released: true } if held == model)
        })
    }

    pub(crate) fn resident_control_backings(&self) -> [usize; 6] {
        [
            self.loads.allocated_bytes(),
            self.load_acks.allocated_bytes(),
            self.models.allocated_bytes(),
            self.workspaces.allocated_bytes(),
            self.engines.allocated_bytes(),
            self.model_bindings.allocated_bytes(),
        ]
    }

    fn finish_model_release(&mut self, model: u64) {
        if !self.model_host_released(model)
            || self
                .model_bindings
                .values()
                .any(|(bound, _)| *bound == model)
        {
            return;
        }
        // A drafter that a target still holds stays; a target gives its drafter back with it.
        if self.drafter_links.values().any(|drafter| *drafter == model)
            || self.tower_links.values().any(|tower| *tower == model)
        {
            return;
        }
        let lent = self.drafter_links.remove(&model);
        let tower = self.tower_links.remove(&model);
        self.drafters.remove(&model);
        self.engines.remove(&model);
        self.models.remove(&model);
        for record in self.workspaces.values_mut() {
            if record.model == Some(model) {
                record.model = None;
            }
        }
        // The drafter this target held is free to go if its own host reference was released.
        if let Some(drafter) = lent {
            self.finish_model_release(drafter);
        }
        if let Some(tower) = tower {
            self.finish_model_release(tower);
        }
    }

    /// Attaches the workspace the load cut to its resident model again; a different policy is
    /// refused rather than served.
    pub fn attach_workspace(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
        policy: &WorkspacePolicyRepr,
    ) -> AppleResult<WorkspaceHandle> {
        self.admit_context(context, GroupFunction::AttachWorkspace)?;
        policy
            .admit_for(GroupFunction::AttachWorkspace)
            .map_err(|_| AppleRefusal::MalformedStruct("WorkspacePolicyRepr"))?;
        self.fence(model.generation())?;
        let owner = self
            .models
            .get(&model.0.raw)
            .map(|sealed| sealed.security)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        Self::same_envelope(owner, context)?;
        let (raw, cut_for) = self
            .workspaces
            .iter()
            .find(|(_, record)| record.model == Some(model.0.raw) && !record.released)
            .map(|(raw, record)| (*raw, record.policy))
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        self.workspace_owner(
            WorkspaceHandle::new(raw, self.generation),
            context,
            GroupFunction::AttachWorkspace,
        )?;
        if cut_for != *policy {
            return Err(AppleRefusal::ModelManifest(
                "this model's workspace was opened for a different policy".to_owned(),
            ));
        }
        Ok(WorkspaceHandle::new(raw, self.generation))
    }

    /// **What a workspace holds**: the window it serves, its seats and the pool they share. An encoder serves the
    /// longest input its engine takes ([`served_window_of`]), so the host pins that window and refuses past it by
    /// name.
    pub fn get_workspace_capacity(
        &self,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> AppleResult<WorkspaceCapacityRepr> {
        self.admit_context(context, GroupFunction::GetWorkspaceCapacity)?;
        self.fence(workspace.generation())?;
        self.workspace_owner(workspace, context, GroupFunction::GetWorkspaceCapacity)?;
        let record = self
            .workspaces
            .get(&workspace.0.raw)
            .filter(|record| !record.released)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        Self::same_envelope(record.security, context)?;
        // **What the workspace has, never what it may do** (the AMD backend's row): the window
        // the engine was cut for, its seats and the pool they share.
        let engine = record
            .model
            .and_then(|raw| self.engines.get(&raw))
            .ok_or(AppleRefusal::NoEngine(NO_WORKSPACE_ENGINE))?;
        let figures = engine.engine.seat_figures(0)?;
        Ok(WorkspaceCapacityRepr {
            struct_size: std::mem::size_of::<WorkspaceCapacityRepr>(),
            served_window: served_window_of(engine.window, engine.engine.encode_window()),
            seats: u32::try_from(engine.engine.seat_count()).unwrap_or(u32::MAX),
            seats_reserved: 0,
            admission_padding: 0,
            pool_blocks: figures.pool_blocks,
        })
    }

    /// Releases a workspace.
    pub fn release_workspace(
        &mut self,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> AppleResult<()> {
        self.admit_context(context, GroupFunction::ReleaseWorkspace)?;
        self.fence(workspace.generation())?;
        self.workspace_owner(workspace, context, GroupFunction::ReleaseWorkspace)?;
        let record = self
            .workspaces
            .get_mut(&workspace.0.raw)
            .filter(|record| !record.released)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        Self::same_envelope(record.security, context)?;
        record.released = true;
        Ok(())
    }

    /// How many loads are open, models resident and workspaces unreleased: for the tests.
    #[must_use]
    pub fn model_records(&self) -> (usize, usize, usize) {
        (
            self.loads.len(),
            self.models.len(),
            self.workspaces
                .values()
                .filter(|record| !record.released)
                .count(),
        )
    }

    // ---- executable (ABI group 4) ---------------------------------------------------------------

    /// **Turns an artifact into an executable region.** The region is the resident model's step,
    /// so the only artifact admitted is none: a zero-length artifact with a zero hash. Anything
    /// else is a region format this backend does not have, and is refused by its hash.
    pub fn compile_region(
        &mut self,
        device: DeviceHandle,
        artifact: &ArtifactRepr,
    ) -> AppleResult<ExecutableHandle> {
        self.admit_call(GroupFunction::CompileRegion)?;
        let owner = self.device_raw(device)?;
        if artifact.len != 0 || artifact.hash != ContentHashRepr::ZERO {
            return Err(AppleRefusal::NotComputed(
                "a compiled region: this backend's region is the resident model's step, compiled \
                 from no artifact"
                    .to_owned(),
            ));
        }
        let (raw, generation) = self.raw();
        self.executables.insert(
            raw,
            ExecutableRecord {
                device: owner,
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

    fn executable_raw(&self, executable: ExecutableHandle) -> AppleResult<u64> {
        let found = self
            .executables
            .get_key_value(&executable.0.raw)
            .map(|(raw, _)| *raw);
        Self::resolve(
            executable.generation(),
            self.generation,
            AppleHandleKind::Executable,
            found,
        )
    }

    /// Unloads an executable region.
    pub fn unload_region(&mut self, executable: ExecutableHandle) -> AppleResult<()> {
        let raw = self.executable_raw(executable)?;
        self.executables.remove(&raw);
        async_words::cancel_executable_tickets(raw);
        // (a seat a device could not clear is answered once the executable is gone, so the host fences)
        let cleared = self.abandon_chained_of(raw);
        if let Some((model, _)) = self.model_bindings.remove(&raw) {
            self.finish_model_release(model);
        }
        self.live_executions.retain(|_, (owner, _)| *owner != raw);
        cleared
    }

    /// The binding schema of an executable: a digest of its artifact's address, as on AMD.
    pub fn binding_schema(&self, executable: ExecutableHandle) -> AppleResult<ContentHashRepr> {
        use sha2::{Digest, Sha256};
        let raw = self.executable_raw(executable)?;
        let record = self
            .executables
            .get(&raw)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Executable))?;
        let mut hasher = Sha256::new();
        hasher.update(record.artifact_hash.digest);
        hasher.update(b"binding-schema");
        let mut address = record.artifact_hash;
        address.digest = hasher.finalize().into();
        Ok(address)
    }

    /// Binds an executable to its constraint profile and the allocations it may name.
    pub fn bind(
        &mut self,
        executable: ExecutableHandle,
        info: &BindInfoRepr,
        allocations: &[ExecutionBufferRepr],
    ) -> AppleResult<()> {
        self.admit_call(GroupFunction::Bind)?;
        if info.struct_size != std::mem::size_of::<BindInfoRepr>() {
            return Err(AppleRefusal::MalformedStruct("BindInfoRepr"));
        }
        if info.carries_exact_requirement != 0 {
            return Err(AppleRefusal::BindCarriesExactRequirement);
        }
        let raw = self.executable_raw(executable)?;
        let device = self
            .executables
            .get(&raw)
            .map(|record| record.device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Executable))?;
        let expected = self
            .devices
            .get(&device)
            .map(|record| record.security)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
        if expected.security_context != info.security.security_context {
            return Err(AppleRefusal::Identity(AppleIdentityDefect::SecurityContext));
        }
        if expected.tenant != info.security.tenant {
            return Err(AppleRefusal::Identity(AppleIdentityDefect::Tenant));
        }
        for buffer in allocations {
            self.admit_window(device, *buffer)?;
        }
        if let Some(record) = self.executables.get_mut(&raw) {
            record.constraint = Some(info.constraint_profile);
            record.allocations = allocations.to_vec();
        }
        Ok(())
    }

    /// Prepares a rebind candidate: a copy of the executable under the new constraint.
    pub fn prepare_rebind(
        &mut self,
        executable: ExecutableHandle,
        info: &BindInfoRepr,
    ) -> AppleResult<ExecutableHandle> {
        self.admit_call(GroupFunction::PrepareRebind)?;
        if info.carries_exact_requirement != 0 {
            return Err(AppleRefusal::BindCarriesExactRequirement);
        }
        let raw = self.executable_raw(executable)?;
        let mut candidate = self
            .executables
            .get(&raw)
            .cloned()
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Executable))?;
        candidate.constraint = Some(info.constraint_profile);
        candidate.rebind_candidate = true;
        candidate.executed = BTreeMap::new();
        candidate.observed = BTreeMap::new();
        let (new_raw, generation) = self.raw();
        self.executables.insert(new_raw, candidate);
        Ok(ExecutableHandle::new(new_raw, generation))
    }

    /// Publishes a prepared candidate's constraint onto the target executable.
    pub fn publish_rebind(
        &mut self,
        executable: ExecutableHandle,
        candidate: ExecutableHandle,
    ) -> AppleResult<()> {
        self.admit_call(GroupFunction::PublishRebind)?;
        let target = self.executable_raw(executable)?;
        let source = self.executable_raw(candidate)?;
        let prepared = self
            .executables
            .get(&source)
            .filter(|record| record.rebind_candidate)
            .map(|record| record.constraint)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Executable))?;
        if let Some(record) = self.executables.get_mut(&target) {
            record.constraint = prepared;
        }
        self.executables.remove(&source);
        async_words::cancel_executable_tickets(source);
        let cleared = self.abandon_chained_of(source);
        // The candidate is consumed by the publication; any model it was bound to is not the
        // target's, which keeps its own binding (the AMD backend's rule).
        if let Some((model, _)) = self.model_bindings.remove(&source) {
            self.finish_model_release(model);
        }
        cleared
    }

    /// Aborts a prepared rebind candidate.
    pub fn abort_rebind(&mut self, candidate: ExecutableHandle) -> AppleResult<()> {
        let raw = self.executable_raw(candidate)?;
        self.executables
            .get(&raw)
            .filter(|record| record.rebind_candidate)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Executable))?;
        self.executables.remove(&raw);
        async_words::cancel_executable_tickets(raw);
        let cleared = self.abandon_chained_of(raw);
        if let Some((model, _)) = self.model_bindings.remove(&raw) {
            self.finish_model_release(model);
        }
        cleared
    }

    /// Invalidates an executable: later executes of it are refused.
    pub fn invalidate(&mut self, executable: ExecutableHandle) -> AppleResult<()> {
        let raw = self.executable_raw(executable)?;
        if let Some(record) = self.executables.get_mut(&raw) {
            record.invalidated = true;
        }
        Ok(())
    }

    /// One allocation window of `owner`, checked inside its allocation: `(start, length)`.
    fn admit_window(&self, owner: u64, buffer: ExecutionBufferRepr) -> AppleResult<(usize, usize)> {
        let record = self.allocation(owner, buffer.allocation)?;
        let length = usize::try_from(buffer.length).map_err(|_| AppleRefusal::OutOfRange)?;
        let range = Self::range(buffer.offset, length, record.buffer.len())?;
        Ok((range.start, length))
    }

    /// **Runs one step of the model resident on the executable's device.**
    ///
    /// The input is one step payload; the output is one logits row, exactly the vocabulary wide.
    /// An executable bound to a model through group 15's `bind_model` sends `TFS2` (magic, token
    /// count, first position, the seat, a reserved zero, the tokens) and steps that model's seat;
    /// an unbound one sends `TFS1` (no seat) and steps the first seat of the one model resident on
    /// the device (ABI 10's single-resident rule). The other framing is refused either way. The
    /// step completes inside the call; a repeat of an answered submission gets the same answer and
    /// runs nothing.
    pub fn execute(
        &mut self,
        executable: ExecutableHandle,
        identity: &BackendSubmitIdentity,
        preconditions: &[StateRepresentationRequirementRepr],
        publication_contracts: &[ContentHashRepr],
        buffers: ExecutionBuffers<'_>,
    ) -> AppleResult<ExecuteResultRepr> {
        self.admit_call(GroupFunction::Execute)?;
        if preconditions.is_empty() || publication_contracts.is_empty() {
            return Err(AppleRefusal::ExecuteWithoutPreconditions);
        }
        let raw = self.executable_raw(executable)?;
        let key = AppleSubmissionKey::of(identity);
        let (device, replay, observed) = {
            let record = self
                .executables
                .get(&raw)
                .filter(|record| !record.invalidated)
                .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Executable))?;
            if record.constraint.is_none() {
                return Err(AppleRefusal::ExecutableNotBound);
            }
            (
                record.device,
                record.executed.get(&key).copied(),
                record.already_observed(&key),
            )
        };
        self.admit_identity(device, identity)?;
        let digest = precondition_digest(preconditions);
        let answered = |event: u64, written: u64, generation: u64| ExecuteResultRepr {
            struct_size: std::mem::size_of::<ExecuteResultRepr>(),
            event: EventHandle::new(event, generation),
            observed_submission_intent: identity.submission_intent,
            observed_precondition_digest: digest,
            observed_security: identity.security,
            output_bytes_written: written,
        };
        if let Some((event, written)) = replay {
            return Ok(answered(event, written, self.generation));
        }
        // A repeat of a submission whose event was already waited on has no replay record left,
        // and is refused rather than run a second time.
        if observed {
            return Err(AppleRefusal::ExecutionAlreadyObserved {
                intent: identity.submission_intent,
            });
        }
        for buffer in buffers.inputs {
            if !buffer.is_readable() {
                return Err(AppleRefusal::MalformedStruct(
                    "input buffer is not readable",
                ));
            }
        }
        for buffer in buffers.outputs {
            if !buffer.is_writable() {
                return Err(AppleRefusal::MalformedStruct(
                    "output buffer is not writable",
                ));
            }
        }
        let mut payload = Vec::new();
        for buffer in buffers.inputs {
            let (start, length) = self.admit_window(device, *buffer)?;
            payload.extend_from_slice(
                &self.allocation(device, buffer.allocation)?.buffer.bytes()[start..start + length],
            );
        }
        let (seat, first, tokens) = decode_step_payload(&payload)?;
        let [output] = buffers.outputs else {
            return Err(AppleRefusal::MalformedStepPayload("one output row"));
        };
        let (out_start, out_length) = self.admit_window(device, *output)?;
        // **The binding decides the framing** (group 15): a bound executable names its seat in a
        // `TFS2` payload and steps its own model; an unbound one sends `TFS1` and steps the one
        // resident model's first seat. The other framing is refused either way, so a step never
        // runs on a seat nobody named.
        let seat_framing_unbound = seat.is_none();
        let (model, seat) = match (self.model_bindings.get(&raw).copied(), seat) {
            (None, None) => (the_one_resident(&self.models, device)?, 0),
            (Some((model, workspace)), Some(seat)) => {
                self.admit_binding(model, workspace, device)?;
                (
                    model,
                    usize::try_from(seat).map_err(|_| AppleRefusal::OutOfRange)?,
                )
            }
            (None, Some(_)) => {
                return Err(AppleRefusal::MalformedStepPayload(
                    "input header: a seat named by an executable bound to no model",
                ));
            }
            (Some(_), None) => {
                return Err(AppleRefusal::MalformedStepPayload(
                    "input header: a bound executable's step names no seat",
                ));
            }
        };
        let record = self
            .engines
            .get(&model)
            .ok_or(AppleRefusal::NoEngine("the model has no Metal engine"))?;
        record.engine.admit_generation()?;
        // **An execute word names no kind** (`TFS1` and `TFS2` carry no prompt mark): a model-bound executor sends its prompt
        // chunks through group 31 and `execute` carries its decode steps only, so a bound word is a decode step; an
        // unbound one carries a prompt's chunks and its decode steps alike. A model whose prompt and decode rows take
        // different orders (Gemma 4's affine planes, ADR-0050 amendment of 2026-12-15) is refused that framing by name,
        // never given a prompt chunk's rows in decode arithmetic.
        if seat_framing_unbound && record.engine.orders_rows_by_kind() {
            return Err(AppleRefusal::NotComputed(
                "an unbound execute word on a model whose prompt and decode rows take different orders (Gemma 4's \
                 affine planes): its prompt chunks cross group 31 on an executable bound to the model"
                    .to_owned(),
            ));
        }
        // a seat a group 44 move holds or an enqueued group 35 step names is `BUSY`, as for every other stepping word
        self.admit_unmoved(model, seat)?;
        if async_words::seat_in_flight(model, seat) {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        let (window, vocabulary, chunk) = self
            .engines
            .get(&model)
            .map(|record| (record.window, record.engine.vocabulary(), record.chunk))
            .ok_or(AppleRefusal::NoEngine(
                "the model resident on this device has no Metal engine",
            ))?;
        let count = tokens.len() as u64;
        if first.checked_add(count).is_none_or(|end| end > window) {
            return Err(AppleRefusal::MalformedStepPayload(
                "positions past the workspace's selected context",
            ));
        }
        if out_length != vocabulary * 4 {
            return Err(AppleRefusal::MalformedStepPayload("output row width"));
        }
        let first = usize::try_from(first).map_err(|_| AppleRefusal::OutOfRange)?;
        // **No request is admitted**: the step completes inside this call, and its event is retired
        // when it is made, as an AMD execute's is. A replay record stands for it until the event is
        // waited on.
        let images = self.image_call(model, seat, &tokens, first)?;
        let stepped = (|| {
            let device_record = self
                .devices
                .get(&device)
                .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
            let arena = &self
                .models
                .get(&model)
                .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?
                .arena;
            let engine = self.engines.get_mut(&model).ok_or(AppleRefusal::NoEngine(
                "the engine was released inside this call",
            ))?;
            let output_buffer = self
                .allocations
                .get_mut(&output.allocation)
                .filter(|record| record.device == device)
                .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Allocation))?;
            let into = &mut output_buffer.buffer.bytes_mut()[out_start..out_start + out_length];
            match &images {
                Some((plan, rows)) => engine.engine.step_into_images(
                    &device_record.device,
                    arena,
                    seat,
                    first,
                    &tokens,
                    chunk,
                    into,
                    &crate::platform::ImageCall { plan, rows },
                ),
                None => engine.engine.step_into(
                    &device_record.device,
                    arena,
                    seat,
                    first,
                    &tokens,
                    chunk,
                    into,
                ),
            }
        })();
        stepped?;
        let written = out_length as u64;
        let event = self.completed_event();
        if let Some(record) = self.executables.get_mut(&raw) {
            record.executed.insert(key, (event.0.raw, written));
            self.live_executions.insert(event.0.raw, (raw, key));
        }
        self.schedule_delivery(None);
        Ok(answered(event.0.raw, written, event.generation()))
    }

    // ---- memory --------------------------------------------------------------------------------

    /// Allocates one shared-storage buffer on the device, in whole pages, inside the working set.
    pub fn alloc(&mut self, device: DeviceHandle, bytes: u64) -> AppleResult<u64> {
        self.admit_call(GroupFunction::Alloc)?;
        let owner = self.device_raw(device)?;
        let record = self
            .devices
            .get(&owner)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
        let length = placement::admit_allocation(
            bytes,
            record.facts.max_buffer_bytes,
            &self.figures(record),
            record.device.room_now(),
        )
        .map_err(|refusal| record.device.named(refusal))?;
        // the process's Metal library is made at its first allocation, as a CUDA context is, so the host's device probe
        // reads it as what the process costs past its allocations (the memory contract's C1.6, `driver_overhead`)
        record.device.make_library();
        let buffer = record
            .device
            .allocate_as(platform::HeldAs::Ordinary, length)?;
        let (raw, _) = self.raw();
        self.allocations.insert(
            raw,
            AllocationRecord {
                device: owner,
                buffer,
            },
        );
        Ok(raw)
    }

    fn allocation(&self, owner: u64, allocation: u64) -> AppleResult<&AllocationRecord> {
        self.allocations
            .get(&allocation)
            .filter(|record| record.device == owner)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Allocation))
    }

    fn allocation_mut(
        &mut self,
        owner: u64,
        allocation: u64,
    ) -> AppleResult<&mut AllocationRecord> {
        self.allocations
            .get_mut(&allocation)
            .filter(|record| record.device == owner)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Allocation))
    }

    /// Releases one buffer. The buffer zeroes itself when it is dropped — here, and on every other
    /// path that releases it (`Released`, `destroy`, `reset`) — so nothing that later reuses the
    /// memory can read what it held. Handles are never reused, so a second free is refused.
    pub fn free(&mut self, device: DeviceHandle, allocation: u64) -> AppleResult<()> {
        let owner = self.device_raw(device)?;
        self.allocation(owner, allocation)?;
        self.allocations.remove(&allocation);
        Ok(())
    }

    /// Copies the first `bytes` of one buffer over the first `bytes` of another of the same
    /// device. Shared storage, and no GPU work of this backend is ever in flight when the call
    /// runs, so the copy is made by the CPU and complete on return.
    pub fn copy(
        &mut self,
        device: DeviceHandle,
        from: u64,
        to: u64,
        bytes: u64,
    ) -> AppleResult<EventHandle> {
        self.admit_call(GroupFunction::Copy)?;
        let owner = self.device_raw(device)?;
        let length = usize::try_from(bytes).map_err(|_| AppleRefusal::OutOfRange)?;
        let payload = self
            .allocation(owner, from)?
            .buffer
            .bytes()
            .get(..length)
            .ok_or(AppleRefusal::OutOfRange)?
            .to_vec();
        self.allocation_mut(owner, to)?
            .buffer
            .bytes_mut()
            .get_mut(..length)
            .ok_or(AppleRefusal::OutOfRange)?
            .copy_from_slice(&payload);
        Ok(self.completed_event())
    }

    fn range(offset: u64, length: usize, within: usize) -> AppleResult<std::ops::Range<usize>> {
        let start = usize::try_from(offset).map_err(|_| AppleRefusal::OutOfRange)?;
        let end = start.checked_add(length).ok_or(AppleRefusal::OutOfRange)?;
        if length == 0 || end > within {
            return Err(AppleRefusal::OutOfRange);
        }
        Ok(start..end)
    }

    /// Copies host bytes into one buffer at `offset`. Nothing about the caller's slice is kept.
    pub fn copy_from_host(
        &mut self,
        device: DeviceHandle,
        allocation: u64,
        offset: u64,
        source: &[u8],
    ) -> AppleResult<EventHandle> {
        self.admit_call(GroupFunction::CopyFromHost)?;
        let owner = self.device_raw(device)?;
        let record = self.allocation_mut(owner, allocation)?;
        let range = Self::range(offset, source.len(), record.buffer.len())?;
        record.buffer.bytes_mut()[range].copy_from_slice(source);
        Ok(self.completed_event())
    }

    /// Copies bytes out of one buffer at `offset` into host memory the caller owns.
    pub fn copy_to_host(
        &mut self,
        device: DeviceHandle,
        allocation: u64,
        offset: u64,
        destination: &mut [u8],
    ) -> AppleResult<EventHandle> {
        self.admit_call(GroupFunction::CopyToHost)?;
        let owner = self.device_raw(device)?;
        let record = self.allocation(owner, allocation)?;
        let range = Self::range(offset, destination.len(), record.buffer.len())?;
        destination.copy_from_slice(&record.buffer.bytes()[range]);
        Ok(self.completed_event())
    }

    /// Pins or unpins a buffer. A shared-storage buffer on unified memory is already where the
    /// GPU reads it, so the answer is an event that is already complete.
    pub fn residency(&mut self, device: DeviceHandle, allocation: u64) -> AppleResult<EventHandle> {
        self.admit_call(GroupFunction::Residency)?;
        let owner = self.device_raw(device)?;
        self.allocation(owner, allocation)?;
        Ok(self.completed_event())
    }

    /// Imports memory another process or device owns: refused, no interop is declared.
    pub fn import_external_memory(&mut self, device: DeviceHandle) -> AppleResult<u64> {
        self.admit_call(GroupFunction::ImportExternalMemory)?;
        self.device_raw(device)?;
        Err(AppleRefusal::NoExternalMemory)
    }

    fn completed_event(&mut self) -> EventHandle {
        let (raw, generation) = self.raw();
        self.events.retire(raw);
        EventHandle::new(raw, generation)
    }

    // ---- queues and events ---------------------------------------------------------------------

    /// Creates a queue on one device. Every ABI queue of a device submits to that device's one
    /// Metal command queue, which runs command buffers in the order they are committed.
    pub fn create_queue(&mut self, device: DeviceHandle) -> AppleResult<QueueHandle> {
        self.admit_call(GroupFunction::CreateQueue)?;
        let owner = self.device_raw(device)?;
        let (raw, generation) = self.raw();
        self.queues.insert(raw, QueueRecord { device: owner });
        Ok(QueueHandle::new(raw, generation))
    }

    /// Destroys a queue.
    pub fn destroy_queue(&mut self, queue: QueueHandle) -> AppleResult<()> {
        let raw = self.queue_raw(queue)?;
        self.queues.remove(&raw);
        Ok(())
    }

    fn queue_raw(&self, queue: QueueHandle) -> AppleResult<u64> {
        let found = self.queues.get_key_value(&queue.0.raw).map(|(raw, _)| *raw);
        Self::resolve(
            queue.generation(),
            self.generation,
            AppleHandleKind::Queue,
            found,
        )
    }

    /// Admits one submission, deduplicated by its identity: commits a command buffer to the
    /// device and waits for the device to complete it. A repeat of an identity already answered
    /// gives the same event back, runs nothing and delivers no second callback.
    pub fn submit(
        &mut self,
        queue: QueueHandle,
        identity: &BackendSubmitIdentity,
        leases: &[u64],
    ) -> AppleResult<EventHandle> {
        self.admit_call(GroupFunction::Submit)?;
        let queue_raw = self.queue_raw(queue)?;
        let device = self
            .queues
            .get(&queue_raw)
            .map(|record| record.device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Queue))?;
        self.admit_identity(device, identity)?;
        let key = AppleSubmissionKey::of(identity);
        if let Some(existing) = self.submissions.get(&key) {
            return Ok(EventHandle::new(*existing, self.generation));
        }
        // Every state read lease the submission pins is held for the request's life — until
        // `wait_event` retires it — so an unload during it is refused rather than a reclaim.
        let mut admitted_leases = 0;
        let admitted = leases.iter().try_for_each(|_| {
            self.admit(ActiveResource::Lease)?;
            admitted_leases += 1;
            Ok(())
        });
        let ran = admitted.and_then(|()| {
            self.admit(ActiveResource::Request)?;
            let completed = self
                .devices
                .get(&device)
                .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))
                .and_then(|record| record.device.submit_empty().map_err(AppleRefusal::from));
            if completed.is_err() {
                self.retire(ActiveResource::Request);
            }
            completed
        });
        if let Err(refusal) = ran {
            for _ in 0..admitted_leases {
                self.retire(ActiveResource::Lease);
            }
            return Err(refusal);
        }
        let (raw, generation) = self.raw();
        self.events.outstanding.insert(raw, admitted_leases);
        self.submissions.insert(key, raw);
        self.schedule_delivery(Some(key));
        Ok(EventHandle::new(raw, generation))
    }

    fn admit_identity(&self, device: u64, identity: &BackendSubmitIdentity) -> AppleResult<()> {
        if identity.struct_size != std::mem::size_of::<BackendSubmitIdentity>() {
            return Err(AppleRefusal::Identity(AppleIdentityDefect::StructSize));
        }
        if identity.submission_intent == 0 {
            return Err(AppleRefusal::Identity(AppleIdentityDefect::MissingIntent));
        }
        let expected = self
            .devices
            .get(&device)
            .map(|record| record.security)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?;
        if expected.security_context != identity.security.security_context {
            return Err(AppleRefusal::Identity(AppleIdentityDefect::SecurityContext));
        }
        if expected.tenant != identity.security.tenant {
            return Err(AppleRefusal::Identity(AppleIdentityDefect::Tenant));
        }
        Ok(())
    }

    /// Schedules the completion callback for a first answer. Scheduled, not called: the core's
    /// handler runs on this thread and may call back in, so the `extern "C"` layer delivers it
    /// after this lock is dropped.
    /// A submission's key is recorded so a repeat delivers nothing again; an execute passes `None`,
    /// because its repeats are answered from its executable's replay records and watermark, and a
    /// key a step would leave here for good is what ADR-0036 forbids.
    fn schedule_delivery(&mut self, key: Option<AppleSubmissionKey>) {
        if let Some(key) = key {
            if self.delivered.contains(&key) {
                return;
            }
            self.delivered.push(key);
        }
        if let Some(callback) = self.callback {
            let context = (self.callback_context & 0xffff_ffff) as u32;
            self.pending = Some((callback, context));
        }
    }

    /// Takes the callback that is owed, if one is.
    pub fn take_pending_delivery(&mut self) -> Option<(CoreCompletionCallback, u32)> {
        self.pending.take()
    }

    /// Records what the core's handler answered, and retires a handler that unwound.
    pub fn record_callback_status(&mut self, status: Status) {
        self.last_callback_status = Some(status);
        if status == Status::PANIC {
            self.unregister_callback();
        }
    }

    /// What the core's handler answered to the last delivery.
    #[must_use]
    pub const fn last_callback_status(&self) -> Option<Status> {
        self.last_callback_status
    }

    /// How many completions this backend has delivered.
    #[must_use]
    pub fn deliveries(&self) -> usize {
        self.delivered.len()
    }

    fn event_raw(&self, event: EventHandle) -> AppleResult<u64> {
        let found = Some(event.0.raw).filter(|raw| self.events.knows(*raw));
        Self::resolve(
            event.generation(),
            self.generation,
            AppleHandleKind::Event,
            found,
        )
    }

    /// Whether an event has completed: always, since the device completed it before it was
    /// handed out.
    pub fn query_event(&self, event: EventHandle) -> AppleResult<u32> {
        self.event_raw(event)?;
        Ok(1)
    }

    /// **Waits for an event**: retires the request a submission's event held, and drops the replay
    /// record of an execute whose event this is, raising its executable's watermark (ADR-0036).
    pub fn wait_event(&mut self, event: EventHandle) -> AppleResult<()> {
        let raw = self.event_raw(event)?;
        if let Some(leases) = self.events.outstanding.remove(&raw) {
            self.events.retire(raw);
            self.retire(ActiveResource::Request);
            for _ in 0..leases {
                self.retire(ActiveResource::Lease);
            }
        }
        if let Some((executable, key)) = self.live_executions.remove(&raw)
            && let Some(record) = self.executables.get_mut(&executable)
        {
            record.observe(key);
        }
        Ok(())
    }

    /// Whether each staging slot of the one streamed engine holds nothing but zeros (tests only).
    #[cfg(all(
        test,
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    ))]
    pub(crate) fn staging_slots_zeroed_of_the_one_engine(&self) -> Vec<bool> {
        self.engines
            .values()
            .next()
            .map_or_else(Vec::new, |engine| engine.engine.staging_slots_zeroed())
    }

    /// **The one engine's seat position, and a step taken on it directly** (tests only): what a
    /// refused step must leave unchanged, and the engine's own refusals behind the ABI's checks.
    #[cfg(all(
        test,
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    ))]
    pub(crate) fn engine_step_directly(
        &mut self,
        first: usize,
        tokens: &[u32],
        chunk: usize,
    ) -> (AppleResult<Vec<f32>>, usize) {
        let Some((model, engine)) = self.engines.iter_mut().next() else {
            return (Err(AppleRefusal::NoEngine("no engine")), 0);
        };
        let (Some(sealed), Some(device)) = (
            self.models.get(model),
            self.models
                .get(model)
                .and_then(|sealed| self.devices.get(&sealed.device)),
        ) else {
            return (Err(AppleRefusal::NoEngine("no model")), 0);
        };
        let answer =
            engine
                .engine
                .step_directly(&device.device, &sealed.arena, first, tokens, chunk);
        (answer, engine.engine.held())
    }

    /// The one engine's seat position (tests only).
    #[cfg(all(
        test,
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    ))]
    pub(crate) fn engine_held(&self) -> Option<usize> {
        self.engines
            .values()
            .next()
            .map(|record| record.engine.held())
    }

    /// **Whether the one dense engine reads the key/value disk tier in place** (tests only): `None` for no engine, another
    /// engine or no stream window.
    #[cfg(all(
        test,
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    ))]
    pub(crate) fn dense_tier_read_in_place(&self) -> Option<bool> {
        match &self.engines.values().next()?.engine {
            PlatformEngine::Dense(engine) => engine
                .stream_window()
                .map(crate::kv_stream::StreamWindow::reads_in_place),
            _ => None,
        }
    }

    /// **The one dense engine's card of the tier's rule** (`SeatPool::tier_card_blocks`, tests only); `None` for no
    /// engine, another engine or a pool with no store.
    #[cfg(all(
        test,
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    ))]
    pub(crate) fn dense_tier_card_blocks(&self) -> Option<usize> {
        match &self.engines.values().next()?.engine {
            PlatformEngine::Dense(engine) => engine
                .seats()
                .jobs()
                .has_store()
                .then(|| engine.seats().tier_card_blocks()),
            _ => None,
        }
    }

    /// **The one dense engine's `seat` by lane** (tests only): each lane's `(ring, blocks on the key/value disk tier)`,
    /// and whether the table promises the tier to a region now; `None` for no engine or another engine.
    #[cfg(all(
        test,
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    ))]
    pub(crate) fn dense_lanes_on_the_tier(
        &self,
        seat: usize,
    ) -> Option<(Vec<(bool, usize)>, bool)> {
        match &self.engines.values().next()?.engine {
            PlatformEngine::Dense(engine) => {
                let pool = engine.seats();
                Some((pool.lanes_on_disk(seat), pool.tiered_seat().is_some()))
            }
            _ => None,
        }
    }

    /// **The one dense engine's `seat`: the blocks it holds and how many of them are on the key/value disk tier** (tests
    /// only); `None` for no engine or another engine.
    #[cfg(all(
        test,
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    ))]
    pub(crate) fn dense_seat_on_the_tier(&self, seat: usize) -> Option<(usize, usize)> {
        match &self.engines.values().next()?.engine {
            PlatformEngine::Dense(engine) => {
                let pool = engine.seats();
                Some((pool.held_blocks(seat), pool.blocks_on_disk(seat)))
            }
            _ => None,
        }
    }

    #[cfg(all(
        test,
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    ))]
    pub(crate) fn report_model_host_backings(
        &self,
        load: ModelLoadHandle,
        model: Option<ModelHandle>,
    ) {
        if let Some(loading) = self.loads.get(&load.0.raw) {
            loading.report_host_backings();
        }
        if let Some(model) = model {
            let owner = "sealed-model-until-host-owner-and-final-binding-drop";
            let sealed = self.models.get(&model.0.raw).expect("the retained model");
            crate::host_backings::resident_metadata(owner, &sealed.metadata);
            if let Some(stream) = sealed.arena.stream() {
                crate::host_backings::tier_plan(owner, &stream.plan);
            }
            self.engines
                .get(&model.0.raw)
                .expect("the retained engine")
                .engine
                .report_host_backings();
        }
    }

    /// **What the one sealed model's engine holds on its device, in buffers and charged bytes**
    /// (tests only): the device ledger's live buffers less the arena's and less the ABI
    /// allocations on that device — the engine's persistent buffers, between passes.
    #[cfg(all(
        test,
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    ))]
    pub(crate) fn engine_charge_of_the_one_model(&self) -> Option<(usize, u64)> {
        let model = self.models.values().next()?;
        let record = self.devices.get(&model.device)?;
        let totals = record.device.metal().ledger();
        let arena = model.arena.resident().metal().allocated_bytes() as u64;
        let (abi_buffers, abi_bytes) = self
            .allocations
            .values()
            .filter(|allocation| allocation.device == model.device)
            .fold((0_usize, 0_u64), |(count, bytes), allocation| {
                (
                    count + 1,
                    bytes + allocation.buffer.metal().allocated_bytes() as u64,
                )
            });
        Some((
            totals.buffers.checked_sub(1 + abi_buffers)?,
            (totals.allocated_bytes as u64).checked_sub(arena + abi_bytes)?,
        ))
    }

    /// The weights on disk of the one sealed model (tests only).
    #[cfg(all(
        test,
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    ))]
    /// The first layer of the one sealed model that streams, if any (tests only).
    #[cfg(all(
        test,
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    ))]
    pub(crate) fn first_streamed_layer_of_the_one_model(&self) -> Option<usize> {
        self.models
            .values()
            .next()
            .and_then(|model| model.arena.stream())
            .map(|stream| stream.plan.first_layer)
    }

    /// The bytes of the one sealed model's weights on disk (tests only).
    #[cfg(all(
        test,
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    ))]
    pub(crate) fn weights_on_disk_of_the_one_model(&self) -> u64 {
        self.models
            .values()
            .next()
            .map_or(0, |model| model.arena.weights_on_disk())
    }

    /// **Flips one byte of the one sealed model's spill file** (tests only): the first byte of the
    /// first tensor of its first streamed unit. Answers that tensor's name.
    #[cfg(all(
        test,
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    ))]
    pub(crate) fn corrupt_the_first_streamed_byte(&mut self) -> Option<String> {
        let stream = self.models.values_mut().next()?.arena.stream_mut()?;
        let unit = stream.plan.units.first()?.clone();
        let tensor = unit
            .tensors
            .iter()
            .min_by_key(|tensor| tensor.offset)?
            .clone();
        let at = unit.file_offset + (tensor.offset - unit.start);
        let read_at = at - at % tenta_spill::SPILL_PAGE;
        let mut page = tenta_spill::AlignedBytes::zeroed(tenta_spill::SPILL_PAGE as usize).ok()?;
        stream.spill.read_at(read_at, page.bytes_mut(), 1).ok()?;
        let byte = page.bytes()[(at - read_at) as usize] ^ 0x01;
        stream.spill.write_at(at, &[byte]).ok()?;
        Some(tensor.name)
    }

    /// The bytes of the one sealed model's weights below its streamed run: the resident layers
    /// (tests only). `None` when nothing streams.
    #[cfg(all(
        test,
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    ))]
    pub(crate) fn resident_layers_of_the_one_model(&self) -> Option<u64> {
        self.models
            .values()
            .next()
            .and_then(|model| model.arena.stream())
            .map(|stream| stream.plan.decision.streamed_from())
    }

    /// **What serving keeps per step, counted**: event-ledger entries, live execute records,
    /// replay records over every executable, and delivered submission keys. None of them grows with
    /// the number of steps served (ADR-0036; TF-P02-077 review M-2).
    #[must_use]
    pub fn held_records(&self) -> (usize, usize, usize, usize) {
        (
            self.events.entries(),
            self.live_executions.len(),
            self.executables
                .values()
                .map(|record| record.executed.len())
                .sum(),
            self.delivered.len(),
        )
    }

    /// Cancels an event: refused, nothing of this backend is ever in flight.
    pub fn cancel_event(&mut self, event: EventHandle) -> AppleResult<()> {
        self.event_raw(event)?;
        Err(AppleRefusal::NothingInFlight)
    }

    /// Registers the callback completions are delivered through.
    pub fn register_callback(
        &mut self,
        device: DeviceHandle,
        callback: CoreCompletionCallback,
        context: u64,
    ) -> AppleResult<()> {
        self.admit_call(GroupFunction::RegisterCallback)?;
        self.device_raw(device)?;
        if self.callback.is_none() {
            self.admit(ActiveResource::Callback)?;
        }
        self.callback = Some(callback);
        self.callback_context = context;
        Ok(())
    }

    /// Takes the callback back.
    pub fn unregister_callback(&mut self) {
        if self.callback.take().is_some() {
            self.callback_context = 0;
            self.retire(ActiveResource::Callback);
        }
    }
}

/// **The device's free figure as group 18 reports it** (ADR-0069 step 2a, slice (d); the CPU's rule): the device's
/// baseline less everything its ledger has backed or promised now. The baseline is taken, never past the working
/// set, once for the device in the process (`MetalDevice::report_baseline`): what the device could give then (its room
/// source: the stricter of the working set's free bytes and the operating system's reclaimable room), with what the
/// ledger had backed put back and the kernel's free target added, which the report answers as `driver_headroom` and
/// the host takes off again. So the figure moves by exactly what the backend holds (a buffer just made has touched no
/// page and the kernel's counters do not show it, which a live reading would answer as nothing held),
/// `device_free - driver_headroom` at the baseline is the room the next request is held to, and the kernel's free
/// target is counted once, in the reserve. Every admission reads the live room at its own decision.
fn reported_free(device: &PlatformDevice, working_set: u64) -> u64 {
    let headroom = platform::kernel_reserve_bytes()
        .unwrap_or(0)
        .min(working_set);
    device
        .report_baseline(headroom, working_set)
        .saturating_sub(device.backed())
        .saturating_sub(device.promised())
}

/// **Why a workspace has no capacity to report**: it holds no sealed model, so no engine is cut
/// for it and no seat, window or pool exists to count.
pub const NO_WORKSPACE_ENGINE: &str = "this workspace holds no sealed model: no Metal engine is \
    cut for it, and no seat, window or pool exists to count";

/// **The page-charged reservation `C` of the six fixed resident tables** (ADR-0039 amendment of
/// 2026-10-08): each table's planned backing rounded up to `page`, summed.
///
/// # Errors
///
/// [`AppleRefusal::OutOfRange`] where the sum passes sixty-four bits.
pub(crate) fn planned_control_charge(page: u64) -> AppleResult<u64> {
    [
        ResidentTable::<ModelLoad<PlatformBuffer>>::planned_bytes(),
        ResidentTable::<LoadAck>::planned_bytes(),
        ResidentTable::<SealedModel<PlatformBuffer>>::planned_bytes(),
        ResidentTable::<WorkspaceRecord>::planned_bytes(),
        ResidentTable::<EngineRecord>::planned_bytes(),
        ResidentTable::<(u64, u64)>::planned_bytes(),
    ]
    .iter()
    .try_fold(0_u64, |sum, &bytes| {
        sum.checked_add(placement::charged(bytes as u64, page))
    })
    .ok_or(AppleRefusal::OutOfRange)
}

/// The devices this backend lists: the system default device, if this backend serves it, read
/// once per process. `probe` lends this buffer and it never changes, so a lent descriptor stays
/// valid whatever happens between `probe` and `free_device_list`.
fn probe_list() -> &'static [DeviceEntryRepr] {
    static LIST: OnceLock<Vec<DeviceEntryRepr>> = OnceLock::new();
    LIST.get_or_init(|| {
        platform::default_device_facts()
            .filter(|facts| facts.registry_id != 0)
            .map(|facts| {
                let mut kind = [0_u8; 32];
                kind[..APPLE_ADAPTER_PATH_KIND.len()].copy_from_slice(APPLE_ADAPTER_PATH_KIND);
                DeviceEntryRepr {
                    physical_device: facts.registry_id,
                    adapter_instance: 1,
                    adapter_path_kind: kind,
                    adapter_path_kind_len: APPLE_ADAPTER_PATH_KIND.len() as u32,
                    adapter_path_version: APPLE_ADAPTER_PATH_VERSION,
                }
            })
            .into_iter()
            .collect()
    })
}

impl AppleBackend {
    /// **Lends a resident model's engine, its device and its arena to a test**, the one way the
    /// tests of the engine's own words (the MTP head) reach what the ABI does not expose. Those
    /// tests run on the Metal device, which a non-Apple build does not compile.
    #[cfg(test)]
    #[cfg_attr(not(all(feature = "apple-gpu", target_os = "macos")), allow(dead_code))]
    pub(crate) fn with_engine<R>(
        &mut self,
        model: u64,
        body: impl FnOnce(
            &mut PlatformEngine,
            &crate::platform::PlatformDevice,
            &tenta_pool_runtime::weights::StreamArena<PlatformBuffer>,
        ) -> R,
    ) -> Option<R> {
        let sealed = self.models.get(&model)?;
        let device = &self.devices.get(&sealed.device)?.device;
        let engine = &mut self.engines.get_mut(&model)?.engine;
        Some(body(engine, device, &sealed.arena))
    }
}

/// **The one instance of this plugin's state**, every chained round on the device completed first (ABI 44 group 41):
/// a word may touch what a round reads (its engine's scratch, its seats' blocks), and a round's command buffers hold
/// no reference to their buffers.
pub fn backend() -> MutexGuard<'static, AppleBackend> {
    let mut held = chain_backend();
    if held.chains_live {
        held.settle_chained();
    }
    held
}

/// The one cell of the plugin's state.
fn state() -> &'static Mutex<AppleBackend> {
    static STATE: OnceLock<Mutex<AppleBackend>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(AppleBackend::new()))
}

/// **The plugin's state as it stands**, chained rounds left on the device: the group 41 words alone.
pub(crate) fn chain_backend() -> MutexGuard<'static, AppleBackend> {
    // A poisoned lock is a test that panicked while holding it; the state stays readable and
    // `reset` is what the next test calls.
    state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// **The plugin's state as it stands, where no word holds it now** (`poll_step` of a chained round, which never
/// waits); `None` while a word runs.
pub(crate) fn try_chain_backend() -> Option<MutexGuard<'static, AppleBackend>> {
    match state().try_lock() {
        Ok(held) => Some(held),
        Err(std::sync::TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// Clears everything this plugin remembers, releasing every buffer and device it held.
pub fn reset() {
    *backend() = AppleBackend::new();
    async_words::forget_tickets();
    crate::reason::reset();
}

/// The lock a test takes before driving the process-global plugin.
pub fn plugin_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// **Cuts the engine for a sealed model**, by its schedule class, for the window and the prompt
/// pass the workspace policy names.
/// The device figures a fitted pool is cut from: the free memory after the arena, the report's
/// headroom and the page.
#[derive(Clone, Copy, Debug)]
struct FitFigures {
    free: Option<u64>,
    headroom: u64,
    page: u64,
}

/// **A cut engine under the load plan's prompt product**: the W8A8 product where the plan requires
/// `int8` prompt activations (`--prompt-precision w8a8`), refused by name — and the seal with it —
/// where the engine cannot compute it, so a model that asked for it never runs half precision instead; where the
/// model's default preferred it (ADR-0050 amendment of 2026-12-07), the half product and a line on stderr naming why;
/// Muse Glimmer's per-token INT8 road where its plan asks `int8` of the prompt and the decode (its default, ADR-0050
/// amendment of 2026-12-19); and a lone decode row's order where the plan names `lone-decode-row` (role 23).
fn with_prompt_int8(
    mut engine: PlatformEngine,
    model: &SealedModel<PlatformBuffer>,
) -> AppleResult<PlatformEngine> {
    let precision = &model.precision;
    if placement::takes_token_int8(&placement::shape_repr(&model.metadata.shape)) {
        // **Muse Glimmer: `int8` is its per-token road** (ADR-0050 amendment of 2026-12-19), for every pass or none
        let both = precision.prompt_int8 && precision.decode_int8;
        if precision.prompt_int8 != precision.decode_int8 {
            if precision.prompt_int8_required {
                return Err(AppleRefusal::PrecisionRefused(
                    "Muse Glimmer's per-token INT8 road runs every pass or none, and the plan requires it of the \
                     prompt alone (--prompt-precision w8a8 beside --decode-precision exact): write one of the two"
                        .to_owned(),
                ));
            }
            eprintln!(
                "tenta-backend-apple-gpu: Muse Glimmer's per-token INT8 road runs every pass or none, and the plan asks it \
                 of one pass alone; the exact products run"
            );
        }
        match engine.set_token_int8(both, &model.arena) {
            Err(AppleRefusal::PrecisionRefused(why)) if both && !precision.prompt_int8_required => {
                eprintln!(
                    "tenta-backend-apple-gpu: Muse Glimmer's per-token INT8 default is not computed here ({why}); the exact products run"
                );
            }
            other => other?,
        }
    } else {
        match engine.set_prompt_int8(precision.prompt_int8) {
            Err(AppleRefusal::PrecisionRefused(why))
                if precision.prompt_int8 && !precision.prompt_int8_required =>
            {
                eprintln!(
                    "tenta-backend-apple-gpu: the model's W8A8 prompt default is not computed here ({why}); the half-precision product runs"
                );
                engine.set_prompt_int8(false)?;
            }
            other => other?,
        }
    }
    engine.set_lone_decode_row(model.precision.lone_decode_row);
    engine.set_prompt_exact(model.precision.prompt_exact);
    Ok(engine)
}

fn cut_engine(
    device: &PlatformDevice,
    model: &SealedModel<PlatformBuffer>,
    policy: &WorkspacePolicyRepr,
    fit: FitFigures,
    owner: u64,
) -> AppleResult<EngineRecord> {
    // **A load that set no plan has the other accounting** (ABI 50): it is not cut under one budget.
    placement::accounting_is_the_workspaces(model.precision.pool_mode(), policy)?;
    let at = |(offset, length): (u64, u64)| -> AppleResult<(usize, usize)> {
        Ok((
            usize::try_from(offset).map_err(|_| AppleRefusal::OutOfRange)?,
            usize::try_from(length).map_err(|_| AppleRefusal::OutOfRange)?,
        ))
    };
    let (weights_base, weights_length) = at(model.weights_span)?;
    let (constants_base, constants_length) = at(model.constants_span)?;
    let constants = model
        .arena
        .bytes(constants_base as u64, constants_length as u64)
        .ok_or(AppleRefusal::OutOfRange)?;
    // **A voice has no seat and no window** (ADR-0016 amendment of 2026-11-01): the policy's window,
    // pass and seats are not read, and the engine is cut from the constants alone.
    if model.metadata.schedule_class == crate::model_load::VOICE_SCHEDULE_CLASS {
        let engine = PlatformEngine::cut_voice(device, &model.metadata, constants)?;
        // **A device smaller than the working set the voice declares is refused at the load, by name** (2026-11-19):
        // the declaration is the scratch of the voice's widest request, and a request the device cannot back now
        // answers "not now" (`BUSY` + `MEMORY`) on the strength of it, so a device whose whole memory is below it
        // must not load the voice. (Held to the device's total, not to what is free beside other models: there a
        // wide request can still wait for room that other holders give back.)
        let (declared, total) = (
            engine.voice_facts()?.working_set_bytes,
            device.facts().recommended_working_set_bytes,
        );
        if declared > total {
            return Err(AppleRefusal::VoiceRefused(format!(
                "a working set of {declared} bytes (the scratch of its widest request) on a device of {total}"
            )));
        }
        return Ok(EngineRecord {
            engine: with_prompt_int8(engine, model)?,
            window: 0,
            chunk: 0,
            shares: BTreeMap::new(),
            snapshot_budget: 0,
            transfer: transfer_words::TransferState::default(),
            parked: park_words::ParkedStore::default(),
            moves: transfer_async_words::AsyncMoves::default(),
            chained: chained_words::ModelChains::default(),
        });
    }
    // **A vision tower** (kinds 10 and 20) is cut from its planes and vectors by source name; its seats are
    // the policy's and carry no window of positions.
    if model.metadata.vision.is_some() {
        return Ok(EngineRecord {
            engine: with_prompt_int8(
                PlatformEngine::cut_vision(
                    device,
                    &model.metadata,
                    [
                        (weights_base, weights_length),
                        (constants_base, constants_length),
                    ],
                    &model.arena,
                    (policy, model.precision.prompt_exact),
                    (model.precision.account_cap, owner),
                )?,
                model,
            )?,
            window: 1,
            chunk: 1,
            shares: BTreeMap::new(),
            snapshot_budget: 0,
            transfer: transfer_words::TransferState::default(),
            parked: park_words::ParkedStore::default(),
            moves: transfer_async_words::AsyncMoves::default(),
            chained: chained_words::ModelChains::default(),
        });
    }
    // **A post-norm encoder** (kind 15, ADR-0043 amendment of 2026-12-01) is cut from its planes, read in place,
    // and its vectors by source name: its seats are the policy's and hold nothing between calls, and its window is
    // the rows one encode pass holds.
    if model.metadata.post_norm.is_some() {
        if model.arena.stream().is_some() {
            return Err(AppleRefusal::NotComputed(
                "a post-norm encoder reads its planes in place: its weights do not stream"
                    .to_owned(),
            ));
        }
        let window =
            usize::try_from(policy.selected_context).map_err(|_| AppleRefusal::OutOfRange)?;
        let seats = usize::try_from(policy.seats).map_err(|_| AppleRefusal::OutOfRange)?;
        let engine = PlatformEngine::cut_post_norm(
            device,
            &model.metadata,
            (weights_base, weights_length),
            constants,
            (seats, window),
            (model.precision.account_cap, owner),
        )?;
        return Ok(EngineRecord {
            engine: with_prompt_int8(engine, model)?,
            window: policy.selected_context,
            chunk: 1,
            shares: BTreeMap::new(),
            snapshot_budget: 0,
            transfer: transfer_words::TransferState::default(),
            parked: park_words::ParkedStore::default(),
            moves: transfer_async_words::AsyncMoves::default(),
            chained: chained_words::ModelChains::default(),
        });
    }
    // **VoxCPM2** (schedule class 6, ADR-0071) is cut from its planes, read in place from the sealed arena handed to
    // every word: its seat ids are the policy's, its keys and values blocks of the pool under the plan's one budget, a
    // seat's stream state a record of `P` charged at its prompt. It runs no text pass, so no chunk is read.
    if model.metadata.schedule_class == tenta_execution_artifact::VOX_SCHEDULE_CLASS {
        // the operator's exact road (`--precision exact`, a required native prompt-activation entry) is refused by name
        if model.precision.prompt_exact {
            return Err(AppleRefusal::PrecisionRefused(
                "VoxCPM2's GPU products take half operands with f32 sums (ADR-0050 amendment of 2026-12-18): its exact road is the CPU oracle"
                    .to_owned(),
            ));
        }
        let mut seats = placement::seat_plan(
            policy,
            &placement::shape_repr(&model.metadata.shape),
            fit.free,
            fit.headroom,
            fit.page,
            model.precision.cache,
        )?;
        seats.account_cap = model.precision.account_cap;
        seats.owner = owner;
        let engine = PlatformEngine::cut_patches(
            device,
            &model.metadata,
            weights_base,
            &model.arena,
            seats,
        )?;
        return Ok(EngineRecord {
            engine,
            window: policy.selected_context,
            chunk: 0,
            shares: BTreeMap::new(),
            snapshot_budget: 0,
            transfer: transfer_words::TransferState::default(),
            parked: park_words::ParkedStore::default(),
            moves: transfer_async_words::AsyncMoves::default(),
            chained: chained_words::ModelChains::default(),
        });
    }
    let window = policy.selected_context;
    if window == 0 {
        return Err(AppleRefusal::MalformedStruct(
            "WorkspacePolicyRepr: a selected context of no positions",
        ));
    }
    let capacity = usize::try_from(window).map_err(|_| AppleRefusal::OutOfRange)?;
    // **ABI 19**: the host sends a prompt pass within the backend's `prefill_chunk_positions`;
    // zero or more is refused, never clamped.
    if policy.prefill_chunk_tokens == 0
        || policy.prefill_chunk_tokens > placement::METAL_PROMPT_PASS
    {
        return Err(AppleRefusal::MalformedStruct(
            "WorkspacePolicyRepr: a prefill chunk of zero, or past the Metal engine's pass of 512",
        ));
    }
    // **The pass and the cache the load's plan chose** (ADR-0050): the plan's pass is at least the
    // policy's cut (set_precision_plan refuses a shorter one), and the engine's buffers are sized
    // for it.
    let pass = model.precision.pass(policy.prefill_chunk_tokens);
    if pass > placement::METAL_PROMPT_PASS {
        return Err(AppleRefusal::MalformedStruct(
            "a precision plan's prompt pass past the Metal engine's pass of 512",
        ));
    }
    let chunk = usize::try_from(pass).map_err(|_| AppleRefusal::OutOfRange)?;
    // **NemoChonk Nano** (schedule class 7) is cut from its planes, read in place from the sealed arena handed to every
    // step: its own passes cut a word's rows, so the plan's pass sizes no buffer of it.
    if model.metadata.schedule_class == crate::model_load::NANO_SCHEDULE_CLASS {
        if model.precision.kv_disk_bytes.is_some() {
            return Err(AppleRefusal::PrecisionRefused(
                "NemoChonk Nano's keys and values stay on the device: the plan's key/value disk tier (kv-disk-store) \
                 holds none of them"
                    .to_owned(),
            ));
        }
        // a pool of seats is fitted beside the prompt pass's rows too
        let asked = model.precision.nano_asked();
        let extra = match asked.units {
            Some(_) => crate::nano_price::units_extra(fit.page, model.nano_units())?,
            None => 0,
        };
        let mut seats = placement::seat_plan(
            policy,
            &placement::shape_repr(&model.metadata.shape),
            fit.free.map(|free| free.saturating_sub(extra)),
            fit.headroom,
            fit.page,
            model.precision.cache,
        )?;
        seats.account_cap = model.precision.account_cap;
        seats.owner = owner;
        let mut engine = PlatformEngine::cut_nano(
            device,
            &model.nano_geometry,
            &model.metadata,
            (weights_base, constants_base),
            &model.arena,
            seats,
            asked,
        )?;
        engine.set_wide_pass(model.precision.offered)?;
        engine.set_suppressed(device, &model.suppressed)?;
        return Ok(EngineRecord {
            engine: with_prompt_int8(engine, model)?,
            window,
            chunk,
            shares: BTreeMap::new(),
            snapshot_budget: 0,
            transfer: transfer_words::TransferState::default(),
            parked: park_words::ParkedStore::default(),
            moves: transfer_async_words::AsyncMoves::default(),
            chained: chained_words::ModelChains::default(),
        });
    }
    // `W` of a ring pool: the policy's own prompt chunk, the rows of one seat's word the host cuts (decision 4)
    let ring_word =
        usize::try_from(policy.prefill_chunk_tokens).map_err(|_| AppleRefusal::OutOfRange)?;
    let policy = &WorkspacePolicyRepr {
        prefill_chunk_tokens: pass,
        ..*policy
    };
    // **The seats and the pool the policy names** (group 15): its seats of its window over a
    // pool sized by its kind ([`placement::seat_plan`]), cut in the plan's cache.
    let mut seats = placement::seat_plan(
        policy,
        &placement::shape_repr(&model.metadata.shape),
        fit.free,
        fit.headroom,
        fit.page,
        model.precision.cache,
    )?;
    // the model's `@budget` caps its own account of the device's budget (ABI 52)
    seats.account_cap = model.precision.account_cap;
    // the pool's account of the device's ledger is this workspace's
    seats.owner = owner;
    // the Stream program's bf16 road keeps its recurrent state in `f32` (ADR-0050 amendment of 2026-12-13)
    seats.recurrent_state_f32 = model.metadata.schedule_class
        == tenta_execution_artifact::STREAM_SCHEDULE_CLASS
        && model.precision.stream_state_f32();
    if seats.window != capacity {
        return Err(AppleRefusal::OutOfRange);
    }
    let mut engine = PlatformEngine::cut(
        device,
        &model.metadata,
        constants,
        weights_base,
        constants_base,
        seats,
        model.arena.stream().map(|stream| &stream.plan),
    )?;
    // the Stream program's wide word, set before the scratch is cut at it (`prompt-pass` `parameters[2]`)
    engine.set_wide_pass(model.precision.offered)?;
    // the pass's kept scratch is cut with the engine, at the plan's pass (the memory contract's C1.3 and C6)
    engine.cut_pass_scratch(device, &placement::shape_repr(&model.metadata.shape), pass)?;
    engine.set_ring_word(ring_word)?;
    engine.set_suppressed(device, &model.suppressed)?;
    engine.touch_arena(device, &model.arena)?;
    let mut engine = with_prompt_int8(engine, model)?;
    // **The key/value disk tier at pool set-up** (role 21, ADR-0069 B3): where the plan names it, the pool's store and
    // the tier's file in the directory group 46 set, before any seat maps a block; a plan that names the tier on a load
    // that set no directory is refused by name, never served without it
    if let Some(disk_bytes) = model.precision.kv_disk_bytes {
        let directory = model.disk_directory.as_deref().ok_or_else(|| {
            AppleRefusal::PrecisionRefused(
                "the plan names the key/value disk tier (kv-disk-store) but the load set no disk directory (group 46)"
                    .to_owned(),
            )
        })?;
        let sealed = model.precision.kv_disk_seal
            == tenta_device::plugin::repr::precision_role::KV_DISK_SEAL_AES_256_GCM;
        engine.attach_disk_store(device, directory, disk_bytes, sealed, chunk)?;
    }
    Ok(EngineRecord {
        engine,
        window,
        chunk,
        shares: BTreeMap::new(),
        snapshot_budget: 0,
        transfer: transfer_words::TransferState::default(),
        parked: park_words::ParkedStore::default(),
        moves: transfer_async_words::AsyncMoves::default(),
        chained: chained_words::ModelChains::default(),
    })
}

/// **The one model resident on `device`**: ABI 10's rule for an executable that names none. No
/// model, or two, is refused: an execute that cannot say which model it is for is never resolved
/// to one.
fn the_one_resident(
    models: &ResidentTable<SealedModel<PlatformBuffer>>,
    device: u64,
) -> AppleResult<u64> {
    let mut found = None;
    for (raw, model) in models.iter() {
        if model.device == device {
            if found.is_some() {
                return Err(AppleRefusal::NoEngine(
                    "this device holds more than one resident model and the execute cannot \
                     name which",
                ));
            }
            found = Some(*raw);
        }
    }
    found.ok_or(AppleRefusal::NoEngine(
        "no model is resident on this device",
    ))
}

/// One step a payload names: the seat (`None` for a `TFS1` payload, which names none), the first
/// position and the tokens.
type StepPayload = (Option<u32>, u64, Vec<u32>);

/// **Reads one step payload**: a `TFS1` payload of exactly `16 + 4n` bytes — the magic, the token
/// count, the first position, then the tokens — or a `TFS2` one of exactly `24 + 4n`, the same
/// header followed by the seat and a reserved zero word (group 15, TF-P02-077 slice S2). Which of
/// the two an executable may send is decided by its model binding, not here.
fn decode_step_payload(bytes: &[u8]) -> AppleResult<StepPayload> {
    let word = |at: usize| {
        bytes
            .get(at..at + 4)
            .and_then(|word| <[u8; 4]>::try_from(word).ok())
            .map(u32::from_le_bytes)
            .ok_or(AppleRefusal::MalformedStepPayload("input header"))
    };
    let (seat, header) = match word(0)? {
        STEP_PAYLOAD_MAGIC => (None, STEP_PAYLOAD_HEADER_BYTES),
        STEP_PAYLOAD_SEAT_MAGIC => {
            if word(STEP_PAYLOAD_SEAT_RESERVED_OFFSET)? != 0 {
                return Err(AppleRefusal::MalformedStepPayload(
                    "input header: a nonzero reserved word",
                ));
            }
            (
                Some(word(STEP_PAYLOAD_SEAT_OFFSET)?),
                STEP_PAYLOAD_SEAT_HEADER_BYTES,
            )
        }
        _ => return Err(AppleRefusal::MalformedStepPayload("input header")),
    };
    let count = usize::try_from(word(4)?)
        .map_err(|_| AppleRefusal::MalformedStepPayload("input token count"))?;
    let first = bytes
        .get(8..16)
        .and_then(|word| <[u8; 8]>::try_from(word).ok())
        .map(u64::from_le_bytes)
        .ok_or(AppleRefusal::MalformedStepPayload("input header"))?;
    let expected = count
        .checked_mul(4)
        .and_then(|words| words.checked_add(header))
        .ok_or(AppleRefusal::MalformedStepPayload("input token count"))?;
    if count == 0 || expected != bytes.len() {
        return Err(AppleRefusal::MalformedStepPayload("input token count"));
    }
    let tokens = (0..count)
        .map(|index| word(header + 4 * index))
        .collect::<AppleResult<_>>()?;
    Ok((seat, first, tokens))
}

#[cfg(test)]
mod event_ledger_tests {
    use super::EventLedger;

    /// **Consecutive retired events are one run**, whatever order they are retired in, and an
    /// outstanding one is its own entry until it is retired.
    ///
    /// **Mutation.** Stop joining a run to the one before or after it: this fails.
    #[test]
    fn retired_events_are_held_as_runs() {
        let mut ledger = EventLedger::default();
        for raw in [10, 11, 13, 12, 14] {
            ledger.retire(raw);
        }
        assert_eq!(ledger.entries(), 1, "10..=14 is one run");
        assert!(ledger.knows(12) && !ledger.knows(9) && !ledger.knows(15));
        ledger.outstanding.insert(15, 2);
        assert_eq!(ledger.entries(), 2);
        ledger.outstanding.remove(&15);
        ledger.retire(15);
        assert_eq!(ledger.entries(), 1, "the retired submission joins the run");
        for raw in 16..1_000 {
            ledger.retire(raw);
        }
        assert_eq!(
            ledger.entries(),
            1,
            "a thousand steps' events are one entry"
        );
    }
}

#[cfg(test)]
mod step_payload_tests {
    use super::{AppleRefusal, decode_step_payload};
    use tenta_device::plugin::repr::{STEP_PAYLOAD_MAGIC, STEP_PAYLOAD_SEAT_MAGIC};

    fn payload(magic: u32, count: u32, first: u64, tokens: &[u32]) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&magic.to_le_bytes());
        bytes.extend_from_slice(&count.to_le_bytes());
        bytes.extend_from_slice(&first.to_le_bytes());
        for token in tokens {
            bytes.extend_from_slice(&token.to_le_bytes());
        }
        bytes
    }

    /// **A `TFS1` payload is read exactly**, its first position and its tokens; **a `TFS2` one
    /// names its seat** (group 15), with its reserved word zero.
    ///
    /// **Mutation.** Accept a payload longer than its header and tokens, read the seat at the wrong
    /// offset, or let a nonzero reserved word through: this fails.
    #[test]
    fn a_step_payload_is_read_exactly_and_a_seat_payload_names_its_seat() {
        let read =
            decode_step_payload(&payload(STEP_PAYLOAD_MAGIC, 3, 512, &[7, 8, 9])).expect("a step");
        assert_eq!(read, (None, 512, vec![7, 8, 9]));
        // `TFS2`: the seat word, a reserved zero, then the tokens.
        let seated = decode_step_payload(&payload(STEP_PAYLOAD_SEAT_MAGIC, 1, 40, &[3, 0, 7]))
            .expect("a seat step");
        assert_eq!(seated, (Some(3), 40, vec![7]));
        for bad in [
            payload(STEP_PAYLOAD_MAGIC, 3, 0, &[7, 8]),
            payload(STEP_PAYLOAD_MAGIC, 2, 0, &[7, 8, 9]),
            payload(STEP_PAYLOAD_MAGIC, 0, 0, &[]),
            payload(0x1234_5678, 1, 0, &[7]),
            payload(STEP_PAYLOAD_SEAT_MAGIC, 1, 0, &[0, 1, 7]),
            payload(STEP_PAYLOAD_SEAT_MAGIC, 2, 0, &[0, 0, 7]),
            vec![0_u8; 4],
        ] {
            assert!(
                matches!(
                    decode_step_payload(&bad),
                    Err(AppleRefusal::MalformedStepPayload(_))
                ),
                "{bad:?}"
            );
        }
    }
}

#[cfg(test)]
mod backend_front_tests {
    use super::*;

    /// A named source is required even for a preferred plan. A corrupt manifest must not
    /// be mistaken for a shape-only price inquiry. The handle deliberately names no device.
    #[test]
    fn nano_prompt_pricing_refuses_bad_manifests_before_touching_the_device() {
        use tenta_core_types::encoding_code::{PLAN_FP16, PLAN_Q8_BLOCKS};
        use tenta_device::plugin::repr::{
            ModelShapeRepr, PrecisionRoleRepr as Role, precision_role as role,
        };
        use tenta_execution_artifact::ExecutionManifest;

        let mut backend = AppleBackend::new();
        let shape = ModelShapeRepr::nemochonk_nano();
        let device = DeviceHandle::new(1, 1);
        for bytes in [&[][..], &[0; 64]] {
            let expected = ExecutionManifest::decode(bytes).expect_err("bad manifest");
            for (format, terms) in [(PLAN_FP16, 1), (PLAN_Q8_BLOCKS, 0)] {
                for requirement in [Role::PREFERRED, Role::REQUIRED] {
                    let plan = [Role::request(
                        role::PROMPT_ACTIVATION,
                        requirement,
                        format,
                        [terms, 0, 0, 0],
                    )];
                    let price = backend
                        .plan_working_set_bytes(device, &shape, 1, 2048, &plan, Some((bytes, &[])))
                        .expect("the manifest is checked before the device");
                    assert_eq!(price.expect_err("bad source"), expected.to_string());
                }
            }
        }
    }

    /// **The report moves by exactly what the backend holds, and memory another process takes after the baseline is
    /// refused by name where the next request is admitted** (ADR-0069 step 2a, slice (d)). The report's free figure is
    /// the device's baseline less the ledger: a held buffer lowers it by its pages and a freed one gives them back, to
    /// the byte. With the device's free figure then stated small (another process's memory, which the baseline cannot
    /// see), the report stands where it was and the allocation is refused `BUSY` with both figures, the room it was
    /// held to in its sentence and `MEMORY` in the device's record.
    #[cfg(all(feature = "apple-gpu", target_arch = "aarch64", target_os = "macos"))]
    #[test]
    #[ignore = "reads the device's shared ledger to the byte: run alone, as the neighbouring baseline test is"]
    fn memory_taken_after_the_baseline_is_refused_by_name_at_the_next_request() {
        let _turn = crate::device_tests::DEVICE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut backend = AppleBackend::new();
        let security = SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        };
        let info = BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: tenta_device::plugin::version::PLUGIN_ABI_VERSION,
            generation: 1,
            security,
        };
        let front = backend.create(&info).expect("the backend incarnation");
        let physical = platform::default_device_facts()
            .expect("the device")
            .registry_id;
        let device = backend
            .open_device(front, physical, security)
            .expect("a device front");
        let free = |backend: &mut AppleBackend| {
            backend
                .placement_capabilities(device)
                .expect("a report")
                .device_free
        };
        let page = platform::page_bytes().expect("the host page");
        let idle = free(&mut backend);
        // the process's library is made at the first allocation; one given back first leaves the readings the buffer's
        let warm = backend.alloc(device, page).expect("a first allocation");
        backend.free(device, warm).expect("given back");
        let before = free(&mut backend);
        assert!(before <= idle, "the report never rises with a holding");
        let held = backend.alloc(device, 5 * page + 1).expect("a buffer");
        assert_eq!(
            before - free(&mut backend),
            6 * page,
            "the report falls by the buffer's pages, exactly"
        );
        backend.free(device, held).expect("freed");
        assert_eq!(free(&mut backend), before, "and gives them back");
        // another process takes the memory after the baseline: the device can give sixteen pages
        let room = 16 * page;
        let stated = crate::device::refusals::refuse_from(usize::MAX, room);
        assert_eq!(
            free(&mut backend),
            before,
            "the report is the baseline less the ledger: it does not see it"
        );
        let refusal = backend
            .alloc(device, 64 << 20)
            .expect_err("a buffer past what the device can give now");
        // the room is the stated figure less the ledger's promise for the control tables
        let charge = planned_control_charge(page).expect("a charge");
        assert_eq!(
            refusal,
            AppleRefusal::OutOfDeviceMemory {
                charged: 64 << 20,
                free: room.saturating_sub(charge),
            }
        );
        assert_eq!(refusal.status(), Status::BUSY);
        let record = tenta_device::plugin::refusal::record_of(&refusal).expect("a reason");
        assert_eq!(
            record.code,
            tenta_device::plugin::repr::RefusalReasonRepr::MEMORY
        );
        assert_eq!(
            record.text(),
            Some(
                format!(
                    "an allocation charged {} bytes exceeds the {} bytes the device's working set has free",
                    64_u64 << 20,
                    room.saturating_sub(charge)
                )
                .as_str()
            )
        );
        drop(stated);
        // the memory is back: the same request is served
        let again = backend
            .alloc(device, 64 << 20)
            .expect("served once the room is back");
        backend.free(device, again).expect("freed");
        assert_eq!(free(&mut backend), before);
    }

    #[cfg(all(feature = "apple-gpu", target_arch = "aarch64", target_os = "macos"))]
    #[test]
    #[ignore = "requires the Apple GPU with this test's single Apple backend incarnation"]
    fn two_device_fronts_keep_one_physical_baseline_and_one_control_charge() {
        let _turn = crate::device_tests::DEVICE
            .lock()
            .expect("the isolated device turn");
        let mut backend = AppleBackend::new();
        let security = SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        };
        let info = BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: tenta_device::plugin::version::PLUGIN_ABI_VERSION,
            generation: 1,
            security,
        };
        let front = backend.create(&info).expect("the backend incarnation");
        let physical = platform::default_device_facts()
            .expect("the M4")
            .registry_id;
        let first = backend
            .open_device(front, physical, security)
            .expect("first front");
        let read = |backend: &AppleBackend, device, phase| {
            let record = backend.record(device).expect("the live device front");
            let c = backend.control_charge(platform::page_bytes().expect("the host page"));
            let l = record.device.owned_allocated_bytes();
            let m = record.device.allocated_bytes();
            let now = placement::report(&backend.figures(record))
                .expect("independent room")
                .device_free;
            let ledger = placement::ledger(record.opened_with, now, (0, 0), 0, l + c);
            ledger
                .admit(0)
                .expect("the exact cumulative ownership ledger");
            eprintln!(
                "two-front {phase} baseline={} SDK_M={m} owned_L={l} control_C={c} owned_total={} card_now={now} unaccounted={}",
                record.opened_with,
                l + c,
                ledger.unaccounted
            );
            (record.opened_with, l, c)
        };
        let initial = read(&backend, first, "first_open");
        let promised_before = backend
            .record(first)
            .expect("the live device front")
            .device
            .promised();
        assert_eq!((initial.1, initial.2), (0, 0));
        backend
            .placement_capabilities(first)
            .expect("prepared global controls");
        let page = platform::page_bytes().expect("the host page");
        let a = backend.alloc(first, 4 * page).expect("first owned buffer");
        let held = read(&backend, first, "first_held");
        assert_eq!(held.1, 4 * page);
        assert!(held.2 > 0);
        // **the tables' charge is a promise of the device's ledger** (ADR-0069 step 2a), there from their preparation
        // and off the room every admission is held to
        let promised = backend
            .record(first)
            .expect("the live device front")
            .device
            .promised();
        assert_eq!(
            promised - promised_before,
            held.2,
            "preparing the tables promised exactly their charge"
        );
        let second = backend
            .open_device(front, physical, security)
            .expect("second front");
        backend
            .placement_capabilities(second)
            .expect("existing controls");
        assert_eq!(read(&backend, second, "second_open"), held);
        let b = backend
            .alloc(second, 2 * page)
            .expect("second owned buffer");
        let both = read(&backend, second, "both_held");
        assert_eq!(both, (initial.0, 6 * page, held.2));
        backend.free(first, a).expect("first real buffer drop");
        backend.close_device(first).expect("first front close");
        let remaining = read(&backend, second, "first_close");
        assert_eq!(remaining, (initial.0, 2 * page, held.2));
        backend.free(second, b).expect("second real buffer drop");
        assert_eq!(
            read(&backend, second, "last_buffer_drop"),
            (initial.0, 0, held.2)
        );
        backend.close_device(second).expect("last front close");
        backend.destroy(front).expect("last backend drops controls");
        assert_eq!(backend.resident_control_backings(), [0; 6]);
        assert_eq!(backend.physical_baseline, None);
    }

    #[test]
    fn backend_fronts_share_one_generation_and_retire_independently() {
        let mut backend = AppleBackend::new();
        let mut info = BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: tenta_device::plugin::version::PLUGIN_ABI_VERSION,
            generation: 7,
            security: SecurityEnvelope {
                security_context: 1,
                tenant: 1,
            },
        };
        let first = backend.create(&info).expect("first front");
        let second = backend.create(&info).expect("second front");
        assert_ne!(first, second);
        info.generation = 8;
        assert!(matches!(
            backend.create(&info),
            Err(AppleRefusal::StillHeld(AppleHandleKind::Backend))
        ));
        assert!(matches!(
            backend.set_lifecycle_phase(first, LifecyclePhase::Draining),
            Err(AppleRefusal::StillHeld(AppleHandleKind::Backend))
        ));
        assert_eq!(backend.phase(), LifecyclePhase::Active);
        backend.destroy(first).expect("first retired");
        assert!(backend.backend_raw(first).is_err());
        assert_eq!(
            backend.backend_raw(second).expect("second still lives"),
            second.0.raw
        );
        backend.destroy(second).expect("second retired");
        assert!(backend.backends.is_empty());
        let next = backend.create(&info).expect("next incarnation");
        assert_eq!(next.generation(), 8);
    }
}

/// **The window a workspace serves**: the window its engine was cut for, held to the longest input an encoding engine
/// takes (`encode_window`: one pass for an encoder that reads an input whole, the positions its pool holds for one
/// whose long inputs run as several passes; zero for an engine with no encode path, which serves its window).
fn served_window_of(window: u64, longest_input: usize) -> u64 {
    if longest_input == 0 {
        window
    } else {
        window.min(u64::try_from(longest_input).unwrap_or(u64::MAX))
    }
}

/// **An encoder serves the longest input it takes** (ABI 9's `served_window`, which the host pins and refuses past by
/// name): a bidirectional encoder of a 131,072 window and one 8,192-row pass serves 8,192; a causal one whose pool
/// holds 15,136 positions of a 40,960 window serves 15,136; a decoder (no encode path) serves its window.
#[test]
fn an_encoder_serves_the_longest_input_it_takes() {
    assert_eq!(served_window_of(131_072, 8_192), 8_192);
    assert_eq!(served_window_of(40_960, 15_136), 15_136);
    assert_eq!(served_window_of(40_960, 40_960), 40_960);
    assert_eq!(served_window_of(4_096, 8_192), 4_096);
    assert_eq!(served_window_of(32_768, 0), 32_768);
}
