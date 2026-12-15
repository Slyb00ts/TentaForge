// =============================================================================
// File: executor.rs
// Description: The NVIDIA plugin's state: backend, devices, allocations, queues, events, the
//              completion callback and the lifecycle, and the rules each is refused by. No
//              pointers here (that is `tables.rs`) and no driver calls (that is `card.rs`).
// Example: backend.alloc(device, 4096)?
// =============================================================================

//! A C plugin's context lives behind its own handles and its functions capture nothing, so the
//! state is one process-global behind a mutex ([`backend`]), the way a C library's would be.
//!
//! The state is generic over [`CardPort`]: the plugin runs over [`DriverCards`], and the tests run
//! the same bookkeeping over host memory, so every rule that does not need a card is tested on a
//! machine without one.
//!
//! The rules follow the CPU backend's base groups, which are this ABI's reference for a backend
//! whose work completes inside its own call: a handle is resolved against the live generation
//! before use; a submission is admitted against the security envelope its device was opened
//! under, deduplicated by identity and answered with a complete event; `cancel_event` refuses
//! because nothing is ever in flight; `residency` answers a complete event for an allocation this
//! device owns (device memory from `cuMemAlloc` is always resident); `import_external_memory`
//! refuses because no shared address space is declared.
//!
//! One card per device entry. The physical id of card `n` (CUDA ordinal `n`) is `n + 1`, because
//! the ABI refuses a physical id of zero. Every device handle on one card shares one opened card,
//! so this process takes the card's lock once; another process holding the card is refused `BUSY`.

use crate::plugin::capability;
use crate::plugin::card::{CardPort, DriverCards};
use crate::plugin::error::{NvidiaHandleKind, NvidiaIdentityDefect, NvidiaRefusal, NvidiaResult};
use crate::plugin::identity;
use crate::plugin::placement;
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, OnceLock};
use tenta_device::plugin::api::{
    BackendCreateInfo, CapabilityBlobRepr, CoreCompletionCallback, DeviceEntryRepr, HealthRepr,
    OpenedDeviceIdentityReport,
};
use tenta_device::plugin::error::ActiveResource;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::lifecycle::{BackendLifecycle, LifecyclePhase};
use tenta_device::plugin::repr::{
    BackendHandle, BackendSubmitIdentity, CacheEncodingRowRepr, ContentHashRepr, DeviceHandle,
    EventHandle, KvBlockBytesRepr, ModelShapeRepr, OperationAttemptKeyRepr,
    PlacementCapabilitiesRepr, QueueHandle, SecurityEnvelope, WorkingSetRepr,
};
use tenta_device::plugin::status::Status;

/// The adapter path every device entry of this backend names.
pub(crate) const NVIDIA_ADAPTER_PATH_KIND: &[u8] = b"cuda-driver";
/// The version of that adapter path.
const NVIDIA_ADAPTER_PATH_VERSION: u32 = 1;
/// The most allocation rows (live and retired) this plugin keeps; a retired row only refuses a
/// released handle and holds no device memory.
const NVIDIA_ALLOCATION_ROWS: usize = 1024;

/// The live allocations the card's ordinary account admits: the allocation rows (a freed row is retired before a new one
/// is taken, so the live allocations never pass them).
fn ordinary_rows() -> u32 {
    u32::try_from(NVIDIA_ALLOCATION_ROWS).unwrap_or(u32::MAX)
}

/// The bytes one allocation of the card's ordinary account may take: no bound of the account's own, since the word checks
/// the card's largest allocation first.
const ORDINARY_MOST: u64 = u64::MAX;

/// The part of a submit identity that says *which submission*: the fields
/// `BackendSubmitIdentity::same_submission` compares, owned, and the device it was submitted on,
/// since every device's executor numbers its own intents (two replicas of one model on two cards
/// submit equal identities).
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct NvidiaSubmissionKey {
    device: u64,
    intent: u64,
    snapshot: ContentHashRepr,
    attempt: OperationAttemptKeyRepr,
    security: SecurityEnvelope,
}

impl NvidiaSubmissionKey {
    const fn of(device: u64, identity: &BackendSubmitIdentity) -> Self {
        Self {
            device,
            intent: identity.submission_intent,
            snapshot: identity.snapshot_hash,
            attempt: identity.attempt,
            security: identity.security,
        }
    }
}

struct DeviceRecord {
    physical: u64,
    security: SecurityEnvelope,
}

struct AllocationRecord<B> {
    device: u64,
    bytes: usize,
    /// The bytes the card's ordinary account holds for it (its granted bytes), given back when it is freed.
    charged: u64,
    /// `None` once freed: the row refuses the released handle without holding memory.
    buffer: Option<B>,
}

struct QueueRecord {
    device: u64,
}

#[derive(Clone, Copy)]
struct EventRecord {
    complete: bool,
    retired: bool,
}

/// Everything this plugin owns.
pub(crate) struct NvidiaBackend<P: CardPort> {
    port: P,
    generation: u64,
    next_raw: u64,
    lifecycle: BackendLifecycle,
    /// The fronts created on this incarnation: a host creates one for its device probe and one a model is
    /// loaded through, both over this one state.
    backends: std::collections::BTreeSet<u64>,
    /// The probe list, built once on the first probe and never mutated after: `probe` hands out a
    /// descriptor over it that stays valid until `free_device_list`.
    probe_list: Option<Vec<DeviceEntryRepr>>,
    outstanding_device_lists: usize,
    /// The opened cards, by physical id, each shared by every device handle on it.
    cards: BTreeMap<u64, P::Card>,
    devices: BTreeMap<u64, DeviceRecord>,
    allocations: BTreeMap<u64, AllocationRecord<P::Buffer>>,
    queues: BTreeMap<u64, QueueRecord>,
    events: BTreeMap<u64, EventRecord>,
    /// Every answered submission: its key, its event and the output bytes it wrote (zero for a
    /// plain submit), which a replay answers again.
    submissions: Vec<(NvidiaSubmissionKey, u64, u64)>,
    callback: Option<CoreCompletionCallback>,
    callback_context: u64,
    delivered: Vec<NvidiaSubmissionKey>,
    pending: Option<(CoreCompletionCallback, u32)>,
    last_callback_status: Option<Status>,
}

/// The physical id of CUDA ordinal `ordinal`.
const fn physical_of(ordinal: u32) -> u64 {
    ordinal as u64 + 1
}

/// The CUDA ordinal of a physical id this backend listed.
fn ordinal_of(physical: u64) -> Option<u32> {
    physical.checked_sub(1).and_then(|n| u32::try_from(n).ok())
}

fn entry_of(ordinal: u32) -> DeviceEntryRepr {
    let mut kind = [0_u8; 32];
    kind[..NVIDIA_ADAPTER_PATH_KIND.len()].copy_from_slice(NVIDIA_ADAPTER_PATH_KIND);
    DeviceEntryRepr {
        physical_device: physical_of(ordinal),
        adapter_instance: 1,
        adapter_path_kind: kind,
        adapter_path_kind_len: NVIDIA_ADAPTER_PATH_KIND.len() as u32,
        adapter_path_version: NVIDIA_ADAPTER_PATH_VERSION,
    }
}

impl<P: CardPort> NvidiaBackend<P> {
    /// Admits an execution's identity against its device and says whether the submission was already answered.
    pub(crate) fn begin_execution(
        &mut self,
        owner: u64,
        identity: &BackendSubmitIdentity,
    ) -> NvidiaResult<ExecutionStart> {
        self.admit_call(GroupFunction::Execute)?;
        self.admit_identity(owner, identity)?;
        let key = NvidiaSubmissionKey::of(owner, identity);
        match self.submissions.iter().find(|(seen, _, _)| *seen == key) {
            Some((_, existing, written)) => Ok(ExecutionStart::Replay(
                EventHandle::new(*existing, self.generation),
                *written,
            )),
            None => Ok(ExecutionStart::Fresh(key)),
        }
    }

    /// Records a finished execution under its key with the output bytes it wrote and answers its
    /// (complete) event.
    pub(crate) fn finish_execution(
        &mut self,
        key: NvidiaSubmissionKey,
        written: u64,
    ) -> EventHandle {
        let (raw, generation) = self.raw();
        self.events.insert(
            raw,
            EventRecord {
                complete: true,
                retired: true,
            },
        );
        self.submissions.push((key, raw, written));
        EventHandle::new(raw, generation)
    }

    pub(crate) fn new(port: P) -> Self {
        Self {
            port,
            generation: 0,
            next_raw: 1,
            lifecycle: BackendLifecycle::active(),
            backends: std::collections::BTreeSet::new(),
            probe_list: None,
            outstanding_device_lists: 0,
            cards: BTreeMap::new(),
            devices: BTreeMap::new(),
            allocations: BTreeMap::new(),
            queues: BTreeMap::new(),
            events: BTreeMap::new(),
            submissions: Vec::new(),
            callback: None,
            callback_context: 0,
            delivered: Vec::new(),
            pending: None,
            last_callback_status: None,
        }
    }

    fn raw(&mut self) -> (u64, u64) {
        let raw = self.next_raw;
        self.next_raw = self.next_raw.saturating_add(1);
        (raw, self.generation)
    }

    /// Whether this phase serves a call of this function's kind, by the ABI's own classification.
    fn admit_call(&self, function: GroupFunction) -> NvidiaResult<()> {
        if self.lifecycle.phase().admits(function.draining_admission()) {
            return Ok(());
        }
        Err(NvidiaRefusal::NotAcceptingWork(self.lifecycle.phase()))
    }

    fn admit(&mut self, kind: ActiveResource) -> NvidiaResult<()> {
        let phase = self.lifecycle.phase();
        if !phase.accepts_work() {
            return Err(NvidiaRefusal::NotAcceptingWork(phase));
        }
        self.lifecycle
            .admit(kind)
            .map_err(|_| NvidiaRefusal::NotAcceptingWork(phase))
    }

    fn retire(&mut self, kind: ActiveResource) {
        // The counters are this backend's own; retiring what was never admitted is a defect of
        // this file that its tests catch, not a refusal to report through C.
        let _ = self.lifecycle.retire(kind);
    }

    fn resolve<T>(
        handle_generation: u64,
        live: u64,
        kind: NvidiaHandleKind,
        found: Option<T>,
    ) -> NvidiaResult<T> {
        if handle_generation != live {
            return Err(NvidiaRefusal::StaleGeneration {
                expected: live,
                observed: handle_generation,
            });
        }
        found.ok_or(NvidiaRefusal::UnknownHandle(kind))
    }

    fn backend_raw(&self, backend: BackendHandle) -> NvidiaResult<u64> {
        let owner = self
            .backends
            .contains(&backend.0.raw)
            .then_some(backend.0.raw);
        Self::resolve(
            backend.generation(),
            self.generation,
            NvidiaHandleKind::Backend,
            owner,
        )
    }

    fn device_raw(&self, device: DeviceHandle) -> NvidiaResult<u64> {
        let found = self
            .devices
            .contains_key(&device.0.raw)
            .then_some(device.0.raw);
        let raw = Self::resolve(
            device.generation(),
            self.generation,
            NvidiaHandleKind::Device,
            found,
        )?;
        crate::plugin::reason::set_current(raw);
        Ok(raw)
    }

    fn device_card(&self, raw: u64) -> NvidiaResult<&P::Card> {
        self.devices
            .get(&raw)
            .and_then(|record| self.cards.get(&record.physical))
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Device))
    }

    fn live_allocation(&self, owner: u64, allocation: u64) -> NvidiaResult<(&P::Buffer, usize)> {
        self.allocations
            .get(&allocation)
            .filter(|record| record.device == owner)
            .and_then(|record| record.buffer.as_ref().map(|buffer| (buffer, record.bytes)))
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Allocation))
    }

    fn completed_event(&mut self) -> EventHandle {
        let (raw, generation) = self.raw();
        self.events.insert(
            raw,
            EventRecord {
                complete: true,
                retired: true,
            },
        );
        EventHandle::new(raw, generation)
    }

    // ---- lifecycle ------------------------------------------------------------------------------

    #[cfg(test)]
    pub(crate) fn phase(&self) -> LifecyclePhase {
        self.lifecycle.phase()
    }

    #[cfg(test)]
    pub(crate) fn held(&self, kind: ActiveResource) -> usize {
        self.lifecycle.held().count(kind)
    }

    /// Moves the backend to a phase the core named. `Active` is where a backend starts and is
    /// refused; a phase out of order is refused by the lifecycle itself.
    pub(crate) fn set_lifecycle_phase(
        &mut self,
        backend: BackendHandle,
        phase: LifecyclePhase,
    ) -> NvidiaResult<()> {
        self.backend_raw(backend)?;
        let out_of_order = |_| NvidiaRefusal::LifecycleOutOfOrder;
        match phase {
            LifecyclePhase::Draining => self.lifecycle.begin_draining().map_err(out_of_order),
            LifecyclePhase::Quiesced => {
                if let Some((held, _)) = self.lifecycle.held().first_held() {
                    return Err(NvidiaRefusal::StillHeldResource(held));
                }
                self.lifecycle.quiesce().map_err(out_of_order)
            }
            LifecyclePhase::Released => {
                self.lifecycle.release_devices().map_err(out_of_order)?;
                self.release_everything_opened();
                Ok(())
            }
            LifecyclePhase::Detached => {
                if self.outstanding_device_lists > 0 {
                    return Err(NvidiaRefusal::StillHeld(NvidiaHandleKind::Device));
                }
                self.lifecycle.detach().map_err(out_of_order)
            }
            // `Active`, and any phase a later ABI adds: this build cannot know what it would owe.
            _ => Err(NvidiaRefusal::LifecycleOutOfOrder),
        }
    }

    /// Drops every allocation, queue, device handle and opened card. Dropping a buffer frees its
    /// device memory; dropping the last holder of a card releases its context and its lock.
    fn release_everything_opened(&mut self) {
        self.allocations.clear();
        self.queues.clear();
        self.devices.clear();
        self.cards.clear();
    }

    // ---- core -----------------------------------------------------------------------------------

    /// Creates the backend, once per incarnation.
    pub(crate) fn create(&mut self, info: &BackendCreateInfo) -> NvidiaResult<BackendHandle> {
        self.admit_call(GroupFunction::Create)?;
        if !self.backends.is_empty() && u64::from(info.generation) != self.generation {
            return Err(NvidiaRefusal::StillHeld(NvidiaHandleKind::Backend));
        }
        if info.struct_size != std::mem::size_of::<BackendCreateInfo>() {
            return Err(NvidiaRefusal::MalformedStruct("BackendCreateInfo"));
        }
        if info.abi_version != tenta_device::plugin::version::PLUGIN_ABI_VERSION {
            return Err(NvidiaRefusal::MalformedStruct(
                "BackendCreateInfo.abi_version",
            ));
        }
        if info.security.security_context == 0 || info.security.tenant == 0 {
            return Err(NvidiaRefusal::Identity(
                NvidiaIdentityDefect::SecurityContext,
            ));
        }
        self.generation = u64::from(info.generation);
        let (raw, generation) = self.raw();
        self.backends.insert(raw);
        Ok(BackendHandle::new(raw, generation))
    }

    /// Destroys the backend, refusing while a device list it handed out is still held.
    pub(crate) fn destroy(&mut self, backend: BackendHandle) -> NvidiaResult<()> {
        self.backend_raw(backend)?;
        if self.outstanding_device_lists > 0 {
            return Err(NvidiaRefusal::StillHeld(NvidiaHandleKind::Device));
        }
        self.backends.remove(&backend.0.raw);
        if self.backends.is_empty() {
            self.release_everything_opened();
            self.events.clear();
        }
        Ok(())
    }

    /// The cards of this machine, one entry per CUDA ordinal, over a buffer this plugin owns.
    pub(crate) fn probe(&mut self, backend: BackendHandle) -> NvidiaResult<&[DeviceEntryRepr]> {
        self.backend_raw(backend)?;
        if self.probe_list.is_none() {
            let count = self.port.device_count()?;
            self.probe_list = Some((0..count).map(entry_of).collect());
        }
        self.outstanding_device_lists = self.outstanding_device_lists.saturating_add(1);
        Ok(self.probe_list.as_deref().unwrap_or(&[]))
    }

    /// Gives a device list back; until every list is back the backend may not be detached.
    pub(crate) fn free_device_list(&mut self, backend: BackendHandle) -> NvidiaResult<()> {
        self.backend_raw(backend)?;
        self.outstanding_device_lists = self.outstanding_device_lists.saturating_sub(1);
        Ok(())
    }

    /// Opens one card under one security envelope. The card is opened on the first handle of its
    /// physical id and shared by the later ones.
    pub(crate) fn open_device(
        &mut self,
        backend: BackendHandle,
        physical: u64,
        security: SecurityEnvelope,
    ) -> NvidiaResult<DeviceHandle> {
        self.admit_call(GroupFunction::OpenDevice)?;
        self.backend_raw(backend)?;
        if security.security_context == 0 || security.tenant == 0 {
            return Err(NvidiaRefusal::Identity(
                NvidiaIdentityDefect::SecurityContext,
            ));
        }
        let ordinal =
            ordinal_of(physical).ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Device))?;
        if !self.cards.contains_key(&physical) {
            if ordinal >= self.port.device_count()? {
                return Err(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Device));
            }
            let card = self.port.open(ordinal)?;
            // `predicates_of` declared memory caps on this backend's word that every card it
            // opens has memory; a card that reports none is not served.
            if P::facts(&card).total_memory == 0 {
                return Err(NvidiaRefusal::OutOfDeviceMemory);
            }
            self.cards.insert(physical, card);
        }
        let (raw, generation) = self.raw();
        self.devices
            .insert(raw, DeviceRecord { physical, security });
        crate::plugin::reason::clear(raw);
        Ok(DeviceHandle::new(raw, generation))
    }

    /// Closes a device handle, refusing while anything of it is still open. The card is released
    /// with its last handle.
    pub(crate) fn close_device(&mut self, device: DeviceHandle) -> NvidiaResult<()> {
        let raw = self.device_raw(device)?;
        if self.queues.values().any(|queue| queue.device == raw) {
            return Err(NvidiaRefusal::StillHeld(NvidiaHandleKind::Queue));
        }
        let mut live = self
            .allocations
            .iter()
            .filter(|(_, row)| row.device == raw && row.buffer.is_some());
        if let Some((handle, row)) = live.next() {
            return Err(NvidiaRefusal::DeviceAllocationLive {
                allocation: *handle,
                bytes: row.bytes,
                live: 1 + live.count(),
            });
        }
        if self.callback.is_some() {
            // Chapter 34 refuses an unload while a callback is registered.
            return Err(NvidiaRefusal::StillHeld(NvidiaHandleKind::Device));
        }
        if let Some(record) = self.devices.remove(&raw)
            && !self
                .devices
                .values()
                .any(|other| other.physical == record.physical)
        {
            self.cards.remove(&record.physical);
        }
        crate::plugin::reason::clear(raw);
        Ok(())
    }

    /// The descriptor of one device.
    pub(crate) fn descriptor(&self, device: DeviceHandle) -> NvidiaResult<DeviceEntryRepr> {
        let raw = self.device_raw(device)?;
        self.devices
            .get(&raw)
            .and_then(|record| ordinal_of(record.physical))
            .map(entry_of)
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Device))
    }

    /// What this device declares, as the bitset the registry admitted.
    pub(crate) fn capabilities(
        &self,
        device: DeviceHandle,
        predicates: u64,
        compliance_scopes: u32,
    ) -> NvidiaResult<CapabilityBlobRepr> {
        self.device_raw(device)?;
        Ok(CapabilityBlobRepr {
            struct_size: std::mem::size_of::<CapabilityBlobRepr>(),
            predicates,
            compliance_scopes,
            reserved: 0,
        })
    }

    /// The PCI address of the opened card (ADR-0031).
    pub(crate) fn opened_device_identity(
        &self,
        device: DeviceHandle,
    ) -> NvidiaResult<OpenedDeviceIdentityReport> {
        self.admit_call(GroupFunction::GetOpenedDeviceIdentity)?;
        let raw = self.device_raw(device)?;
        identity::report_from_facts(&P::facts(self.device_card(raw)?))
    }

    // ---- placement capabilities (ADR-0039, group 18) ----------------------------------------------

    /// The card's tiers, granule, headroom and the block and pass the engine uses.
    pub(crate) fn placement_capabilities(
        &self,
        device: DeviceHandle,
    ) -> NvidiaResult<PlacementCapabilitiesRepr> {
        self.admit_call(GroupFunction::GetPlacementCapabilities)?;
        let raw = self.device_raw(device)?;
        placement::report(&P::facts(self.device_card(raw)?))
    }

    /// The cache pairs the engine holds.
    pub(crate) fn cache_encodings(
        &self,
        device: DeviceHandle,
    ) -> NvidiaResult<CacheEncodingRowRepr> {
        self.admit_call(GroupFunction::GetCacheEncodings)?;
        self.device_raw(device)?;
        Ok(placement::cache_encodings())
    }

    /// What one pool block costs for a shape.
    pub(crate) fn kv_block_bytes(
        &self,
        device: DeviceHandle,
        shape: &ModelShapeRepr,
        key_encoding: u32,
        value_encoding: u32,
    ) -> NvidiaResult<KvBlockBytesRepr> {
        self.admit_call(GroupFunction::GetKvBlockBytes)?;
        let raw = self.device_raw(device)?;
        let facts = P::facts(self.device_card(raw)?);
        placement::kv_block_bytes(
            shape,
            key_encoding,
            value_encoding,
            placement::gemma4_codes_built(Some(facts.compute_capability)),
        )
    }

    /// The working set of the engine that runs a shape.
    pub(crate) fn working_set_bytes(
        &self,
        device: DeviceHandle,
        shape: &ModelShapeRepr,
        seats: u64,
        positions: u64,
        chunk_tokens: u64,
    ) -> NvidiaResult<WorkingSetRepr> {
        self.admit_call(GroupFunction::WorkingSetBytes)?;
        let raw = self.device_raw(device)?;
        let facts = P::facts(self.device_card(raw)?);
        placement::working_set(
            shape,
            seats,
            positions,
            chunk_tokens,
            Some(facts.total_memory),
            Some(facts.compute_capability),
            facts.integrated,
        )
    }

    // ---- telemetry and health -------------------------------------------------------------------

    /// Whether the device is alive: the one telemetry answer that may not be empty.
    pub(crate) fn health(&self, device: DeviceHandle) -> NvidiaResult<HealthRepr> {
        self.device_raw(device)?;
        Ok(HealthRepr {
            struct_size: std::mem::size_of::<HealthRepr>(),
            healthy: u32::from(self.lifecycle.phase().accepts_work()),
            incarnation: self.generation,
            reset_count: 0,
        })
    }

    /// What this backend was told to do to its own answers: nothing. No environment variable
    /// here drops, narrows or reorders work.
    pub(crate) fn wrong_answer_declaration(
        &self,
        device: DeviceHandle,
    ) -> NvidiaResult<(bool, Vec<&'static str>)> {
        self.admit_call(GroupFunction::WrongAnswerProbes)?;
        self.device_raw(device)?;
        Ok((false, Vec::new()))
    }

    /// Accepts a subscription for a device that exists. This backend publishes no lifecycle
    /// events of its own; the ABI calls a subscription new work, so draining refuses it.
    pub(crate) fn subscribe_events(&self, device: DeviceHandle) -> NvidiaResult<()> {
        self.admit_call(GroupFunction::SubscribeEvents)?;
        self.device_raw(device).map(|_| ())
    }

    // ---- memory ---------------------------------------------------------------------------------

    /// Allocates `bytes` of device memory on the device's card.
    pub(crate) fn alloc(&mut self, device: DeviceHandle, bytes: u64) -> NvidiaResult<u64> {
        self.admit_call(GroupFunction::Alloc)?;
        let owner = self.device_raw(device)?;
        if bytes == 0 {
            return Err(NvidiaRefusal::Empty);
        }
        let card = self.device_card(owner)?;
        if bytes > capability::card_limits(&P::facts(card)).max_allocation_bytes {
            return Err(NvidiaRefusal::AllocationBeyondCard);
        }
        let length = usize::try_from(bytes).map_err(|_| NvidiaRefusal::TooLarge)?;
        if self.allocations.len() >= NVIDIA_ALLOCATION_ROWS {
            let retired = self
                .allocations
                .iter()
                .find(|(_, row)| row.buffer.is_none())
                .map(|(&raw, _)| raw)
                .ok_or(NvidiaRefusal::AllocationRowsFull)?;
            self.allocations.remove(&retired);
        }
        let card = self.device_card(owner)?;
        // the card's ordinary account holds the allocation's granted bytes from its map to its free (ADR-0069 step 2a);
        // its rows and its bound are this word's own, checked above
        let account = P::ordinary_account(card, ordinary_rows(), ORDINARY_MOST);
        let grant = match account.map(|account| account.request(bytes)) {
            Some(Ok(grant)) => Some(grant),
            Some(Err(_)) => return Err(NvidiaRefusal::AllocationRowsFull),
            None => None,
        };
        let buffer = match P::alloc(card, length) {
            Ok(buffer) => buffer,
            Err(refusal) => {
                if let (Some(account), Some(grant)) = (account, grant) {
                    account.cancelled(grant);
                }
                return Err(refusal);
            }
        };
        let charged = match (account, grant) {
            (Some(account), Some(grant)) => {
                let bytes = grant.bytes();
                account.mapped(grant);
                bytes
            }
            _ => 0,
        };
        let (raw, _) = self.raw();
        self.allocations.insert(
            raw,
            AllocationRecord {
                device: owner,
                bytes: length,
                charged,
                buffer: Some(buffer),
            },
        );
        Ok(raw)
    }

    /// Frees one allocation, zeroing it first so nothing that comes later can read what it held.
    /// A zeroing the card refused keeps the allocation, so it can be freed again.
    pub(crate) fn free(&mut self, device: DeviceHandle, allocation: u64) -> NvidiaResult<()> {
        let owner = self.device_raw(device)?;
        let (buffer, _) = self.live_allocation(owner, allocation)?;
        P::zero(buffer)?;
        // the card is resolved before the charge is taken, so a charge never leaves its record unrefunded
        self.device_card(owner)?;
        let mut charged = 0;
        if let Some(record) = self.allocations.get_mut(&allocation) {
            record.buffer = None;
            charged = std::mem::take(&mut record.charged);
        }
        if charged > 0
            && let Some(account) =
                P::ordinary_account(self.device_card(owner)?, ordinary_rows(), ORDINARY_MOST)
        {
            account.unmapped(charged);
        }
        Ok(())
    }

    /// Copies the first `bytes` bytes of one allocation into another of the same device.
    pub(crate) fn copy(
        &mut self,
        device: DeviceHandle,
        from: u64,
        to: u64,
        bytes: u64,
    ) -> NvidiaResult<EventHandle> {
        self.admit_call(GroupFunction::Copy)?;
        let owner = self.device_raw(device)?;
        let length = usize::try_from(bytes).map_err(|_| NvidiaRefusal::TooLarge)?;
        let (source, source_bytes) = self.live_allocation(owner, from)?;
        let (target, target_bytes) = self.live_allocation(owner, to)?;
        if length > source_bytes || length > target_bytes {
            return Err(NvidiaRefusal::TooLarge);
        }
        if from != to && length > 0 {
            P::copy(target, source, length)?;
        }
        Ok(self.completed_event())
    }

    /// The range `offset..offset + len` of a live allocation, or the refusal.
    fn range(&self, owner: u64, allocation: u64, offset: u64, len: usize) -> NvidiaResult<usize> {
        let (_, bytes) = self.live_allocation(owner, allocation)?;
        let start = usize::try_from(offset).map_err(|_| NvidiaRefusal::TooLarge)?;
        match start.checked_add(len) {
            Some(end) if end <= bytes => Ok(start),
            _ => Err(NvidiaRefusal::TooLarge),
        }
    }

    /// Copies host bytes into one allocation; the slice is not kept past the call.
    pub(crate) fn copy_from_host(
        &mut self,
        device: DeviceHandle,
        allocation: u64,
        offset: u64,
        source: &[u8],
    ) -> NvidiaResult<EventHandle> {
        self.admit_call(GroupFunction::CopyFromHost)?;
        let owner = self.device_raw(device)?;
        let start = self.range(owner, allocation, offset, source.len())?;
        let (buffer, _) = self.live_allocation(owner, allocation)?;
        P::write(buffer, start, source)?;
        Ok(self.completed_event())
    }

    /// Copies bytes out of one allocation into host memory the caller owns.
    pub(crate) fn copy_to_host(
        &mut self,
        device: DeviceHandle,
        allocation: u64,
        offset: u64,
        destination: &mut [u8],
    ) -> NvidiaResult<EventHandle> {
        self.admit_call(GroupFunction::CopyToHost)?;
        let owner = self.device_raw(device)?;
        let start = self.range(owner, allocation, offset, destination.len())?;
        let (buffer, _) = self.live_allocation(owner, allocation)?;
        P::read(buffer, start, destination)?;
        Ok(self.completed_event())
    }

    /// Device memory from `cuMemAlloc` is always resident on its card, so the answer for an
    /// allocation this device owns is an event that is already complete.
    pub(crate) fn residency(
        &mut self,
        device: DeviceHandle,
        allocation: u64,
    ) -> NvidiaResult<EventHandle> {
        self.admit_call(GroupFunction::Residency)?;
        let owner = self.device_raw(device)?;
        self.live_allocation(owner, allocation)?;
        Ok(self.completed_event())
    }

    /// No shared address space and no importable memory are declared, so there is nothing to
    /// import: the argument names no allocation of this backend.
    pub(crate) fn import_external_memory(
        &mut self,
        device: DeviceHandle,
        _external: u64,
    ) -> NvidiaResult<u64> {
        self.admit_call(GroupFunction::ImportExternalMemory)?;
        self.device_raw(device)?;
        Err(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Allocation))
    }

    // ---- queues and events ----------------------------------------------------------------------

    /// Creates a queue on one device: a lifetime and an identity, not a backlog.
    pub(crate) fn create_queue(
        &mut self,
        device: DeviceHandle,
        _kind: u32,
    ) -> NvidiaResult<QueueHandle> {
        self.admit_call(GroupFunction::CreateQueue)?;
        let owner = self.device_raw(device)?;
        let (raw, generation) = self.raw();
        self.queues.insert(raw, QueueRecord { device: owner });
        Ok(QueueHandle::new(raw, generation))
    }

    fn queue_raw(&self, queue: QueueHandle) -> NvidiaResult<u64> {
        let found = self
            .queues
            .contains_key(&queue.0.raw)
            .then_some(queue.0.raw);
        Self::resolve(
            queue.generation(),
            self.generation,
            NvidiaHandleKind::Queue,
            found,
        )
    }

    pub(crate) fn destroy_queue(&mut self, queue: QueueHandle) -> NvidiaResult<()> {
        let raw = self.queue_raw(queue)?;
        self.queues.remove(&raw);
        Ok(())
    }

    /// Admits one submission, deduplicated by its identity: a repeat answers the same event and
    /// delivers no second callback. The submission carries no work this backend runs, so its
    /// event is complete when it is handed out; `wait_event` retires the request it admitted.
    pub(crate) fn submit(
        &mut self,
        queue: QueueHandle,
        identity: &BackendSubmitIdentity,
        leases: &[u64],
    ) -> NvidiaResult<EventHandle> {
        self.admit_call(GroupFunction::Submit)?;
        let queue_raw = self.queue_raw(queue)?;
        let device = self
            .queues
            .get(&queue_raw)
            .map(|record| record.device)
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Queue))?;
        self.admit_identity(device, identity)?;
        let key = NvidiaSubmissionKey::of(device, identity);
        if let Some((_, existing, _)) = self.submissions.iter().find(|(seen, _, _)| *seen == key) {
            return Ok(EventHandle::new(*existing, self.generation));
        }
        // Every state read lease the submission pins is held for the duration of the request.
        for _ in leases {
            self.admit(ActiveResource::Lease)?;
        }
        self.admit(ActiveResource::Request)?;
        let (raw, generation) = self.raw();
        self.events.insert(
            raw,
            EventRecord {
                complete: true,
                retired: false,
            },
        );
        self.submissions.push((key, raw, 0));
        for _ in leases {
            self.retire(ActiveResource::Lease);
        }
        self.schedule_delivery(key);
        Ok(EventHandle::new(raw, generation))
    }

    fn admit_identity(&self, device: u64, identity: &BackendSubmitIdentity) -> NvidiaResult<()> {
        if identity.struct_size != std::mem::size_of::<BackendSubmitIdentity>() {
            return Err(NvidiaRefusal::Identity(NvidiaIdentityDefect::StructSize));
        }
        if identity.submission_intent == 0 {
            return Err(NvidiaRefusal::Identity(NvidiaIdentityDefect::MissingIntent));
        }
        let expected = self
            .devices
            .get(&device)
            .map(|record| record.security)
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Device))?;
        if expected.security_context != identity.security.security_context {
            return Err(NvidiaRefusal::Identity(
                NvidiaIdentityDefect::SecurityContext,
            ));
        }
        if expected.tenant != identity.security.tenant {
            return Err(NvidiaRefusal::Identity(NvidiaIdentityDefect::Tenant));
        }
        Ok(())
    }

    /// Schedules the callback of a first answer. It is *scheduled*, not called: the core's handler
    /// runs on this thread and may call back in, so the `extern "C"` layer delivers it after this
    /// plugin's lock is dropped.
    fn schedule_delivery(&mut self, key: NvidiaSubmissionKey) {
        if self.delivered.contains(&key) {
            return;
        }
        self.delivered.push(key);
        if let Some(callback) = self.callback {
            let context = u32::try_from(self.callback_context & 0xffff_ffff).unwrap_or(0);
            self.pending = Some((callback, context));
        }
    }

    /// Takes the callback that is owed, if one is.
    pub(crate) fn take_pending_delivery(&mut self) -> Option<(CoreCompletionCallback, u32)> {
        self.pending.take()
    }

    /// Records what the core's handler answered, and retires a handler that unwound.
    pub(crate) fn record_callback_status(&mut self, status: Status) {
        self.last_callback_status = Some(status);
        if status == Status::PANIC {
            self.unregister_callback();
        }
    }

    #[cfg(test)]
    pub(crate) const fn last_callback_status(&self) -> Option<Status> {
        self.last_callback_status
    }

    #[cfg(test)]
    pub(crate) fn deliveries(&self) -> usize {
        self.delivered.len()
    }

    fn event_record(&self, event: EventHandle) -> NvidiaResult<EventRecord> {
        let found = self.events.get(&event.0.raw).copied();
        Self::resolve(
            event.generation(),
            self.generation,
            NvidiaHandleKind::Event,
            found,
        )
    }

    /// Whether an event has completed: always, for an event of this backend.
    pub(crate) fn query_event(&self, event: EventHandle) -> NvidiaResult<u32> {
        Ok(u32::from(self.event_record(event)?.complete))
    }

    /// Waits for an event and retires the request it belonged to.
    pub(crate) fn wait_event(&mut self, event: EventHandle) -> NvidiaResult<()> {
        let record = self.event_record(event)?;
        if !record.retired {
            if let Some(row) = self.events.get_mut(&event.0.raw) {
                row.retired = true;
            }
            self.retire(ActiveResource::Request);
        }
        Ok(())
    }

    /// Every operation of this backend completes inside its own call, so there is never a window
    /// in which one could be cancelled; answering `OK` would claim work was stopped.
    pub(crate) fn cancel_event(&self, event: EventHandle) -> NvidiaResult<()> {
        self.event_record(event)?;
        Err(NvidiaRefusal::NothingInFlight)
    }

    /// Registers the callback completions are delivered through.
    pub(crate) fn register_callback(
        &mut self,
        device: DeviceHandle,
        callback: CoreCompletionCallback,
        context: u64,
    ) -> NvidiaResult<()> {
        self.admit_call(GroupFunction::RegisterCallback)?;
        self.device_raw(device)?;
        if self.callback.is_none() {
            self.admit(ActiveResource::Callback)?;
        }
        self.callback = Some(callback);
        self.callback_context = context;
        Ok(())
    }

    /// Takes the callback back, for a device this incarnation has open.
    pub(crate) fn unregister_callback_of(&mut self, device: DeviceHandle) -> NvidiaResult<()> {
        self.device_raw(device)?;
        self.unregister_callback();
        Ok(())
    }

    fn unregister_callback(&mut self) {
        if self.callback.take().is_some() {
            self.callback_context = 0;
            self.retire(ActiveResource::Callback);
        }
    }
}

/// What the card-free tests read of the facts the port reported, so the card's own figures and
/// the report built from them can be compared.
#[cfg(test)]
impl<P: CardPort> NvidiaBackend<P> {
    pub(crate) fn facts_of(
        &self,
        device: DeviceHandle,
    ) -> NvidiaResult<crate::plugin::card::CardFacts> {
        let raw = self.device_raw(device)?;
        Ok(P::facts(self.device_card(raw)?))
    }

    pub(crate) fn opened_cards(&self) -> usize {
        self.cards.len()
    }

    pub(crate) fn with_card_of(
        &self,
        device: DeviceHandle,
        body: impl FnOnce(&P::Card),
    ) -> NvidiaResult<()> {
        let raw = self.device_raw(device)?;
        body(self.device_card(raw)?);
        Ok(())
    }

    pub(crate) fn buffer_of(&self, device: DeviceHandle, allocation: u64) -> Option<P::Buffer>
    where
        P::Buffer: Clone,
    {
        let owner = self.device_raw(device).ok()?;
        self.live_allocation(owner, allocation)
            .ok()
            .map(|(buffer, _)| buffer.clone())
    }
}

// ---- what the model groups need of the device state (groups 4, 13, 15, 16) ---------------------------

/// A device as the model groups resolve it: the card, the security envelope it was opened under and the live
/// generation every model handle is minted at.
#[derive(Clone)]
pub(crate) struct ModelDevice {
    pub(crate) raw: u64,
    pub(crate) card: std::sync::Arc<crate::driver::Card>,
    pub(crate) security: SecurityEnvelope,
    pub(crate) generation: u64,
}

/// Whether an execution is new (its key) or a replay of one already answered (its event and the
/// output bytes it wrote).
pub(crate) enum ExecutionStart {
    Fresh(NvidiaSubmissionKey),
    Replay(EventHandle, u64),
}

impl NvidiaBackend<DriverCards> {
    /// The device `device` names, for `function`, with its card.
    pub(crate) fn model_device(
        &self,
        device: DeviceHandle,
        function: GroupFunction,
    ) -> NvidiaResult<ModelDevice> {
        self.admit_call(function)?;
        let raw = self.device_raw(device)?;
        let card = self.device_card(raw)?.clone();
        let security = self
            .devices
            .get(&raw)
            .map(|record| record.security)
            .ok_or(NvidiaRefusal::UnknownHandle(NvidiaHandleKind::Device))?;
        Ok(ModelDevice {
            raw,
            card,
            security,
            generation: self.generation,
        })
    }

    /// Refuses a call the lifecycle no longer admits.
    pub(crate) fn admit_function(&self, function: GroupFunction) -> NvidiaResult<()> {
        self.admit_call(function)
    }

    /// Reads `len` bytes of allocation `allocation` of device `owner` at `offset`.
    pub(crate) fn read_allocation_range(
        &self,
        owner: u64,
        allocation: u64,
        offset: u64,
        len: usize,
    ) -> NvidiaResult<Vec<u8>> {
        let start = self.range(owner, allocation, offset, len)?;
        let (buffer, _) = self.live_allocation(owner, allocation)?;
        let mut bytes = vec![0u8; len];
        DriverCards::read(buffer, start, &mut bytes)?;
        Ok(bytes)
    }

    /// Writes `bytes` into allocation `allocation` of device `owner` at `offset`.
    pub(crate) fn write_allocation_range(
        &mut self,
        owner: u64,
        allocation: u64,
        offset: u64,
        bytes: &[u8],
    ) -> NvidiaResult<()> {
        let start = self.range(owner, allocation, offset, bytes.len())?;
        let (buffer, _) = self.live_allocation(owner, allocation)?;
        DriverCards::write(buffer, start, bytes)
    }
}

/// The one instance of this plugin's state.
pub(crate) fn backend() -> MutexGuard<'static, NvidiaBackend<DriverCards>> {
    static STATE: OnceLock<Mutex<NvidiaBackend<DriverCards>>> = OnceLock::new();
    let cell = STATE.get_or_init(|| Mutex::new(NvidiaBackend::new(DriverCards::default())));
    // A poisoned lock is a test that panicked while holding it; the state is still readable and
    // `reset` is what the next test calls.
    match cell.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Clears everything this plugin remembers, for the tests that drive the global tables: the model groups' and the graph
/// group's records (with every engine, workspace and card they hold, so a test that ended without releasing, or
/// panicked, leaves the next one of the same process neither the card's lock nor its memory), then the devices.
#[cfg(test)]
pub(crate) fn reset() {
    crate::plugin::models::reset();
    crate::plugin::graph::reset();
    *backend() = NvidiaBackend::new(DriverCards::default());
}

/// One test at a time drives the global tables: the guard [`plugin_lock`] answers, which [`reset`]s them as it drops (the
/// test's own values dropped before it, a test that panicked included), so the cards a test left in them go back before
/// the next test of the process opens one, whether that test drives the tables or opens its card itself.
#[cfg(test)]
pub(crate) struct PluginLock {
    _guard: MutexGuard<'static, ()>,
}

#[cfg(test)]
impl Drop for PluginLock {
    fn drop(&mut self) {
        reset();
    }
}

/// Takes [`PluginLock`].
#[cfg(test)]
pub(crate) fn plugin_lock() -> PluginLock {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    PluginLock {
        _guard: match LOCK.get_or_init(|| Mutex::new(())).lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        },
    }
}
