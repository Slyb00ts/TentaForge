// =============================================================================
// File: executor.rs
// Description: The backend itself: devices, allocations, queues, events, executables and state, and
//              the rules each of them is refused by. No pointers here — that is `plugin.rs`.
// Example: backend.compile_region(device, &address)?
// =============================================================================

//! A C plugin's context lives behind its own handles and its functions capture nothing, so the
//! state is one process-global behind a mutex, the way a C library's would be. Everything above the
//! `extern "C"` layer is ordinary Rust operating on owned values, which is what keeps the `unsafe`
//! in this crate down to one module.
//!
//! Two rules run through all of it. A handle is resolved against the live generation before it is
//! used, so a handle from an incarnation that is gone is a refusal rather than a stale row. And the
//! security envelope a device was opened under is compared on every operation that carries one, so
//! a submission that arrived under a different context is refused instead of executed.

use crate::error::{CpuRefusal, CpuResult, HandleKind, IdentityDefect};
use crate::kernels;
use crate::region::{
    self, CpuOperation, CpuRegion, CpuRegionBacking, CpuRegionOutput, CpuRowInputs,
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, MutexGuard, OnceLock};
pub use tenta_device::plugin::api::CoreCompletionCallback;
use tenta_device::plugin::api::{
    BackendCreateInfo, BindInfoRepr, BlockRangeRepr, CapabilityBlobRepr, DeviceEntryRepr,
    ExecuteResultRepr, HealthRepr, StateTransitionRepr,
};
use tenta_device::plugin::conformance::precondition_digest;
use tenta_device::plugin::error::ActiveResource;
use tenta_device::plugin::groups::{DrainingAdmission, GroupFunction};
use tenta_device::plugin::hosting::ExecutionBuffers;
use tenta_device::plugin::lifecycle::{BackendLifecycle, LifecyclePhase};
use tenta_device::plugin::repr::{
    ArtifactRepr, BackendHandle, BackendSubmitIdentity, ContentHashRepr, DeviceHandle, EventHandle,
    ExecutableHandle, ExecutionBufferRepr, ProfileRefRepr, QueueHandle, SecurityEnvelope,
    StateHandle, StateRepresentationRequirementRepr,
};
use tenta_device::plugin::status::Status;

/// The one physical device this backend has: the machine it is running on.
pub const CPU_PHYSICAL_DEVICE: u64 = 1;
/// The adapter path this backend is reached through.
pub const CPU_ADAPTER_PATH_KIND: &[u8] = b"cpu-native";
/// The version of that adapter path.
pub const CPU_ADAPTER_PATH_VERSION: u32 = 1;
/// The one state representation profile this backend materialises.
pub const CPU_STATE_PROFILE: &str = "cpu-f32-blocks";
/// How many bytes one state block holds.
pub const CPU_STATE_BLOCK_BYTES: usize = 64;
/// The most blocks one state object may hold.
pub const CPU_STATE_MAX_BLOCKS: u64 = 4_096;

/// The ordinary memory API's maximum single allocation; resident/graph APIs reserve their own demands.
pub const CPU_MAX_ALLOCATION_BYTES: u64 = 4 << 20;

/// Ordinary live and retired control rows are bounded; a released backing is never retained here. With
/// [`CPU_MAX_ALLOCATION_BYTES`] this is the ordinary memory API's whole bound: at most 128 live buffers of 4 MiB
/// (512 MiB), each charged to the device's one ledger and checked against `MemAvailable` before it grows.
const CPU_ALLOCATION_RECORDS: usize = 128;

/// **The refusal a shortfall of the device's ledger answers** (ADR-0069 step 2a): short of the device's room, or of the
/// ordinary memory API's live rows, `BUSY` by name ([`CpuRefusal::OutOfDeviceMemory`] names the room); past the ordinary
/// API's largest allocation or past what the ledger counts, the shape the CPU refuses before it asks (`INVALID`). The
/// graph class names its own quota (`graph::reserve`).
const fn memory_short(why: tenta_cache::one_budget::ShortOf) -> CpuRefusal {
    use tenta_cache::one_budget::ShortOf;
    match why {
        ShortOf::Most | ShortOf::Overflow => CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge),
        ShortOf::Room | ShortOf::Rows | ShortOf::Budget | ShortOf::Cap | ShortOf::ClassCap => {
            CpuRefusal::OutOfDeviceMemory
        }
    }
}

/// The identity of one submission, owned.
///
/// `BackendSubmitIdentity` carries a slice descriptor, so it is neither `Send` nor comparable by
/// value: two descriptors over the same leases are two addresses. This is the part of it that says
/// *which submission* — the same fields `BackendSubmitIdentity::same_submission` compares — as
/// owned data that can live in a map. `submission_key_agrees_with_same_submission` is the test that
/// keeps the two definitions from drifting apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SubmissionKey {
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

impl SubmissionKey {
    /// The key of one identity.
    #[must_use]
    pub fn of(identity: &BackendSubmitIdentity) -> Self {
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

/// Which deliberate misbehaviour is switched on.
///
/// Every field is one rule broken on purpose, and every one of them is unreachable unless the
/// `fault-injection` feature is on: the checks are written as `cfg!(feature = "fault-injection") &&
/// flag`, so a build without the feature has no path to them at all. A probe that turns one on says
/// so in its own name; a run that reports a result sets none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuFault {
    /// `create` unwinds.
    pub panic_in_create: bool,
    /// `execute` unwinds.
    pub panic_in_execute: bool,
    /// `create` answers `Ok` and writes nothing into its out-parameter.
    pub answer_without_writing: bool,
    /// A graph's `abort_model_load` answers `BUSY` this many times (TF-P02-080 S3: a stopped
    /// load whose abort fails must keep its handles for a retry).
    pub busy_graph_aborts: u32,
    /// A graph's `release_model` answers `BUSY` this many times (a release that stops halfway
    /// must be resumable).
    pub busy_graph_model_releases: u32,
}

#[derive(Clone, Debug)]
struct DeviceRecord {
    physical: u64,
    security: SecurityEnvelope,
    /// The registration that opened the device ([`CpuBackend::registrations`]).
    registration: u64,
}

#[derive(Clone, Debug)]
struct AllocationRecord {
    device: u64,
    bytes: Vec<u8>,
    /// The retained row refuses released handles without retaining their backing bytes.
    freed: bool,
    released: Option<CpuAllocationReleaseWitness>,
}

/// A bounded observation of the actual zeroed buffer immediately before its backing was dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CpuAllocationReleaseWitness {
    pub bytes: usize,
    pub zeroed_digest: [u8; 32],
}

#[derive(Clone, Debug)]
struct QueueRecord {
    device: u64,
    kind: u32,
}

#[derive(Clone, Debug)]
struct EventRecord {
    complete: bool,
    retired: bool,
}

#[derive(Clone, Debug)]
struct Q8ExecutionContext {
    registry: tenta_quant::NumericRegistry,
    storage: tenta_quant::RegisteredSemanticRef,
    limits: tenta_quant::BlockDecodeLimits,
}

impl Q8ExecutionContext {
    fn admit(region: &CpuRegion) -> CpuResult<Self> {
        let registry = tenta_quant::NumericRegistry::with_standard_formats()?;
        let id = tenta_quant::standard_alias(&registry, "gguf-q8-0")?;
        let storage = tenta_quant::RegisteredSemanticRef::of(registry.resolve(&id)?)?;
        let body = registry.require_standard_block_storage(&storage, "gguf-q8-0")?;
        let mut blocks = 0_u64;
        for row in 0..region.rows {
            let elements = u64::try_from(region.row_len(row)).map_err(|_| {
                CpuRefusal::Numeric(tenta_quant::NumericError::BlockDecode(
                    tenta_quant::BlockDecodeDefect::CounterOverflow,
                ))
            })?;
            blocks = blocks.checked_add(elements / body.block_elements()).ok_or(
                tenta_quant::NumericError::BlockDecode(
                    tenta_quant::BlockDecodeDefect::CounterOverflow,
                ),
            )?;
        }
        let limits = tenta_quant::BlockDecodeLimits {
            blocks,
            input_bytes: blocks.checked_mul(body.block_bytes()).ok_or(
                tenta_quant::NumericError::BlockDecode(
                    tenta_quant::BlockDecodeDefect::CounterOverflow,
                ),
            )?,
            output_elements: blocks.checked_mul(body.block_elements()).ok_or(
                tenta_quant::NumericError::BlockDecode(
                    tenta_quant::BlockDecodeDefect::CounterOverflow,
                ),
            )?,
        };
        Ok(Self {
            registry,
            storage,
            limits,
        })
    }
}

#[derive(Clone, Debug)]
struct ExecutableRecord {
    device: u64,
    region: CpuRegion,
    backing: CpuRegionBacking,
    q8: Option<Q8ExecutionContext>,
    constraint: Option<ProfileRefRepr>,
    /// The stable allocations this bind covers, as the binding schema names them.
    allocations: Vec<ExecutionBufferRepr>,
    rebind_candidate: bool,
    invalidated: bool,
    outputs: Option<Vec<CpuRegionOutput>>,
    executed: BTreeMap<SubmissionKey, u64>,
}

#[derive(Clone, Debug)]
struct StateRecord {
    device: u64,
    profile: ProfileRefRepr,
    blocks: Vec<Vec<u8>>,
    generation: u64,
    bound_to: Option<u64>,
    async_leases: Vec<u64>,
}

/// Everything this plugin owns.
#[derive(Debug)]
pub struct CpuBackend {
    generation: u64,
    next_raw: u64,
    lifecycle: BackendLifecycle,
    /// **The registrations of the one backend incarnation** (ABI 50, the memory plan's A12): every `create` of the process
    /// gets a handle of its own (its raw number here), all of one incarnation and one generation, so every model the host
    /// loads on its own source row shares one device and its one byte budget. Empty: no backend is created.
    registrations: BTreeSet<u64>,
    /// The security envelope the incarnation was created under: every further registration names the same, so tenants
    /// never share one byte budget by accident.
    created_under: Option<SecurityEnvelope>,
    devices: BTreeMap<u64, DeviceRecord>,
    allocations: BTreeMap<u64, AllocationRecord>,
    queues: BTreeMap<u64, QueueRecord>,
    events: BTreeMap<u64, EventRecord>,
    executables: BTreeMap<u64, ExecutableRecord>,
    states: BTreeMap<u64, StateRecord>,
    submissions: BTreeMap<SubmissionKey, u64>,
    callback: Option<CoreCompletionCallback>,
    callback_context: u64,
    /// The registration whose device registered the callback: the callback is the process's, so no
    /// other registration registers one beside it, and only that registration's devices wait for it.
    callback_registration: Option<u64>,
    delivered: Vec<SubmissionKey>,
    pending: Option<(CoreCompletionCallback, u32)>,
    last_callback_status: Option<Status>,
    checkpoints: Vec<ContentHashRepr>,
    probe_list: Vec<DeviceEntryRepr>,
    /// The device lists each registration was handed and has not given back.
    device_lists: BTreeMap<u64, usize>,
    fault: CpuFault,
    /// Graph loads; their charges are the device ledger's graph account, under its class quota.
    graphs: crate::graph::GraphState,
    /// **The device's one ledger** (ADR-0069 step 2a; ADR-0016 amendment of 2026-11-17): every model family's weights,
    /// every workspace part, the graph class, the ordinary memory API and, as `Pool` accounts of it, every workspace
    /// under `POOL_ONE_BUDGET` (ABI 50, the memory plan's A12: the records an idle model has not taken are a busy one's
    /// to take, and the whole device never holds past one `P`). The CPU is one physical device
    /// ([`CPU_PHYSICAL_DEVICE`]) however often it is opened, so the ledger is this backend's, the one instance of the
    /// plugin's state; every request of every account is held to the device's room (`MemAvailable` less the resident
    /// reserve) less every unbacked promise.
    memory: crate::memory_budget::CpuLedger,
    residents: crate::encoder_load::CpuResidentState,
    /// **The available figure of this incarnation's first placement report, plus what the ledger had backed then**: what
    /// the machine had available without this backend's holdings; the report answers it less everything held since
    /// (`placement_report`), so every byte the backend holds is counted once whether or not `MemAvailable` shows it.
    placement_base: Option<u64>,
}

impl CpuBackend {
    pub(crate) fn new() -> Self {
        let mut kind = [0_u8; 32];
        if let Some(slot) = kind.get_mut(..CPU_ADAPTER_PATH_KIND.len()) {
            slot.copy_from_slice(CPU_ADAPTER_PATH_KIND);
        }
        Self {
            generation: 0,
            next_raw: 1,
            lifecycle: BackendLifecycle::active(),
            registrations: BTreeSet::new(),
            created_under: None,
            devices: BTreeMap::new(),
            allocations: BTreeMap::new(),
            queues: BTreeMap::new(),
            events: BTreeMap::new(),
            executables: BTreeMap::new(),
            states: BTreeMap::new(),
            submissions: BTreeMap::new(),
            callback: None,
            callback_context: 0,
            callback_registration: None,
            delivered: Vec::new(),
            pending: None,
            last_callback_status: None,
            checkpoints: Vec::new(),
            // Built once and never mutated. `probe` hands out a descriptor over this buffer and the
            // ABI's ownership rule is that it stays valid until `free_device_list`; a list that
            // could be reallocated underneath a live descriptor would break that rule silently.
            probe_list: vec![DeviceEntryRepr {
                physical_device: CPU_PHYSICAL_DEVICE,
                adapter_instance: 1,
                adapter_path_kind: kind,
                adapter_path_kind_len: u32::try_from(CPU_ADAPTER_PATH_KIND.len()).unwrap_or(0),
                adapter_path_version: CPU_ADAPTER_PATH_VERSION,
            }],
            device_lists: BTreeMap::new(),
            fault: CpuFault::default(),
            graphs: crate::graph::GraphState::default(),
            memory: crate::memory_budget::CpuLedger::new(),
            residents: crate::encoder_load::CpuResidentState::default(),
            placement_base: None,
        }
    }

    /// **The CPU device's one byte budget**: every workspace under `POOL_ONE_BUDGET` takes an account of it at its begin
    /// (`seat_lifecycle::join_device_budget`).
    pub(crate) const fn device_budget(&self) -> &tenta_cache::device_ledger::DeviceLedger {
        self.memory.device()
    }

    pub(crate) fn admit_encoder_buffer(
        &self,
        owner: u64,
        buffer: &tenta_device::plugin::repr::ExecutionBufferRepr,
    ) -> CpuResult<()> {
        buffer
            .admit()
            .map_err(|_| CpuRefusal::MalformedStruct("CPU encoder buffer"))?;
        let record = self
            .allocations
            .get(&buffer.allocation)
            .filter(|r| r.device == owner && !r.freed)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Allocation))?;
        if buffer
            .offset
            .checked_add(buffer.length)
            .is_none_or(|end| end > record.bytes.len() as u64)
        {
            return Err(CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge));
        }
        Ok(())
    }

    /// **The bytes of one admitted execution buffer**, for a resident model's step (TF-P02-118):
    /// the range must lie in an allocation `owner` holds, exactly as `execute` admits its buffers.
    pub(crate) fn resident_buffer_bytes(
        &self,
        owner: u64,
        buffer: ExecutionBufferRepr,
    ) -> CpuResult<Vec<u8>> {
        let (allocation, range) = self.admit_buffer(owner, buffer)?;
        let record = self
            .allocations
            .get(&allocation)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Allocation))?;
        record
            .bytes
            .get(range)
            .map(<[u8]>::to_vec)
            .ok_or(CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge))
    }

    /// **Writes `bytes` at the start of one admitted, writable execution buffer**, refusing a
    /// buffer shorter than them: a resident step answers its row whole or not at all.
    pub(crate) fn write_resident_buffer(
        &mut self,
        owner: u64,
        buffer: ExecutionBufferRepr,
        bytes: &[u8],
    ) -> CpuResult<u64> {
        if !buffer.is_writable() {
            return Err(CpuRefusal::MalformedStruct("output buffer is not writable"));
        }
        let (allocation, range) = self.admit_buffer(owner, buffer)?;
        if range.len() < bytes.len() {
            return Err(CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge));
        }
        let record = self
            .allocations
            .get_mut(&allocation)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Allocation))?;
        record
            .bytes
            .get_mut(range.start..range.start + bytes.len())
            .ok_or(CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge))?
            .copy_from_slice(bytes);
        u64::try_from(bytes.len())
            .map_err(|_| CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge))
    }

    /// The identity rule `execute` holds a submission to, for a resident model's step.
    pub(crate) fn admit_resident_identity(
        &self,
        device: u64,
        identity: &BackendSubmitIdentity,
    ) -> CpuResult<()> {
        self.admit_identity(device, identity)
    }

    /// A completed, retired event for a resident step finished inside its own call.
    pub(crate) fn resident_completed_event(&mut self) -> EventHandle {
        self.completed_event()
    }

    pub(crate) fn residents(&self) -> &crate::encoder_load::CpuResidentState {
        &self.residents
    }

    pub(crate) fn residents_mut(&mut self) -> &mut crate::encoder_load::CpuResidentState {
        &mut self.residents
    }

    // ---- what the graph module needs (TF-P02-080 S3) ---------------------------------------------

    /// The graph loads, read.
    pub(crate) const fn graphs(&self) -> &crate::graph::GraphState {
        &self.graphs
    }

    /// The graph loads, written.
    pub(crate) fn graphs_mut(&mut self) -> &mut crate::graph::GraphState {
        &mut self.graphs
    }

    /// A fresh handle number and the live generation.
    pub(crate) fn raw_for_graph(&mut self) -> (u64, u64) {
        self.raw()
    }

    /// The live generation.
    pub(crate) const fn generation_for_graph(&self) -> u64 {
        self.generation
    }

    /// The device's raw number, refusing a stale or unknown handle.
    pub(crate) fn device_raw_for_graph(&self, device: DeviceHandle) -> CpuResult<u64> {
        self.device_raw(device)
    }

    /// The security envelope a device was opened with.
    pub(crate) fn device_security_for_graph(&self, raw: u64) -> CpuResult<SecurityEnvelope> {
        self.device_security(raw)
    }

    /// The lifecycle's admission of a graph word.
    pub(crate) fn admit_graph_call(&self, function: GroupFunction) -> CpuResult<()> {
        self.admit_call(function)
    }

    /// **What the CPU device can still give the one byte budget now** (ABI 50, A12; the Apple GPU's
    /// `device_can_give`), the figure a refused seat's shrink and its recovery are told: the device's room (`MemAvailable`
    /// less the resident reserve) less every unbacked promise of the device's ledger but the one budget's holds ahead
    /// ([`crate::memory_budget::CpuLedger::pool_room`]). `None` where the operating system does not say: then no shrink
    /// is told and none recovered.
    pub(crate) fn device_room(&self) -> Option<u64> {
        self.device_room_beside(0)
    }

    /// [`Self::device_room`] where a grant of `refused` bytes of `P` is told refused: that grant is no promise any more.
    pub(crate) fn device_room_beside(&self, refused: u64) -> Option<u64> {
        self.memory.pool_room(refused)
    }

    /// **The operating system's figures as this backend reads them now**: [`crate::placement::PlacementFigures::read`], or in
    /// a test the figures it stated ([`Self::set_figures_for_test`]), so a rule held to them is not held to the machine's
    /// movement.
    pub(crate) fn figures(&self) -> crate::placement::PlacementFigures {
        self.memory.room().figures()
    }

    /// Tests: **a fresh state in place, under the guard the test already holds**, so nothing another test leaves between a
    /// [`reset`] and the next [`backend`] call (a load, a promise) is in the figures the test holds to.
    #[cfg(test)]
    pub(crate) fn reset_in_place(&mut self) {
        *self = Self::new();
    }

    /// Tests: **the operating system's figures as a test states them** for every begin and growth check (`None` the
    /// machine's own).
    #[cfg(test)]
    pub(crate) fn set_figures_for_test(
        &mut self,
        figures: Option<crate::placement::PlacementFigures>,
    ) {
        self.memory.room().state_figures(figures);
    }

    /// Tests: **the device's room as a test states it** (`MemAvailable` less the resident reserve), the room every
    /// request of the device's ledger is held to and a refused seat's shrink and its recovery are told, figures the
    /// machine did not choose: `Some(Some(room))` a room, `Some(None)` an operating system that does not say, `None` the
    /// machine's own (read from it).
    #[cfg(test)]
    pub(crate) fn set_physical_room_for_test(&mut self, room: Option<Option<u64>>) {
        self.memory.room().state_room(room);
    }

    /// Tests: the bytes the ledger has backed, every buffer made (read by the Linux-only resident-memory test).
    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn backed_memory(&self) -> u64 {
        self.memory.backed()
    }

    /// The ledger's unbacked promises: what physical growth must still find room for.
    pub(crate) fn promised_memory(&self) -> u64 {
        self.memory.promised()
    }

    /// **Requests `bytes` (page charged) of `class` in the device's one ledger**, held to the device's room less every
    /// unbacked promise (`BUSY` by name, [`CpuRefusal::OutOfDeviceMemory`]); an overflowing charge is `INVALID` before
    /// the ledger is asked.
    pub(crate) fn reserve_memory(
        &mut self,
        class: crate::memory_budget::ChargeClass,
        bytes: u64,
    ) -> CpuResult<u64> {
        let cost = crate::memory_budget::charge(bytes, crate::placement::page_bytes())
            .map_err(|_| CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge))?;
        self.memory
            .request(class, cost)
            .map_err(|short| memory_short(short.why))
    }

    /// **The device's room now**: `MemAvailable` less the resident reserve and every unbacked promise of the device's
    /// ledger (unbounded where the operating system does not say).
    pub(crate) fn room_now(&self) -> u64 {
        self.memory.room_now()
    }

    /// **The device's room now where the operating system says it** (`CpuLedger::said_room_now`, read at the call).
    pub(crate) fn said_room_now(&self) -> Option<u64> {
        self.memory.said_room_now()
    }

    /// **What the device can give now, before any promise comes off**: `MemAvailable` less the resident reserve, the
    /// figure the ledger's room source answers (unbounded where the operating system does not say).
    pub(crate) fn free_now(&self) -> u64 {
        tenta_cache::device_ledger::RoomSource::free_now(self.memory.room())
    }

    /// **The device's room once `freed` bytes of its unbacked promises are given back** (unbounded where the operating
    /// system does not say).
    pub(crate) fn room_beside(&self, freed: u64) -> u64 {
        self.memory.room_beside(freed)
    }

    /// **The resident budget a model's begin holds its charge to**, every family's (ADR-0016 amendments of 2026-11-01 and
    /// 2026-11-17): the measured [`crate::memory_budget::ResidentBudget`], less the ledger's unbacked promises (the begin's
    /// own parser promise aside, which the load replaces). Backed buffers are already out of `MemAvailable`. `None` when the
    /// operating system did not give a figure the budget needs.
    pub(crate) fn resident_fit_room(
        &self,
        figures: &crate::placement::PlacementFigures,
        parser_promise: u64,
    ) -> Option<(crate::memory_budget::ResidentBudget, u64)> {
        let budget = crate::memory_budget::ResidentBudget::measure(
            figures.total,
            figures.available,
            figures.kernel_reserve,
        )?;
        let promised = self.promised_memory().saturating_sub(parser_promise);
        Some((budget, budget.budget.saturating_sub(promised)))
    }

    pub(crate) fn begin_encoder_request(&mut self) -> CpuResult<()> {
        self.admit(ActiveResource::Request)
    }

    pub(crate) fn finish_encoder_request(&mut self) {
        self.retire(ActiveResource::Request);
    }

    /// Future reservations must still have physical backing before their allocations grow.
    pub(crate) fn admit_memory_growth(&self) -> CpuResult<()> {
        if self.memory.promises_fit() {
            Ok(())
        } else {
            Err(CpuRefusal::OutOfDeviceMemory)
        }
    }

    /// `charge` bytes of `class`'s requested bytes are backed.
    pub(crate) fn back_memory(
        &mut self,
        class: crate::memory_budget::ChargeClass,
        charge: u64,
    ) -> CpuResult<()> {
        self.memory
            .back(class, charge)
            .map_err(|_| CpuRefusal::MalformedStruct("CPU backing ledger"))
    }

    /// **Backs every part of `parts` or none**: each class's part is held to what it has granted first, so a refused
    /// backing changes nothing.
    pub(crate) fn back_memory_all(
        &mut self,
        parts: &[(crate::memory_budget::ChargeClass, u64)],
    ) -> CpuResult<()> {
        for (class, _) in parts {
            let wanted = parts
                .iter()
                .filter(|(other, _)| other == class)
                .try_fold(0_u64, |total, (_, bytes)| total.checked_add(*bytes));
            if wanted.is_none_or(|wanted| wanted > self.memory.unbacked(*class)) {
                return Err(CpuRefusal::MalformedStruct("CPU backing ledger"));
            }
        }
        for (class, bytes) in parts {
            self.back_memory(*class, *bytes)?;
        }
        Ok(())
    }

    /// Called after the owned backing is dropped, or with zero backing for a rolled-back promise: the unbacked part
    /// goes back first, then the backed part.
    pub(crate) fn refund_memory(
        &mut self,
        class: crate::memory_budget::ChargeClass,
        reserved: u64,
        backed: u64,
    ) -> CpuResult<()> {
        self.memory
            .refund(class, reserved, backed)
            .map_err(|_| CpuRefusal::MalformedStruct("CPU refund ledger"))
    }

    /// **Requests `bytes` (already page charged) of the graph class**, answering what it is short of (its quota or the
    /// device's room) where it does not fit, nothing taken.
    pub(crate) fn reserve_graph_memory(
        &mut self,
        bytes: u64,
    ) -> Result<u64, tenta_cache::one_budget::ShortOf> {
        self.memory
            .request(crate::memory_budget::ChargeClass::Graph, bytes)
            .map_err(|short| short.why)
    }

    /// The graph class's figures: what its quota still admits and what it holds.
    pub(crate) fn graph_memory(&self) -> (u64, u64) {
        (self.memory.graph_free(), self.memory.graph_held())
    }

    /// Reserved and backed bytes of the ledger.
    #[cfg(test)]
    pub(crate) fn resident_memory_observation(&self) -> (u64, u64) {
        (self.memory.held(), self.memory.backed())
    }

    /// Every byte the ledger holds, backed or promised.
    #[cfg(test)]
    pub(crate) fn memory_reserved(&self) -> u64 {
        self.memory.held()
    }

    /// The registration `backend` names, `None` for a handle this backend did not issue or gave back.
    fn registered(&self, backend: BackendHandle) -> Option<u64> {
        self.registrations
            .contains(&backend.0.raw)
            .then_some(backend.0.raw)
    }

    fn raw(&mut self) -> (u64, u64) {
        let raw = self.next_raw;
        self.next_raw = self.next_raw.saturating_add(1);
        (raw, self.generation)
    }

    fn accepting(&self) -> CpuResult<()> {
        if self.lifecycle.phase().accepts_work() {
            return Ok(());
        }
        Err(CpuRefusal::NotAcceptingWork(self.lifecycle.phase()))
    }

    /// Whether this phase serves a call of this function's kind.
    ///
    /// The classification is the ABI's own — [`GroupFunction::draining_admission`] — and not a
    /// second opinion written here. `TF-P02-011` made that match exhaustive over every function of
    /// the ABI precisely so the answer can never be inherited from whichever call site was written
    /// first, and this is the same rule asked on the plugin's side of the boundary:
    /// `every_offered_new_work_function_is_refused_while_draining` drives every offered function
    /// the ABI calls new work and reads the refusal back.
    fn admit_call(&self, function: GroupFunction) -> CpuResult<()> {
        self.admit_class(function.draining_admission())
    }

    /// The same gate, for the one place where the function is not the whole classification.
    ///
    /// [`CpuBackend::bind_state`] carries two operations under one [`GroupFunction`]: binding is
    /// new work, and a null executable is the *unbind*, which is the only way a bound state can
    /// ever be released. Reported as an ABI gap rather than resolved here.
    fn admit_class(&self, admission: DrainingAdmission) -> CpuResult<()> {
        if self.lifecycle.phase().admits(admission) {
            return Ok(());
        }
        Err(CpuRefusal::NotAcceptingWork(self.lifecycle.phase()))
    }

    fn admit(&mut self, kind: ActiveResource) -> CpuResult<()> {
        self.accepting()?;
        self.lifecycle
            .admit(kind)
            .map_err(|_| CpuRefusal::NotAcceptingWork(self.lifecycle.phase()))
    }

    fn retire(&mut self, kind: ActiveResource) {
        // Retiring what was never admitted is the caller's bug, not a refusal to report through C:
        // the counters are this backend's own and the only way to reach a mismatch is a defect in
        // this file, which its own tests are what catch.
        let _ = self.lifecycle.retire(kind);
    }

    fn resolve<T>(
        handle_generation: u64,
        live: u64,
        kind: HandleKind,
        found: Option<T>,
    ) -> CpuResult<T> {
        if handle_generation != live {
            return Err(CpuRefusal::StaleGeneration {
                expected: live,
                observed: handle_generation,
            });
        }
        found.ok_or(CpuRefusal::UnknownHandle(kind))
    }

    // ---- lifecycle -----------------------------------------------------------------------------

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
    /// Moves the backend to a phase the core named, through the ABI.
    ///
    /// **One function, four transitions, and it is what closed `abi-gaps.md` G3.** The four
    /// transitions existed and none of them crossed: the phase was core-side state a plugin was
    /// never told about, so it could not refuse work "because it is draining" — it did not know.
    /// In worker-process hosting the transitions did not cross at all, which is why the
    /// `draining_then_detach` row of the matrix was `abi-table-only`.
    ///
    /// `Active` is refused: it is where a backend starts and there is no way back to it. A phase
    /// out of order is refused by the lifecycle itself, which is where that rule already lived.
    pub fn set_lifecycle_phase(
        &mut self,
        backend: BackendHandle,
        phase: LifecyclePhase,
    ) -> CpuResult<()> {
        let live = self.generation;
        let owner = self.registered(backend);
        Self::resolve(backend.generation(), live, HandleKind::Backend, owner)?;
        // **a phase is the incarnation's**: moved only by its last registration, so one registration's drain never stops
        // another's models
        if self.registrations.len() > 1 {
            return Err(CpuRefusal::StillHeld(HandleKind::Backend));
        }
        match phase {
            LifecyclePhase::Active => Err(CpuRefusal::LifecycleOutOfOrder),
            LifecyclePhase::Draining => self.begin_draining(),
            LifecyclePhase::Quiesced => self.quiesce(),
            LifecyclePhase::Released => self.release_devices(),
            LifecyclePhase::Detached => self.detach(),
            // `LifecyclePhase` is `#[non_exhaustive]`, so a phase added to the ABI reaches a
            // backend built against an older one. Refusing is the only honest answer: this build
            // cannot know what it would owe.
            _ => Err(CpuRefusal::LifecycleOutOfOrder),
        }
    }

    pub fn begin_draining(&mut self) -> CpuResult<()> {
        self.lifecycle
            .begin_draining()
            .map_err(|_| CpuRefusal::LifecycleOutOfOrder)
    }

    /// Declares the backend quiesced, which is only true when nothing is outstanding.
    pub fn quiesce(&mut self) -> CpuResult<()> {
        if let Some((held, _)) = self.lifecycle.held().first_held() {
            return Err(CpuRefusal::StillHeldResource(held));
        }
        self.lifecycle
            .quiesce()
            .map_err(|_| CpuRefusal::LifecycleOutOfOrder)
    }

    /// Releases the devices this backend opened.
    pub fn release_devices(&mut self) -> CpuResult<()> {
        self.lifecycle
            .release_devices()
            .map_err(|_| CpuRefusal::LifecycleOutOfOrder)?;
        self.devices.clear();
        self.queues.clear();
        self.give_back_allocations()?;
        Ok(())
    }

    /// **Every allocation row dropped, each live buffer zeroed and its charge refunded** (as [`Self::free`] does): the rows
    /// a device release or the last destroy drops hold no charge past them, so the ledger and the report the device answers
    /// next are not lowered for the process's life by buffers nobody holds.
    fn give_back_allocations(&mut self) -> CpuResult<()> {
        let page = crate::placement::page_bytes();
        for record in self.allocations.values_mut().filter(|record| !record.freed) {
            let charge = crate::memory_budget::charge(record.bytes.len() as u64, page)
                .map_err(|_| CpuRefusal::MalformedStruct("CPU free charge"))?;
            let mut backing = std::mem::take(&mut record.bytes);
            std::hint::black_box(&mut backing).fill(0);
            drop(backing);
            record.freed = true;
            // one allocation's bytes and its row a call (the ordinary account's rule)
            self.memory.unmap_ordinary(charge);
        }
        self.allocations.clear();
        Ok(())
    }

    /// Detaches. The library may be unloaded after this and not before.
    pub fn detach(&mut self) -> CpuResult<()> {
        if self.device_lists.values().any(|lists| *lists > 0) {
            return Err(CpuRefusal::StillHeld(HandleKind::Device));
        }
        self.lifecycle
            .detach()
            .map_err(|_| CpuRefusal::LifecycleOutOfOrder)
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

    // ---- core ----------------------------------------------------------------------------------

    /// **Creates the backend, or registers once more with the one it is** (ABI 50, the memory plan's A12), or refuses the
    /// create info.
    ///
    /// This plugin's context is a process-global, and a second create used to re-stamp `self.generation` from the new
    /// caller's create info: every handle the first registration held then failed `Self::resolve` with `StaleGeneration`
    /// (`release_state` included, so its lease could never be given back and the drain could never finish). **A create
    /// while the backend lives never re-stamps:** one of the live generation registers again with the same incarnation (a
    /// handle of its own, so every model the host loads on its own source row shares the one device and its one byte
    /// budget), and one of another generation, a registration whose handles would carry a generation that is not its own,
    /// is refused as it was.
    pub fn create(&mut self, info: &BackendCreateInfo) -> CpuResult<Option<BackendHandle>> {
        self.admit_call(GroupFunction::Create)?;
        if !self.registrations.is_empty() && u64::from(info.generation) != self.generation {
            return Err(CpuRefusal::StillHeld(HandleKind::Backend));
        }
        if info.struct_size != std::mem::size_of::<BackendCreateInfo>() {
            return Err(CpuRefusal::MalformedStruct("BackendCreateInfo"));
        }
        if info.abi_version != tenta_device::plugin::version::PLUGIN_ABI_VERSION {
            return Err(CpuRefusal::MalformedStruct("BackendCreateInfo.abi_version"));
        }
        // The envelope this backend is created under, read rather than ignored. `open_device`
        // refuses a zero security context and a zero tenant, and a `create` that accepted one
        // would mean the field existed on the struct and nothing on this side ever looked at it.
        if info.security.security_context == 0 || info.security.tenant == 0 {
            return Err(CpuRefusal::Identity(IdentityDefect::SecurityContext));
        }
        // **a further registration is the incarnation's own envelope's**: another security context or tenant would share
        // the one device and its one byte budget with it
        if let Some(first) = self.created_under
            && (first.security_context != info.security.security_context
                || first.tenant != info.security.tenant)
        {
            return Err(CpuRefusal::Identity(IdentityDefect::SecurityContext));
        }
        #[cfg(feature = "fault-injection")]
        if self.fault.panic_in_create {
            injected_panic::in_create();
        }
        #[cfg(feature = "fault-injection")]
        if self.fault.answer_without_writing {
            return Ok(None);
        }
        if self.registrations.is_empty() {
            self.generation = u64::from(info.generation);
            self.created_under = Some(info.security);
        }
        let (raw, generation) = self.raw();
        self.registrations.insert(raw);
        Ok(Some(BackendHandle::new(raw, generation)))
    }

    /// Destroys the backend, refusing while anything it issued is still live.
    pub fn destroy(&mut self, backend: BackendHandle) -> CpuResult<()> {
        let live = self.generation;
        let owner = self.registered(backend);
        let raw = Self::resolve(backend.generation(), live, HandleKind::Backend, owner)?;
        // **one registration of several gives back what it holds and nothing else**: refused, as the last one is, while
        // its own device lists, states, executables, loads or callback live; its devices, queues and allocations go with
        // it; the incarnation, the other registrations' resources and the one byte budget stay
        if self.registrations.len() > 1 {
            return self.destroy_one_of_several(raw);
        }
        if !self.states.is_empty() {
            return Err(CpuRefusal::StillHeld(HandleKind::State));
        }
        if !self.executables.is_empty() || !self.residents.executables.is_empty() {
            return Err(CpuRefusal::StillHeld(HandleKind::Executable));
        }
        if !self.residents.loads.is_empty() {
            return Err(CpuRefusal::StillHeld(HandleKind::Allocation));
        }
        if self.device_lists.values().any(|lists| *lists > 0) {
            return Err(CpuRefusal::StillHeld(HandleKind::Device));
        }
        // each retained acknowledgement's page is refunded to the ledger, to the class it was kept in
        let retired: Vec<(crate::memory_budget::ChargeClass, u64)> = self
            .residents
            .retired
            .values()
            .map(|ack| (ack.class, ack.charge))
            .collect();
        self.residents.retired = BTreeMap::new();
        self.residents.models = BTreeMap::new();
        self.residents.workspaces = BTreeMap::new();
        self.residents.installations = BTreeMap::new();
        for (class, charge) in retired {
            self.refund_memory(class, charge, 0)?;
        }
        self.registrations.clear();
        self.created_under = None;
        self.device_lists.clear();
        self.devices.clear();
        self.queues.clear();
        self.give_back_allocations()?;
        self.events.clear();
        Ok(())
    }

    /// [`Self::destroy`] of registration `raw` while others live: the last destroy's checks over what this registration
    /// holds alone, then its devices with their queues and allocations given back.
    fn destroy_one_of_several(&mut self, raw: u64) -> CpuResult<()> {
        let own: BTreeSet<u64> = self
            .devices
            .iter()
            .filter(|(_, record)| record.registration == raw)
            .map(|(device, _)| *device)
            .collect();
        if self.device_lists.get(&raw).is_some_and(|lists| *lists > 0) {
            return Err(CpuRefusal::StillHeld(HandleKind::Device));
        }
        if self
            .states
            .values()
            .any(|state| own.contains(&state.device))
        {
            return Err(CpuRefusal::StillHeld(HandleKind::State));
        }
        if self
            .executables
            .values()
            .any(|exe| own.contains(&exe.device))
            || self
                .residents
                .executables
                .values()
                .any(|exe| own.contains(&exe.device))
        {
            return Err(CpuRefusal::StillHeld(HandleKind::Executable));
        }
        if own.iter().any(|device| {
            self.residents.device_holds(*device) || self.graphs.device_holds_loads(*device)
        }) {
            return Err(CpuRefusal::StillHeld(HandleKind::Allocation));
        }
        if self.callback_registration == Some(raw) {
            return Err(CpuRefusal::StillHeld(HandleKind::Device));
        }
        // an allocation still live is charged to the memory ledger, as `close_device` refuses it
        if self
            .allocations
            .values()
            .any(|allocation| own.contains(&allocation.device) && !allocation.freed)
        {
            return Err(CpuRefusal::StillHeld(HandleKind::Allocation));
        }
        self.devices.retain(|device, _| !own.contains(device));
        self.queues.retain(|_, queue| !own.contains(&queue.device));
        self.allocations
            .retain(|_, allocation| !own.contains(&allocation.device));
        for device in &own {
            self.residents.installations.remove(device);
        }
        self.device_lists.remove(&raw);
        self.registrations.remove(&raw);
        Ok(())
    }

    /// The devices this backend has, as a descriptor over a buffer the plugin owns.
    pub fn probe(&mut self, backend: BackendHandle) -> CpuResult<&[DeviceEntryRepr]> {
        let live = self.generation;
        let owner = self.registered(backend);
        let raw = Self::resolve(backend.generation(), live, HandleKind::Backend, owner)?;
        *self.device_lists.entry(raw).or_insert(0) += 1;
        Ok(&self.probe_list)
    }

    /// Gives a device list back. The buffer outlives the call; this is the caller saying it is done
    /// with it, and until it does the backend may not be detached.
    pub fn free_device_list(&mut self, backend: BackendHandle) -> CpuResult<()> {
        let live = self.generation;
        let owner = self.registered(backend);
        let raw = Self::resolve(backend.generation(), live, HandleKind::Backend, owner)?;
        if let Some(lists) = self.device_lists.get_mut(&raw) {
            *lists = lists.saturating_sub(1);
        }
        Ok(())
    }

    /// The device handles open now (the one device is open while this is not zero).
    #[must_use]
    pub fn open_devices(&self) -> usize {
        self.devices.len()
    }

    /// Opens one device under one security envelope.
    pub fn open_device(
        &mut self,
        backend: BackendHandle,
        physical: u64,
        security: SecurityEnvelope,
    ) -> CpuResult<DeviceHandle> {
        self.admit_call(GroupFunction::OpenDevice)?;
        let live = self.generation;
        let owner = self.registered(backend);
        let registration = Self::resolve(backend.generation(), live, HandleKind::Backend, owner)?;
        if physical != CPU_PHYSICAL_DEVICE {
            return Err(CpuRefusal::UnknownHandle(HandleKind::Device));
        }
        if security.security_context == 0 || security.tenant == 0 {
            return Err(CpuRefusal::Identity(IdentityDefect::SecurityContext));
        }
        // **a device is opened under the incarnation's own envelope** (ABI 50, A12): another security context or tenant
        // would put its one-budget workspaces on the one device's budget beside this tenant's
        if let Some(created) = self.created_under
            && (created.security_context != security.security_context
                || created.tenant != security.tenant)
        {
            return Err(CpuRefusal::Identity(IdentityDefect::SecurityContext));
        }
        let (raw, generation) = self.raw();
        self.devices.insert(
            raw,
            DeviceRecord {
                physical,
                security,
                registration,
            },
        );
        Ok(DeviceHandle::new(raw, generation))
    }

    // ---- placement (ADR-0039, ABI 14 group 18) --------------------------------------------------

    /// **What this device is, for placement, now** (ADR-0039): one tier of host memory.
    /// `crate::placement` says where each figure comes from.
    pub fn placement_capabilities(
        &mut self,
        device: DeviceHandle,
    ) -> CpuResult<tenta_device::plugin::repr::PlacementCapabilitiesRepr> {
        let figures = self.figures();
        self.placement_report(device, &figures)
    }

    /// The native resident cache stores FP16 keys and values.
    pub fn cache_encodings(
        &mut self,
        device: DeviceHandle,
    ) -> CpuResult<tenta_device::plugin::repr::CacheEncodingRowRepr> {
        self.admit_call(GroupFunction::GetCacheEncodings)?;
        self.device_raw(device)?;
        Ok(tenta_device::plugin::repr::CacheEncodingRowRepr {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::CacheEncodingRowRepr>(),
            pairs: 1,
            reserved: 0,
        })
    }

    /// **The report, from figures the caller read** — the operating system's in production, and a
    /// test's own where a test must hold the report to figures the machine did not choose.
    pub(crate) fn placement_report(
        &mut self,
        device: DeviceHandle,
        figures: &crate::placement::PlacementFigures,
    ) -> CpuResult<tenta_device::plugin::repr::PlacementCapabilitiesRepr> {
        self.admit_call(GroupFunction::GetPlacementCapabilities)?;
        self.device_raw(device)?;
        // **The measured figure** (ADR-0016 amendment of 2026-11-17): `MemAvailable` at this incarnation's first report,
        // with what the ledger had backed then added back, less everything the ledger has reserved since, so the report
        // moves by exactly what this backend holds, whether or not the allocator's pages show in `MemAvailable`; another
        // process's later use is read live at every begin and growth. The resident budget's reserve is the headroom.
        let (reserved, backed) = (self.memory.held(), self.memory.backed());
        let free = figures.available.map(|available| {
            self.placement_base
                .get_or_insert(available.saturating_add(backed))
                .saturating_sub(reserved)
        });
        crate::placement::report(figures, free)
    }

    /// Closes a device, refusing while anything of that device is still open.
    pub fn close_device(&mut self, device: DeviceHandle) -> CpuResult<()> {
        let raw = self.device_raw(device)?;
        if self.queues.values().any(|queue| queue.device == raw) {
            return Err(CpuRefusal::StillHeld(HandleKind::Queue));
        }
        if self
            .allocations
            .values()
            .any(|value| value.device == raw && !value.freed)
        {
            return Err(CpuRefusal::StillHeld(HandleKind::Allocation));
        }
        if self.executables.values().any(|value| value.device == raw)
            || self
                .residents
                .executables
                .values()
                .any(|value| value.device == raw)
        {
            return Err(CpuRefusal::StillHeld(HandleKind::Executable));
        }
        if self.states.values().any(|value| value.device == raw) {
            return Err(CpuRefusal::StillHeld(HandleKind::State));
        }
        if self.graphs.device_holds_loads(raw) || self.residents.device_holds(raw) {
            // A graph load is device memory too: its model and workspace are released first.
            return Err(CpuRefusal::StillHeld(HandleKind::Allocation));
        }
        if self.callback.is_some()
            && self.callback_registration
                == self.devices.get(&raw).map(|record| record.registration)
        {
            // Chapter 34 refuses an unload while a callback is registered (this registration's). The ABI has
            // `register_callback` and no function that takes one back, so the only place this can
            // be enforced is here. See `evidence/TF-P02-028/abi-gaps.md`.
            return Err(CpuRefusal::StillHeld(HandleKind::Device));
        }
        self.residents.installations.remove(&raw);
        self.devices.remove(&raw);
        Ok(())
    }

    /// The descriptor of one device.
    pub fn descriptor(&self, device: DeviceHandle) -> CpuResult<DeviceEntryRepr> {
        let raw = self.device_raw(device)?;
        let physical = self
            .devices
            .get(&raw)
            .map(|record| record.physical)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Device))?;
        self.probe_list
            .iter()
            .find(|entry| entry.physical_device == physical)
            .copied()
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Device))
    }

    /// What this device declares, as the bitset the registry admitted.
    pub fn capabilities(
        &self,
        device: DeviceHandle,
        predicates: u64,
        compliance_scopes: u32,
    ) -> CpuResult<CapabilityBlobRepr> {
        self.device_raw(device)?;
        Ok(CapabilityBlobRepr {
            struct_size: std::mem::size_of::<CapabilityBlobRepr>(),
            predicates,
            // The scopes this backend confirmed, not a literal zero. The zero was this backend's
            // own — `abi-gaps.md` G10 blamed the ABI for a field the registry filled, and the
            // registry gained `PluginDeclaration::with_scopes` for exactly this while the plugin
            // went on writing nothing into it. A planner that asks a device what it is compliant
            // *for* now gets the answer `capability::cpu_scopes` computes.
            compliance_scopes,
            reserved: 0,
        })
    }

    /// Whether the device is alive, which is the one telemetry answer that may not be empty.
    pub fn health(&self, device: DeviceHandle) -> CpuResult<HealthRepr> {
        self.device_raw(device)?;
        Ok(HealthRepr {
            struct_size: std::mem::size_of::<HealthRepr>(),
            healthy: u32::from(self.lifecycle.phase().accepts_work()),
            incarnation: self.generation,
            reset_count: 0,
        })
    }

    /// What this backend was told to do to its own answers.
    ///
    /// This backend has no answer-changing probes: nothing in it reads an environment variable that
    /// drops, narrows or reorders work. That is why the answer is empty — and it is an answer, made
    /// by a backend that was asked, not a value the core assumed for a surface it could not reach.
    pub fn wrong_answer_declaration(
        &self,
        device: DeviceHandle,
    ) -> CpuResult<(bool, Vec<&'static str>)> {
        self.admit_call(GroupFunction::WrongAnswerProbes)?;
        self.device_raw(device)?;
        Ok((false, Vec::new()))
    }

    /// Accepts a subscription for a device that exists.
    ///
    /// The subscription itself is nothing this backend can honour — everything it does completes
    /// inside the call that asked for it, so a subscriber would never be woken — but the ABI calls
    /// `subscribe_events` new work, and a call this phase does not serve is refused here rather
    /// than answered by a function that only validates its device.
    pub fn subscribe_events(&self, device: DeviceHandle) -> CpuResult<()> {
        self.admit_call(GroupFunction::SubscribeEvents)?;
        self.device_raw(device).map(|_| ())
    }

    /// Whether this device handle names a device this incarnation has open.
    pub fn device_is_open(&self, device: DeviceHandle) -> CpuResult<()> {
        self.device_raw(device).map(|_| ())
    }

    fn device_raw(&self, device: DeviceHandle) -> CpuResult<u64> {
        let live = self.generation;
        let found = self
            .devices
            .get_key_value(&device.0.raw)
            .map(|(raw, _)| *raw);
        Self::resolve(device.generation(), live, HandleKind::Device, found)
    }

    fn device_security(&self, raw: u64) -> CpuResult<SecurityEnvelope> {
        self.devices
            .get(&raw)
            .map(|record| record.security)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Device))
    }

    // ---- memory --------------------------------------------------------------------------------

    /// Allocates one buffer on the device.
    pub fn alloc(&mut self, device: DeviceHandle, bytes: u64) -> CpuResult<u64> {
        self.admit_call(GroupFunction::Alloc)?;
        let owner = self.device_raw(device)?;
        let length = usize::try_from(bytes)
            .map_err(|_| CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge))?;
        if length == 0 {
            return Err(CpuRefusal::Shape(crate::error::ShapeDefect::Empty));
        }
        if bytes > CPU_MAX_ALLOCATION_BYTES {
            return Err(CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge));
        }
        if self.allocations.len() >= CPU_ALLOCATION_RECORDS {
            if let Some(retired) = self
                .allocations
                .iter()
                .find(|(_, row)| row.freed)
                .map(|(&raw, _)| raw)
            {
                self.allocations.remove(&retired);
            } else {
                return Err(CpuRefusal::OutOfDeviceMemory);
            }
        }
        let cost = crate::memory_budget::charge(bytes, crate::placement::page_bytes())
            .map_err(|_| CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge))?;
        let grant = self
            .memory
            .request_ordinary(cost)
            .map_err(|short| memory_short(short.why))?;
        let mut buffer = Vec::new();
        if buffer.try_reserve_exact(length).is_err() {
            self.memory.cancel_ordinary(grant);
            return Err(CpuRefusal::OutOfDeviceMemory);
        }
        buffer.resize(length, 0);
        self.memory.map_ordinary(grant);
        let (raw, _) = self.raw();
        self.allocations.insert(
            raw,
            AllocationRecord {
                device: owner,
                bytes: buffer,
                freed: false,
                released: None,
            },
        );
        Ok(raw)
    }

    /// Frees one buffer, zeroing it so nothing that comes later can read what it held.
    pub fn free(&mut self, device: DeviceHandle, allocation: u64) -> CpuResult<()> {
        let owner = self.device_raw(device)?;
        if self.residents.executables.values().any(|e| {
            e.buffers
                .as_ref()
                .is_some_and(|rows| rows.iter().any(|b| b.allocation == allocation))
        }) {
            return Err(CpuRefusal::StillHeld(HandleKind::Executable));
        }
        let record = self
            .allocations
            .get_mut(&allocation)
            .filter(|record| record.device == owner && !record.freed)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Allocation))?;
        let length = record.bytes.len();
        let charge = crate::memory_budget::charge(length as u64, crate::placement::page_bytes())
            .map_err(|_| CpuRefusal::MalformedStruct("CPU free charge"))?;
        let mut backing = std::mem::take(&mut record.bytes);
        std::hint::black_box(&mut backing).fill(0);
        let witness = CpuAllocationReleaseWitness {
            bytes: length,
            zeroed_digest: Sha256::digest(&backing).into(),
        };
        drop(backing);
        record.released = Some(witness);
        record.freed = true;
        self.memory.unmap_ordinary(charge);
        Ok(())
    }

    /// Copies between two allocations of the same device.
    pub fn copy(
        &mut self,
        device: DeviceHandle,
        from: u64,
        to: u64,
        bytes: u64,
    ) -> CpuResult<EventHandle> {
        self.admit_call(GroupFunction::Copy)?;
        let owner = self.device_raw(device)?;
        let length = usize::try_from(bytes)
            .map_err(|_| CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge))?;
        for raw in [from, to] {
            let record = self
                .allocations
                .get(&raw)
                .filter(|record| record.device == owner && !record.freed)
                .ok_or(CpuRefusal::UnknownHandle(HandleKind::Allocation))?;
            if length > record.bytes.len() {
                return Err(CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge));
            }
        }
        if from != to {
            let mut records = self
                .allocations
                .iter_mut()
                .filter(|(raw, _)| **raw == from || **raw == to);
            let (first_raw, first) = records
                .next()
                .ok_or(CpuRefusal::UnknownHandle(HandleKind::Allocation))?;
            let (_, second) = records
                .next()
                .ok_or(CpuRefusal::UnknownHandle(HandleKind::Allocation))?;
            let (source, target) = if *first_raw == from {
                (first, second)
            } else {
                (second, first)
            };
            target.bytes[..length].copy_from_slice(&source.bytes[..length]);
        }
        Ok(self.completed_event())
    }

    /// Copies host bytes into one allocation.
    ///
    /// The host side of chapter 34's execution I/O channel. The slice is lent for the duration of
    /// the call: it is copied into the allocation and nothing about it is kept, which is what makes
    /// "a plugin may not still be reading a host buffer after the call returns" true here by
    /// construction rather than by promise.
    pub fn copy_from_host(
        &mut self,
        device: DeviceHandle,
        allocation: u64,
        offset: u64,
        source: &[u8],
    ) -> CpuResult<EventHandle> {
        self.admit_call(GroupFunction::CopyFromHost)?;
        let owner = self.device_raw(device)?;
        let start = usize::try_from(offset)
            .map_err(|_| CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge))?;
        let end = start
            .checked_add(source.len())
            .ok_or(CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge))?;
        let record = self
            .allocations
            .get_mut(&allocation)
            .filter(|record| record.device == owner && !record.freed)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Allocation))?;
        let slot = record
            .bytes
            .get_mut(start..end)
            .ok_or(CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge))?;
        slot.copy_from_slice(source);
        Ok(self.completed_event())
    }

    /// Copies bytes out of one allocation into host memory the caller owns.
    pub fn copy_to_host(
        &mut self,
        device: DeviceHandle,
        allocation: u64,
        offset: u64,
        destination: &mut [u8],
    ) -> CpuResult<EventHandle> {
        self.admit_call(GroupFunction::CopyToHost)?;
        let owner = self.device_raw(device)?;
        let start = usize::try_from(offset)
            .map_err(|_| CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge))?;
        let end = start
            .checked_add(destination.len())
            .ok_or(CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge))?;
        let record = self
            .allocations
            .get(&allocation)
            .filter(|record| record.device == owner && !record.freed)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Allocation))?;
        let slot = record
            .bytes
            .get(start..end)
            .ok_or(CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge))?;
        destination.copy_from_slice(slot);
        Ok(self.completed_event())
    }

    /// Admits one execution buffer against the allocations this device owns.
    ///
    /// Two checks, and neither is the other's: the ABI's own `admit` refuses a descriptor that is
    /// malformed as a descriptor — null allocation, zero length, an access mode this build does not
    /// define — and this refuses one that is well formed and names a range this device does not
    /// have. A backend that ran the first check only would run against bytes it does not own.
    fn admit_buffer(
        &self,
        owner: u64,
        buffer: ExecutionBufferRepr,
    ) -> CpuResult<(u64, std::ops::Range<usize>)> {
        buffer
            .admit()
            .map_err(|_| CpuRefusal::MalformedStruct("ExecutionBufferRepr"))?;
        let start = usize::try_from(buffer.offset)
            .map_err(|_| CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge))?;
        let length = usize::try_from(buffer.length)
            .map_err(|_| CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge))?;
        let end = start
            .checked_add(length)
            .ok_or(CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge))?;
        let record = self
            .allocations
            .get(&buffer.allocation)
            .filter(|record| record.device == owner && !record.freed)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Allocation))?;
        if record.bytes.len() < end {
            return Err(CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge));
        }
        Ok((buffer.allocation, start..end))
    }

    /// The bytes of one allocation, for the residency answer and for the tests.
    pub fn allocation_bytes(&self, allocation: u64) -> CpuResult<Vec<u8>> {
        self.allocations
            .get(&allocation)
            .filter(|record| !record.freed)
            .map(|record| record.bytes.clone())
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Allocation))
    }

    /// The zeroization witness is formed from the actual bytes before their backing was released.
    #[cfg(feature = "matrix")]
    pub(crate) fn allocation_release_witness(
        &self,
        allocation: u64,
    ) -> CpuResult<CpuAllocationReleaseWitness> {
        self.allocations
            .get(&allocation)
            .and_then(|record| record.released)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Allocation))
    }

    /// Pins or unpins an allocation. On a CPU every allocation is already where the kernels run, so
    /// the residency answer is an event that is already complete rather than a promise.
    pub fn residency(&mut self, device: DeviceHandle, allocation: u64) -> CpuResult<EventHandle> {
        self.admit_call(GroupFunction::Residency)?;
        let owner = self.device_raw(device)?;
        self.allocations
            .get(&allocation)
            .filter(|record| record.device == owner && !record.freed)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Allocation))?;
        Ok(self.completed_event())
    }

    /// Imports memory another process or device owns.
    ///
    /// This backend declares no shared address space and no importable memory, so there is nothing
    /// it could import: the refusal is the honest answer and it is a refusal of the argument, not a
    /// late `Unsupported` — the capability that would make importing meaningful was never declared.
    pub fn import_external_memory(
        &mut self,
        device: DeviceHandle,
        _external: u64,
    ) -> CpuResult<u64> {
        self.admit_call(GroupFunction::ImportExternalMemory)?;
        self.device_raw(device)?;
        Err(CpuRefusal::UnknownHandle(HandleKind::Allocation))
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

    // ---- queues and events ---------------------------------------------------------------------

    /// Creates a queue on one device.
    pub fn create_queue(&mut self, device: DeviceHandle, kind: u32) -> CpuResult<QueueHandle> {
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

    /// Destroys a queue.
    pub fn destroy_queue(&mut self, queue: QueueHandle) -> CpuResult<()> {
        let raw = self.queue_raw(queue)?;
        self.queues.remove(&raw);
        Ok(())
    }

    /// The kind a queue was created with.
    pub fn queue_kind(&self, queue: QueueHandle) -> CpuResult<u32> {
        let raw = self.queue_raw(queue)?;
        self.queues
            .get(&raw)
            .map(|record| record.kind)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Queue))
    }

    fn queue_raw(&self, queue: QueueHandle) -> CpuResult<u64> {
        let live = self.generation;
        let found = self.queues.get_key_value(&queue.0.raw).map(|(raw, _)| *raw);
        Self::resolve(queue.generation(), live, HandleKind::Queue, found)
    }

    /// Admits one submission, deduplicated by its identity.
    ///
    /// A repeat of an identity this backend has already answered gives the same event back and does
    /// not deliver a second callback. That is the whole of at-least-once with a deduplicating
    /// receiver: the sender may repeat, the receiver may not double-count.
    pub fn submit(
        &mut self,
        queue: QueueHandle,
        identity: &BackendSubmitIdentity,
        leases: &[u64],
    ) -> CpuResult<EventHandle> {
        self.admit_call(GroupFunction::Submit)?;
        let queue_raw = self.queue_raw(queue)?;
        let device = self
            .queues
            .get(&queue_raw)
            .map(|record| record.device)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Queue))?;
        self.admit_identity(device, identity)?;
        let key = SubmissionKey::of(identity);
        if let Some(existing) = self.submissions.get(&key) {
            return Ok(EventHandle::new(*existing, self.generation));
        }
        // Every state read lease the submission pins is held for the duration of the request, which
        // is what makes an unload during a submission a refusal rather than a reclaim.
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
        self.submissions.insert(key, raw);
        for _ in leases {
            self.retire(ActiveResource::Lease);
        }
        self.schedule_delivery(key);
        Ok(EventHandle::new(raw, generation))
    }

    fn admit_identity(&self, device: u64, identity: &BackendSubmitIdentity) -> CpuResult<()> {
        if identity.struct_size != std::mem::size_of::<BackendSubmitIdentity>() {
            return Err(CpuRefusal::Identity(IdentityDefect::StructSize));
        }
        if identity.submission_intent == 0 {
            return Err(CpuRefusal::Identity(IdentityDefect::MissingIntent));
        }
        let expected = self.device_security(device)?;
        if expected.security_context != identity.security.security_context {
            return Err(CpuRefusal::Identity(IdentityDefect::SecurityContext));
        }
        if expected.tenant != identity.security.tenant {
            return Err(CpuRefusal::Identity(IdentityDefect::Tenant));
        }
        Ok(())
    }

    /// Records that this submission has been answered, and schedules its callback if it is the
    /// first time.
    ///
    /// The callback is *scheduled* rather than called, and that is a reentrancy rule rather than a
    /// convenience: the core's handler runs on this backend's thread, and calling it while this
    /// backend holds its own lock would deadlock the moment the handler called back in. The
    /// `extern "C"` layer takes it with [`CpuBackend::take_pending_delivery`] after the lock is
    /// dropped.
    fn schedule_delivery(&mut self, key: SubmissionKey) {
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
    pub fn take_pending_delivery(&mut self) -> Option<(CoreCompletionCallback, u32)> {
        self.pending.take()
    }

    /// Records what the core's handler answered, and retires a handler that unwound.
    ///
    /// The status is not decoration. `Status::PANIC` means the core's callback unwound and this
    /// backend's boundary caught it; a handler that unwound once may not be handed the next
    /// completion, so it is retired here — which is also what makes the callback stop blocking
    /// `close_device`.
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

    /// Whether an event has completed.
    pub fn query_event(&self, event: EventHandle) -> CpuResult<u32> {
        let record = self.event_record(event)?;
        Ok(u32::from(record.complete))
    }

    /// Waits for an event and retires the request it belonged to.
    pub fn wait_event(&mut self, event: EventHandle) -> CpuResult<()> {
        let live = self.generation;
        let found = self.events.get_key_value(&event.0.raw).map(|(raw, _)| *raw);
        let raw = Self::resolve(event.generation(), live, HandleKind::Event, found)?;
        let retired = self
            .events
            .get(&raw)
            .map(|record| record.retired)
            .unwrap_or(true);
        if !retired {
            if let Some(record) = self.events.get_mut(&raw) {
                record.retired = true;
            }
            self.retire(ActiveResource::Request);
        }
        Ok(())
    }

    /// Cancels an event.
    ///
    /// Every operation of this backend completes inside its own call, so there is never a window in
    /// which one could be cancelled. Saying so as a refusal is the honest answer; answering `Ok`
    /// would tell a caller that work it can still observe was stopped.
    pub fn cancel_event(&mut self, event: EventHandle) -> CpuResult<()> {
        self.event_record(event)?;
        Err(CpuRefusal::ExecutableNotBound)
    }

    fn event_record(&self, event: EventHandle) -> CpuResult<EventRecord> {
        let live = self.generation;
        let found = self.events.get(&event.0.raw).cloned();
        Self::resolve(event.generation(), live, HandleKind::Event, found)
    }

    /// Registers the callback completions are delivered through.
    pub fn register_callback(
        &mut self,
        device: DeviceHandle,
        callback: CoreCompletionCallback,
        context: u64,
    ) -> CpuResult<()> {
        self.admit_call(GroupFunction::RegisterCallback)?;
        let raw = self.device_raw(device)?;
        let registration = self.devices.get(&raw).map(|record| record.registration);
        // the callback is the process's: another registration's beside it is refused
        if self.callback.is_some() && self.callback_registration != registration {
            return Err(CpuRefusal::StillHeld(HandleKind::Device));
        }
        if self.callback.is_none() {
            self.admit(ActiveResource::Callback)?;
        }
        self.callback = Some(callback);
        self.callback_context = context;
        self.callback_registration = registration;
        Ok(())
    }

    /// Takes the callback back. Not reachable through the ABI; see `host::unregister_callback`.
    pub fn unregister_callback(&mut self) {
        if self.callback.take().is_some() {
            self.callback_context = 0;
            self.callback_registration = None;
            self.retire(ActiveResource::Callback);
        }
    }

    /// How many callbacks this backend has delivered, for the deduplication test.
    #[must_use]
    pub fn deliveries(&self) -> usize {
        self.delivered.len()
    }

    // ---- executable ----------------------------------------------------------------------------

    fn admit_artifact(&self, artifact: &ArtifactRepr) -> CpuResult<CpuRegion> {
        if artifact.len > 0 {
            let bytes = tenta_device::plugin::ffi::read_artifact_bytes(
                GroupFunction::CompileRegion,
                artifact,
            )
            .map_err(|_| CpuRefusal::MalformedStruct("artifact.bytes"))?;
            let digest: [u8; 32] = Sha256::digest(bytes).into();
            if digest != artifact.hash.digest {
                return Err(CpuRefusal::ArtifactHashMismatch);
            }
            let schema_len = artifact.hash.schema_name_len as usize;
            let schema_name = artifact
                .hash
                .schema_name
                .get(..schema_len)
                .ok_or(CpuRefusal::ArtifactHashMismatch)?;
            if schema_name != region::REGION_SCHEMA_NAME
                || artifact.hash.schema_version != region::REGION_SCHEMA_VERSION
            {
                return Err(CpuRefusal::ArtifactHashMismatch);
            }
            region::CpuRegion::from_canonical_bytes(bytes)
        } else {
            let region = region::resolve(&artifact.hash).ok_or(CpuRefusal::UnknownRegion)?;
            region.admit()
        }
    }

    /// Turns an artifact into an executable, verifying its content address and admitting its shape.
    pub fn compile_region(
        &mut self,
        device: DeviceHandle,
        artifact: &ArtifactRepr,
    ) -> CpuResult<ExecutableHandle> {
        self.admit_call(GroupFunction::CompileRegion)?;
        let owner = self.device_raw(device)?;
        let region = self.admit_artifact(artifact)?;
        let q8 = if region.operation == CpuOperation::Q8RowDot {
            Some(Q8ExecutionContext::admit(&region)?)
        } else {
            None
        };
        let backing = region.backing();
        let (raw, generation) = self.raw();
        self.executables.insert(
            raw,
            ExecutableRecord {
                device: owner,
                region,
                backing,
                q8,
                constraint: None,
                allocations: Vec::new(),
                rebind_candidate: false,
                invalidated: false,
                outputs: None,
                executed: BTreeMap::new(),
            },
        );
        Ok(ExecutableHandle::new(raw, generation))
    }

    /// Unloads an executable.
    pub fn unload_region(&mut self, executable: ExecutableHandle) -> CpuResult<()> {
        let raw = self.executable_raw(executable)?;
        if self
            .states
            .values()
            .any(|state| state.bound_to == Some(raw))
        {
            return Err(CpuRefusal::StillHeld(HandleKind::State));
        }
        self.executables.remove(&raw);
        Ok(())
    }

    /// The binding schema of an executable, as a content address.
    pub fn binding_schema(&self, executable: ExecutableHandle) -> CpuResult<ContentHashRepr> {
        let raw = self.executable_raw(executable)?;
        let region = self
            .executables
            .get(&raw)
            .map(|record| record.region)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Executable))?;
        let mut bytes = region.canonical_bytes();
        bytes.extend_from_slice(b"binding-schema");
        let digest: [u8; 32] = Sha256::digest(&bytes).into();
        let mut address = region.content_hash();
        address.digest = digest;
        Ok(address)
    }

    /// Binds an executable to its stable constraint.
    pub fn bind(
        &mut self,
        executable: ExecutableHandle,
        info: &BindInfoRepr,
        allocations: &[ExecutionBufferRepr],
    ) -> CpuResult<()> {
        self.admit_call(GroupFunction::Bind)?;
        if info.struct_size != std::mem::size_of::<BindInfoRepr>() {
            return Err(CpuRefusal::MalformedStruct("BindInfoRepr"));
        }
        if info.carries_exact_requirement != 0 {
            return Err(CpuRefusal::BindCarriesExactRequirement);
        }
        let raw = self.executable_raw(executable)?;
        let device = self
            .executables
            .get(&raw)
            .map(|record| record.device)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Executable))?;
        let expected = self.device_security(device)?;
        if expected.security_context != info.security.security_context {
            return Err(CpuRefusal::Identity(IdentityDefect::SecurityContext));
        }
        if expected.tenant != info.security.tenant {
            return Err(CpuRefusal::Identity(IdentityDefect::Tenant));
        }
        // The stable allocations the constraint covers, checked against this device before the
        // executable remembers them. A bind that named a range this device does not own would make
        // every later execute against it a read of somebody else's bytes.
        for buffer in allocations {
            self.admit_buffer(device, *buffer)?;
        }
        if let Some(record) = self.executables.get_mut(&raw) {
            record.constraint = Some(info.constraint_profile);
            record.allocations = allocations.to_vec();
        }
        Ok(())
    }

    /// Prepares a rebind candidate: a complete second executable, published or aborted later.
    pub fn prepare_rebind(
        &mut self,
        executable: ExecutableHandle,
        info: &BindInfoRepr,
    ) -> CpuResult<ExecutableHandle> {
        self.admit_call(GroupFunction::PrepareRebind)?;
        if info.carries_exact_requirement != 0 {
            return Err(CpuRefusal::BindCarriesExactRequirement);
        }
        let raw = self.executable_raw(executable)?;
        let mut candidate = self
            .executables
            .get(&raw)
            .cloned()
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Executable))?;
        candidate.constraint = Some(info.constraint_profile);
        candidate.rebind_candidate = true;
        candidate.outputs = None;
        candidate.executed = BTreeMap::new();
        let (new_raw, generation) = self.raw();
        self.executables.insert(new_raw, candidate);
        Ok(ExecutableHandle::new(new_raw, generation))
    }

    /// Publishes a prepared rebind onto the executable it was prepared from.
    pub fn publish_rebind(
        &mut self,
        executable: ExecutableHandle,
        candidate: ExecutableHandle,
    ) -> CpuResult<()> {
        self.admit_call(GroupFunction::PublishRebind)?;
        let target = self.executable_raw(executable)?;
        let source = self.executable_raw(candidate)?;
        let prepared = self
            .executables
            .get(&source)
            .filter(|record| record.rebind_candidate)
            .cloned()
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Executable))?;
        if let Some(record) = self.executables.get_mut(&target) {
            record.constraint = prepared.constraint;
        }
        self.executables.remove(&source);
        Ok(())
    }

    /// Aborts a prepared rebind, leaving the executable it was prepared from untouched.
    pub fn abort_rebind(&mut self, candidate: ExecutableHandle) -> CpuResult<()> {
        let raw = self.executable_raw(candidate)?;
        self.executables
            .get(&raw)
            .filter(|record| record.rebind_candidate)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Executable))?;
        self.executables.remove(&raw);
        Ok(())
    }

    /// Marks an executable unusable. Every later execute against it is refused.
    pub fn invalidate(&mut self, executable: ExecutableHandle) -> CpuResult<()> {
        let raw = self.executable_raw(executable)?;
        if let Some(record) = self.executables.get_mut(&raw) {
            record.invalidated = true;
        }
        Ok(())
    }

    fn executable_raw(&self, executable: ExecutableHandle) -> CpuResult<u64> {
        let live = self.generation;
        let found = self
            .executables
            .get_key_value(&executable.0.raw)
            .map(|(raw, _)| *raw);
        Self::resolve(executable.generation(), live, HandleKind::Executable, found)
    }

    /// Runs one region, once per submission identity.
    ///
    /// The preconditions and the publication contracts belong to this submission and are read here
    /// rather than remembered from the last one: the digest that comes back is computed from the
    /// slice that arrived, which is what makes "the plugin does not cache preconditions" a
    /// comparison on the core's side rather than a promise on this one.
    pub fn execute(
        &mut self,
        executable: ExecutableHandle,
        identity: &BackendSubmitIdentity,
        preconditions: &[StateRepresentationRequirementRepr],
        publication_contracts: &[ContentHashRepr],
        buffers: ExecutionBuffers<'_>,
    ) -> CpuResult<ExecuteResultRepr> {
        self.admit_call(GroupFunction::Execute)?;
        if preconditions.is_empty() || publication_contracts.is_empty() {
            return Err(CpuRefusal::ExecuteWithoutPreconditions);
        }
        let raw = self.executable_raw(executable)?;
        // **Borrowed, not cloned.** This used to take a copy of the whole record — the region, its
        // backing rows, the bound allocations and every submission key this executable has already
        // answered — on every execute, to end a borrow that the reads below do not need ended:
        // `admit_identity`, `admit_buffer` and `run_region` all take `&self` or a shared slice, and
        // the one `&mut self` call (`write_outputs`) comes after the last read of the record. It is
        // the defect the AMD backend removed in ADR-0034 Stage 3 S1, in the one other backend that
        // had it. Nothing about what is read, refused or answered changes.
        let record = self
            .executables
            .get(&raw)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Executable))?;
        if record.invalidated {
            return Err(CpuRefusal::UnknownHandle(HandleKind::Executable));
        }
        if record.constraint.is_none() {
            return Err(CpuRefusal::ExecutableNotBound);
        }
        self.admit_identity(record.device, identity)?;
        #[cfg(feature = "fault-injection")]
        if self.fault.panic_in_execute {
            injected_panic::in_execute();
        }
        let digest = precondition_digest(preconditions);
        let key = SubmissionKey::of(identity);
        // Every declared buffer is admitted before anything runs, reads and writes alike: a range
        // this device does not own is refused rather than skipped, so an execute either has all of
        // its buffers or none of them.
        let mut writable = Vec::new();
        // A declared input buffer is refused rather than admitted and dropped. This backend's
        // regions are content-addressed and carry their own backing, so the rows a kernel reads
        // come from the address and never from a caller's allocation: a buffer declared as an input
        // would be bytes nothing reads. It used to be admitted, checked for readability and then
        // discarded with no refusal and no signal, which is the accepted-and-ignored shape a caller
        // cannot tell from a read. The one honest answer a backend that reads no input can give is
        // to say so.
        if !buffers.inputs.is_empty() {
            return Err(CpuRefusal::MalformedStruct(
                "execution input buffer: this backend's regions carry their own backing",
            ));
        }
        for buffer in buffers.outputs {
            let (allocation, range) = self.admit_buffer(record.device, *buffer)?;
            if !buffer.is_writable() {
                return Err(CpuRefusal::MalformedStruct("output buffer is not writable"));
            }
            writable.push((allocation, range));
        }
        if let Some(existing) = record.executed.get(&key) {
            return Ok(ExecuteResultRepr {
                struct_size: std::mem::size_of::<ExecuteResultRepr>(),
                event: EventHandle::new(*existing, self.generation),
                observed_submission_intent: identity.submission_intent,
                observed_precondition_digest: digest,
                observed_security: identity.security,
                // A repeat of a submission this backend already answered writes nothing: the bytes
                // it produced were written by the first one, and reporting them again would tell
                // the core an output buffer was filled twice.
                output_bytes_written: 0,
            });
        }
        let rows = record.region.gather(&record.backing);
        let mut budget = record
            .q8
            .as_ref()
            .map(|context| tenta_quant::BlockDecodeBudget::new(context.limits));
        let outputs = run_region(&record.region, &rows, record.q8.as_ref(), budget.as_mut())?;
        let written = self.write_outputs(&outputs, &writable)?;
        // The event is complete and retired the moment it is minted, and no `ActiveResource` is
        // admitted behind it, for the same reason `copy` and `residency` mint theirs that way: this
        // execute finished inside its own call, so there is nothing outstanding to wait for.
        //
        // It used to admit an `ActiveResource::Request`. The only function in this ABI that retires
        // one is `wait_event`, which belongs to the queues/events group this backend may not offer
        // and which `BackendAdapter` does not carry either — so a single execute left a request
        // outstanding for the life of the process, and `quiesce`, `release_devices` and `detach`
        // refused forever. A backend may not admit what nothing it offers can retire;
        // `an_execute_leaves_no_request_that_only_an_unoffered_function_could_retire` is the test.
        let event = self.completed_event();
        let (event_raw, generation) = (event.0.raw, event.generation());
        if let Some(record) = self.executables.get_mut(&raw) {
            record.outputs = Some(outputs);
            record.executed.insert(key, event_raw);
        }
        self.schedule_delivery(key);
        Ok(ExecuteResultRepr {
            struct_size: std::mem::size_of::<ExecuteResultRepr>(),
            event: EventHandle::new(event_raw, generation),
            observed_submission_intent: identity.submission_intent,
            observed_precondition_digest: digest,
            observed_security: identity.security,
            output_bytes_written: written,
        })
    }

    /// Writes what a region produced into the output buffers the submission declared.
    ///
    /// Little-endian, in the order the buffers arrived, and every value of every row: a buffer that
    /// cannot hold what the region produced is refused rather than filled part-way, because a
    /// partial answer that reported its own length would still read as an answer.
    fn write_outputs(
        &mut self,
        outputs: &[CpuRegionOutput],
        writable: &[(u64, std::ops::Range<usize>)],
    ) -> CpuResult<u64> {
        if writable.is_empty() {
            return Ok(0);
        }
        let mut produced = Vec::new();
        for output in outputs {
            match output {
                CpuRegionOutput::Floats(values) => {
                    for value in values {
                        produced.extend_from_slice(&value.to_le_bytes());
                    }
                }
                CpuRegionOutput::Words(values) => {
                    for value in values {
                        produced.extend_from_slice(&value.to_le_bytes());
                    }
                }
            }
        }
        let capacity = writable
            .iter()
            .fold(0_usize, |total, (_, range)| total + range.len());
        if capacity < produced.len() {
            return Err(CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge));
        }
        let mut cursor = 0_usize;
        for (allocation, range) in writable {
            let end = (cursor + range.len()).min(produced.len());
            let Some(chunk) = produced.get(cursor..end) else {
                break;
            };
            if chunk.is_empty() {
                break;
            }
            let record = self
                .allocations
                .get_mut(allocation)
                .ok_or(CpuRefusal::UnknownHandle(HandleKind::Allocation))?;
            let start = range.start;
            let slot = record
                .bytes
                .get_mut(start..start + chunk.len())
                .ok_or(CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge))?;
            slot.copy_from_slice(chunk);
            cursor = end;
        }
        u64::try_from(cursor).map_err(|_| CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge))
    }

    /// The region an executable runs.
    pub fn region_of(&self, executable: ExecutableHandle) -> CpuResult<CpuRegion> {
        let raw = self.executable_raw(executable)?;
        self.executables
            .get(&raw)
            .map(|record| record.region)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Executable))
    }

    /// The rows an executable read. Not reachable through the ABI; see `host::region_inputs`.
    pub fn inputs_of(&self, executable: ExecutableHandle) -> CpuResult<Vec<CpuRowInputs>> {
        let raw = self.executable_raw(executable)?;
        self.executables
            .get(&raw)
            .map(|record| record.region.gather(&record.backing))
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Executable))
    }

    /// What an executable produced. Not reachable through the ABI; see `host::region_outputs`.
    pub fn outputs_of(&self, executable: ExecutableHandle) -> CpuResult<Vec<CpuRegionOutput>> {
        let raw = self.executable_raw(executable)?;
        self.executables
            .get(&raw)
            .and_then(|record| record.outputs.clone())
            .ok_or(CpuRefusal::ExecutableNotBound)
    }

    // ---- state ---------------------------------------------------------------------------------

    /// Materialises a state representation of the one profile this backend has.
    pub fn materialize_state(
        &mut self,
        device: DeviceHandle,
        requirement: &StateRepresentationRequirementRepr,
    ) -> CpuResult<StateHandle> {
        self.admit_call(GroupFunction::MaterializeState)?;
        let owner = self.device_raw(device)?;
        if requirement.struct_size != std::mem::size_of::<StateRepresentationRequirementRepr>() {
            return Err(CpuRefusal::MalformedStruct(
                "StateRepresentationRequirementRepr",
            ));
        }
        let name = requirement
            .profile
            .name()
            .map_err(|_| CpuRefusal::MalformedStruct("StateRepresentationRequirement.profile"))?;
        if name != CPU_STATE_PROFILE {
            return Err(CpuRefusal::MalformedStruct(
                "StateRepresentationRequirement.profile",
            ));
        }
        // This backend keeps state in host memory as it is, so it can honour an exact requirement
        // and nothing else. A lossy one would need an encoding profile it never declared.
        if requirement.is_exact == 0 {
            return Err(CpuRefusal::MalformedStruct(
                "StateRepresentationRequirement.is_exact",
            ));
        }
        self.admit(ActiveResource::Lease)?;
        let (raw, generation) = self.raw();
        self.states.insert(
            raw,
            StateRecord {
                device: owner,
                profile: requirement.profile,
                blocks: Vec::new(),
                generation: 1,
                bound_to: None,
                async_leases: Vec::new(),
            },
        );
        Ok(StateHandle::new(raw, generation))
    }

    /// Binds a state representation to an executable, or unbinds it.
    ///
    /// A null executable is the unbind. It is spelled this way because the ABI has no
    /// `unbind_state`, and a state that can never be unbound is a state that can never be released
    /// — which would make the draining lifecycle unreachable for any backend that binds one.
    pub fn bind_state(
        &mut self,
        state: StateHandle,
        executable: ExecutableHandle,
    ) -> CpuResult<()> {
        if executable.is_null() {
            // The unbind, and it is admitted while draining. `GroupFunction::BindState` is classed
            // `NewWork`, which is right for the bind and wrong for this half: unbinding is the only
            // way a bound state can ever reach `release_state`, so refusing it while draining would
            // make the drain unable to finish — the very thing the classification exists to
            // prevent. The conflation of two admissions under one function is reported as an ABI
            // gap rather than resolved here.
            self.admit_class(DrainingAdmission::Drain)?;
            let state_raw = self.state_raw(state)?;
            if let Some(record) = self.states.get_mut(&state_raw) {
                record.bound_to = None;
            }
            return Ok(());
        }
        self.admit_call(GroupFunction::BindState)?;
        let state_raw = self.state_raw(state)?;
        let executable_raw = self.executable_raw(executable)?;
        let device = self
            .executables
            .get(&executable_raw)
            .map(|record| record.device)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::Executable))?;
        let owner = self
            .states
            .get(&state_raw)
            .map(|record| record.device)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::State))?;
        if owner != device {
            return Err(CpuRefusal::Identity(IdentityDefect::SecurityContext));
        }
        if let Some(record) = self.states.get_mut(&state_raw) {
            record.bound_to = Some(executable_raw);
        }
        Ok(())
    }

    /// Forks a state representation. The copy is taken now, so the two never share a block.
    pub fn fork_state(&mut self, state: StateHandle) -> CpuResult<StateHandle> {
        self.admit_call(GroupFunction::ForkState)?;
        let raw = self.state_raw(state)?;
        let mut forked = self
            .states
            .get(&raw)
            .cloned()
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::State))?;
        forked.bound_to = None;
        forked.async_leases = Vec::new();
        self.admit(ActiveResource::Lease)?;
        let (new_raw, generation) = self.raw();
        self.states.insert(new_raw, forked);
        Ok(StateHandle::new(new_raw, generation))
    }

    /// Appends blocks, answering with the event and the leases that hold the object set together.
    pub fn append_state(
        &mut self,
        state: StateHandle,
        range: &BlockRangeRepr,
    ) -> CpuResult<(EventHandle, u64)> {
        self.admit_call(GroupFunction::AppendState)?;
        let raw = self.state_raw(state)?;
        if range.block_count == 0 {
            return Err(CpuRefusal::Shape(crate::error::ShapeDefect::Empty));
        }
        let current = self
            .states
            .get(&raw)
            .map(|record| record.blocks.len() as u64)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::State))?;
        if current.saturating_add(range.block_count) > CPU_STATE_MAX_BLOCKS {
            return Err(CpuRefusal::Shape(crate::error::ShapeDefect::TooLarge));
        }
        if range.first_block != current {
            return Err(CpuRefusal::Shape(crate::error::ShapeDefect::Empty));
        }
        let (event_raw, generation) = self.raw();
        let mut leases = Vec::with_capacity(range.block_count as usize);
        for _ in 0..range.block_count {
            let (lease, _) = self.raw();
            leases.push(lease);
        }
        let representation_lease = {
            let (lease, _) = self.raw();
            lease
        };
        if let Some(record) = self.states.get_mut(&raw) {
            for index in 0..range.block_count {
                let mut block = vec![0_u8; CPU_STATE_BLOCK_BYTES];
                let stamp = current.saturating_add(index).to_le_bytes();
                if let Some(slot) = block.get_mut(..stamp.len()) {
                    slot.copy_from_slice(&stamp);
                }
                record.blocks.push(block);
            }
            record.generation = record.generation.saturating_add(1);
            record.async_leases = leases;
        }
        self.events.insert(
            event_raw,
            EventRecord {
                complete: true,
                retired: true,
            },
        );
        Ok((
            EventHandle::new(event_raw, generation),
            representation_lease,
        ))
    }

    /// The per-block replica leases of the last asynchronous operation on this state.
    pub fn async_leases(&self, state: StateHandle) -> CpuResult<&[u64]> {
        let raw = self.state_raw(state)?;
        self.states
            .get(&raw)
            .map(|record| record.async_leases.as_slice())
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::State))
    }

    /// The content address of everything this state holds.
    pub fn checkpoint_state(&mut self, state: StateHandle) -> CpuResult<ContentHashRepr> {
        self.admit_call(GroupFunction::CheckpointState)?;
        let raw = self.state_raw(state)?;
        let record = self
            .states
            .get(&raw)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::State))?;
        let mut hasher = Sha256::new();
        hasher.update(b"tentaforge.cpu-state\0");
        hasher.update(record.generation.to_le_bytes());
        hasher.update((record.blocks.len() as u64).to_le_bytes());
        for block in &record.blocks {
            hasher.update(block);
        }
        let digest: [u8; 32] = hasher.finalize().into();
        let mut schema_name = [0_u8; 32];
        let name = b"tentaforge.cpu-state";
        if let Some(slot) = schema_name.get_mut(..name.len()) {
            slot.copy_from_slice(name);
        }
        let address = ContentHashRepr {
            digest,
            schema_name,
            schema_version: 1,
            schema_name_len: u32::try_from(name.len()).unwrap_or(0),
        };
        if !self.checkpoints.contains(&address) {
            self.checkpoints.push(address);
        }
        Ok(address)
    }

    /// Exports a state representation.
    ///
    /// The export takes a checkpoint first, and that is the whole point of the call rather than a
    /// side effect: `checkpoint_state` is what records the content address in this backend's
    /// checkpoint index, and `import_state` refuses an address that is not in it. An export whose
    /// address nothing recorded would produce a representation nobody could import.
    pub fn export_state(&mut self, state: StateHandle) -> CpuResult<(EventHandle, u64)> {
        self.admit_call(GroupFunction::ExportState)?;
        self.checkpoint_state(state)?;
        let raw = self.state_raw(state)?;
        let (event_raw, generation) = self.raw();
        let (lease, _) = self.raw();
        let (replica, _) = self.raw();
        if let Some(record) = self.states.get_mut(&raw) {
            record.async_leases = vec![replica];
        }
        self.events.insert(
            event_raw,
            EventRecord {
                complete: true,
                retired: true,
            },
        );
        Ok((EventHandle::new(event_raw, generation), lease))
    }

    /// Refuses to import a state representation, and says why the refusal is the honest answer.
    ///
    /// `import_state`'s out-parameter is an `AsyncStateResultRepr`: an event, its block replica
    /// leases and a representation generation lease. There is no `StateHandle` in it. So a
    /// representation this call materialised would be one the caller can never name — and
    /// `release_state`, the only function in this ABI that retires the lease such a representation
    /// holds, takes exactly that handle.
    ///
    /// It used to materialise one anyway. One successful import then left a lease nothing offered
    /// could give back: `quiesce` refused with `StillHeldResource(Lease)` for the life of the
    /// process, `destroy` refused with `StillHeld(State)`, and `detach` was unreachable. The card's
    /// contract is that a gap in the ABI is reported and never worked around, and creating an
    /// unreachable resource is the working-around. Reported as G7 in
    /// `evidence/TF-P02-028/abi-gaps.md`, and routed to `TF-P02-011`: closing it is a field on
    /// `AsyncStateResultRepr`, which is that card's contract and not this one's.
    ///
    /// The address is still checked first, so a caller learns which of the two refusals it got by
    /// the order it can reproduce: an address nobody checkpointed is refused as an unknown region
    /// whether or not this gap is ever closed.
    pub fn import_state(
        &mut self,
        device: DeviceHandle,
        address: &ContentHashRepr,
    ) -> CpuResult<()> {
        self.admit_call(GroupFunction::ImportState)?;
        self.device_raw(device)?;
        if !self.checkpoints.contains(address) {
            return Err(CpuRefusal::UnknownRegion);
        }
        Err(CpuRefusal::UnaddressableAnswer(
            "import_state: the ABI answers with an event and leases and no StateHandle",
        ))
    }

    /// Releases a state representation, refusing while it is bound.
    pub fn release_state(&mut self, state: StateHandle) -> CpuResult<()> {
        let raw = self.state_raw(state)?;
        let bound = self
            .states
            .get(&raw)
            .map(|record| record.bound_to.is_some())
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::State))?;
        if bound {
            return Err(CpuRefusal::StillHeld(HandleKind::Executable));
        }
        // The blocks are zeroed before the map drops them, so a later allocation cannot read what
        // this state held.
        if let Some(record) = self.states.get_mut(&raw) {
            for block in &mut record.blocks {
                block.iter_mut().for_each(|byte| *byte = 0);
            }
        }
        self.states.remove(&raw);
        self.retire(ActiveResource::Lease);
        Ok(())
    }

    /// The bytes of one state block, for the zeroization test and for the checkpoint.
    pub fn state_block(&self, state: StateHandle, block: usize) -> CpuResult<Vec<u8>> {
        let raw = self.state_raw(state)?;
        self.states
            .get(&raw)
            .and_then(|record| record.blocks.get(block).cloned())
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::State))
    }

    /// The generation of a state representation.
    pub fn state_generation(&self, state: StateHandle) -> CpuResult<u64> {
        let raw = self.state_raw(state)?;
        self.states
            .get(&raw)
            .map(|record| record.generation)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::State))
    }

    /// Commits an ordered set of representation transitions at a safe point.
    pub fn maintenance_commit(
        &mut self,
        state: StateHandle,
        safe_point: &ContentHashRepr,
        transitions: &[StateTransitionRepr],
    ) -> CpuResult<EventHandle> {
        self.admit_call(GroupFunction::MaintenanceCommit)?;
        let raw = self.state_raw(state)?;
        if transitions.is_empty() {
            return Err(CpuRefusal::Shape(crate::error::ShapeDefect::Empty));
        }
        if *safe_point == ContentHashRepr::ZERO {
            return Err(CpuRefusal::MalformedStruct("MaintenanceCommit.safe_point"));
        }
        let current = self
            .states
            .get(&raw)
            .map(|record| record.profile)
            .ok_or(CpuRefusal::UnknownHandle(HandleKind::State))?;
        let mut profile = current;
        for transition in transitions {
            // The transitions are applied in the order they arrived, and each one has to start
            // where the previous one ended. A set that does not chain is a set nothing put in
            // order, and applying it would publish a representation nobody asked for.
            if transition.from != profile {
                return Err(CpuRefusal::MalformedStruct("StateTransition.from"));
            }
            if transition.admission == ContentHashRepr::ZERO {
                return Err(CpuRefusal::MalformedStruct("StateTransition.admission"));
            }
            profile = transition.to;
        }
        let (event_raw, generation) = self.raw();
        if let Some(record) = self.states.get_mut(&raw) {
            record.profile = profile;
            record.generation = record.generation.saturating_add(1);
        }
        self.events.insert(
            event_raw,
            EventRecord {
                complete: true,
                retired: true,
            },
        );
        Ok(EventHandle::new(event_raw, generation))
    }

    fn state_raw(&self, state: StateHandle) -> CpuResult<u64> {
        let live = self.generation;
        let found = self.states.get_key_value(&state.0.raw).map(|(raw, _)| *raw);
        Self::resolve(state.generation(), live, HandleKind::State, found)
    }

    /// Whether a deliberate `BUSY` is due for a graph abort (`true`) or model release (`false`),
    /// counting it down. Always `false` without `fault-injection`.
    pub(crate) fn take_graph_busy(&mut self, abort: bool) -> bool {
        if !cfg!(feature = "fault-injection") {
            return false;
        }
        let counter = if abort {
            &mut self.fault.busy_graph_aborts
        } else {
            &mut self.fault.busy_graph_model_releases
        };
        if *counter == 0 {
            return false;
        }
        *counter -= 1;
        true
    }

    /// Switches on one deliberate misbehaviour. Only reachable with `fault-injection`.
    pub fn inject(&mut self, fault: CpuFault) {
        self.fault = fault;
    }
}

/// The two deliberate panics, and the only place in this crate where a panic is the subject rather
/// than a defect: `panic_does_not_cross_the_ffi_boundary` needs something to panic. Compiled only
/// with the `fault-injection` feature, so the shipped library contains neither of them.
#[cfg(feature = "fault-injection")]
mod injected_panic {
    #![allow(clippy::panic)]

    pub fn in_create() -> ! {
        panic!("the CPU backend was told to panic in create")
    }

    pub fn in_execute() -> ! {
        panic!("the CPU backend was told to panic in execute")
    }
}

/// The profile every state representation of this backend carries.
pub fn cpu_state_profile() -> CpuResult<ProfileRefRepr> {
    ProfileRefRepr::new(
        CPU_STATE_PROFILE,
        1,
        ContentHashRepr::ZERO,
        ContentHashRepr::ZERO,
    )
    .map_err(|_| CpuRefusal::MalformedStruct("cpu state profile"))
}

/// Runs one region over its gathered rows.
fn run_region(
    region: &CpuRegion,
    rows: &[CpuRowInputs],
    q8: Option<&Q8ExecutionContext>,
    mut budget: Option<&mut tenta_quant::BlockDecodeBudget>,
) -> CpuResult<Vec<CpuRegionOutput>> {
    let mut outputs = Vec::with_capacity(rows.len());
    for row in rows {
        let output = match region.operation {
            CpuOperation::FillU32 => CpuRegionOutput::Words(kernels::fill_u32(
                (region.seed & 0xffff_ffff) as u32,
                row.primary.len(),
            )),
            CpuOperation::ResidualAdd => {
                CpuRegionOutput::Floats(kernels::residual_add(&row.primary, &row.secondary)?)
            }
            CpuOperation::RmsNorm => CpuRegionOutput::Floats(kernels::rms_norm(
                &row.primary,
                &row.secondary,
                region.scalar(),
            )?),
            CpuOperation::GatedSilu => {
                CpuRegionOutput::Floats(kernels::gated_silu(&row.primary, &row.secondary)?)
            }
            CpuOperation::RotaryInterleaved => CpuRegionOutput::Floats(
                kernels::rotary_interleaved(&row.primary, region.position, region.scalar())?,
            ),
            CpuOperation::Q8RowDot => {
                let context = q8.ok_or(CpuRefusal::MalformedStruct("Q8 execution context"))?;
                let budget = budget
                    .as_deref_mut()
                    .ok_or(CpuRefusal::MalformedStruct("Q8 decode budget"))?;
                CpuRegionOutput::Floats(vec![kernels::q8_0_row_dot(
                    &context.registry,
                    &context.storage,
                    budget,
                    &row.blocks,
                    &row.primary,
                )?])
            }
        };
        outputs.push(output);
    }
    Ok(outputs)
}

/// The one instance of this plugin's state.
pub fn backend() -> MutexGuard<'static, CpuBackend> {
    static STATE: OnceLock<Mutex<CpuBackend>> = OnceLock::new();
    let cell = STATE.get_or_init(|| Mutex::new(CpuBackend::new()));
    match cell.lock() {
        Ok(guard) => guard,
        // A poisoned lock is a test that panicked on purpose while holding it. The state is still
        // readable and `reset` is what the next test calls; recovering is right here and would not
        // be right in a library that had no such reset.
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Clears everything this plugin remembers.
pub fn reset() {
    let mut state = backend();
    *state = CpuBackend::new();
}

#[cfg(test)]
mod q8_budget_tests {
    use super::*;

    #[test]
    fn one_execute_budget_spans_both_actual_region_rows() {
        let region = CpuRegion {
            operation: CpuOperation::Q8RowDot,
            rows: 2,
            row_elements: 64,
            ragged_step: 32,
            stride: 1,
            distribution: region::InputDistribution::Uniform,
            scalar_bits: 0,
            position: 0,
            seed: 7,
        }
        .admit()
        .expect("original admitted Q8 geometry");
        let context = Q8ExecutionContext::admit(&region).expect("actual compile context");
        assert_eq!(
            context.limits,
            tenta_quant::BlockDecodeLimits {
                blocks: 3,
                input_bytes: 102,
                output_elements: 96
            }
        );
        let mut bytes = [1_u8; 34];
        bytes[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        let rows: Vec<_> = (0..region.rows)
            .map(|row| CpuRowInputs {
                primary: vec![1.0; region.row_len(row)],
                secondary: Vec::new(),
                blocks: bytes.repeat(region.row_len(row) / 32),
            })
            .collect();
        let mut short = tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks: 2,
            input_bytes: 102,
            output_elements: 96,
        });
        assert_eq!(
            run_region(&region, &rows, Some(&context), Some(&mut short)),
            Err(CpuRefusal::Numeric(tenta_quant::NumericError::BlockDecode(
                tenta_quant::BlockDecodeDefect::BlockLimit
            )))
        );
        assert_eq!(
            (short.blocks(), short.input_bytes(), short.output_elements()),
            (2, 68, 64)
        );
        let mut full = tenta_quant::BlockDecodeBudget::new(context.limits);
        assert_eq!(
            run_region(&region, &rows, Some(&context), Some(&mut full)),
            Ok(vec![
                CpuRegionOutput::Floats(vec![64.0]),
                CpuRegionOutput::Floats(vec![32.0])
            ])
        );
        assert_eq!(
            (full.blocks(), full.input_bytes(), full.output_elements()),
            (3, 102, 96)
        );
    }

    #[test]
    fn actual_q8_replay_skips_decode_and_a_new_submission_requires_its_budget() {
        let world = crate::matrix::CpuWorld::fixed();
        let mut backend = CpuBackend::new();
        let handle = backend
            .create(&world.create_info(1))
            .expect("create")
            .expect("actual handle");
        let device = backend
            .open_device(handle, world.physical_device, world.security)
            .expect("open");
        let region = CpuRegion {
            operation: CpuOperation::Q8RowDot,
            rows: 2,
            row_elements: 64,
            ragged_step: 32,
            stride: 1,
            distribution: region::InputDistribution::Uniform,
            scalar_bits: 0,
            position: 0,
            seed: 7,
        };
        let bytes = region.canonical_bytes();
        let executable = backend
            .compile_region(device, &ArtifactRepr::of(region.content_hash(), &bytes))
            .expect("compile the actual Q8 region");
        backend
            .bind(executable, &crate::matrix::probe_bind(&world), &[])
            .expect("bind");
        let info = crate::matrix::execute_probe(&world);
        let preconditions = crate::matrix::probe_preconditions();
        let contracts = crate::matrix::probe_contracts();
        let first = backend
            .execute(
                executable,
                &info.identity,
                &preconditions,
                &contracts,
                crate::matrix::no_buffers(),
            )
            .expect("original nonreplayed execution");
        let record = backend
            .executables
            .get_mut(&executable.0.raw)
            .expect("retained actual record");
        assert_eq!(
            record.q8.as_ref().expect("compile context").limits,
            tenta_quant::BlockDecodeLimits {
                blocks: 3,
                input_bytes: 102,
                output_elements: 96
            }
        );
        let produced = record.outputs.clone().expect("actual region outputs");
        record.q8.as_mut().expect("compile context").limits = tenta_quant::BlockDecodeLimits {
            blocks: 0,
            input_bytes: 0,
            output_elements: 0,
        };
        let replay = backend
            .execute(
                executable,
                &info.identity,
                &preconditions,
                &contracts,
                crate::matrix::no_buffers(),
            )
            .expect("deduplicated identity reads no block");
        assert_eq!(replay.event, first.event);
        assert_eq!(replay.output_bytes_written, 0);
        let mut next = info.identity;
        next.submission_intent += 1;
        assert_eq!(
            backend.execute(
                executable,
                &next,
                &preconditions,
                &contracts,
                crate::matrix::no_buffers()
            ),
            Err(CpuRefusal::Numeric(tenta_quant::NumericError::BlockDecode(
                tenta_quant::BlockDecodeDefect::BlockLimit
            )))
        );
        let record = backend
            .executables
            .get(&executable.0.raw)
            .expect("actual retained record");
        assert_eq!(record.outputs.as_ref(), Some(&produced));
        assert_eq!(record.executed.len(), 1);
    }

    #[test]
    fn q8_kernel_preserves_original_shape_refusal_before_profile_association() {
        let region = CpuRegion {
            operation: CpuOperation::Q8RowDot,
            rows: 1,
            row_elements: 32,
            ragged_step: 0,
            stride: 1,
            distribution: region::InputDistribution::Uniform,
            scalar_bits: 0,
            position: 0,
            seed: 7,
        }
        .admit()
        .expect("region");
        let context = Q8ExecutionContext::admit(&region).expect("context");
        let wrong = tenta_quant::RegisteredSemanticRef::of(
            context
                .registry
                .resolve(
                    &tenta_quant::standard_alias(&context.registry, "gguf-q4-0").expect("identity"),
                )
                .expect("actual entry"),
        )
        .expect("full reference");
        let mut budget = tenta_quant::BlockDecodeBudget::new(context.limits);
        assert_eq!(
            kernels::q8_0_row_dot(&context.registry, &wrong, &mut budget, &[0; 35], &[1.0; 32]),
            Err(CpuRefusal::Shape(
                crate::error::ShapeDefect::PartialQuantBlock
            ))
        );
        assert_eq!(
            kernels::q8_0_row_dot(
                &context.registry,
                &wrong,
                &mut budget,
                &[0; 34],
                &[f32::NAN; 32]
            ),
            Err(CpuRefusal::NonFiniteInput)
        );
        assert_eq!(
            kernels::q8_0_row_dot(&context.registry, &wrong, &mut budget, &[0; 34], &[1.0; 32]),
            Err(CpuRefusal::Numeric(tenta_quant::NumericError::BlockDecode(
                tenta_quant::BlockDecodeDefect::InvalidReferenceAssociation
            )))
        );
        assert_eq!(
            (
                budget.blocks(),
                budget.input_bytes(),
                budget.output_elements()
            ),
            (0, 0, 0)
        );
    }
}
