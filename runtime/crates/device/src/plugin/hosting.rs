// =============================================================================
// File: hosting.rs
// Description: One adapter contract, two ways to host it. In-process calls the function table;
//              the worker sends the same calls down a socket.
// Example: let mut adapter = InProcessAdapter::new(tables, generation);
// =============================================================================

//! The choice between hosting modes is policy — how much a backend is trusted, how much fault
//! isolation is wanted — and not a change of contract. That sentence is only worth anything if
//! there is one execution contract, [`BackendAdapter`], plus the trusted model transport contract
//! [`TrustedModelTransport`]. The complete worker surface is [`WorkerTransport`], and the
//! conformance suite does not ask which hosting mode supplies it.
//!
//! What crosses the boundary is the same in both: opaque handles, the security envelope, generation
//! leases and lifecycle events. What differs is only how far the call travels.

use super::handle_hash::{HandleMap, HandleSet};
use crate::plugin::api::{
    BackendCreateInfo, BindInfoRepr, BlockRangeRepr, CapabilityBlobRepr, DeviceEntryRepr,
    DeviceListRepr, ExecuteInfoRepr, ExecuteResultRepr, HealthRepr, MaintenanceCommitInfoRepr,
    OpenedDeviceIdentityReport, PlacementCapabilitiesApi, PluginTables, StateTransitionRepr,
    WrongAnswerDeclarationRepr,
};
use crate::plugin::error::{AsyncProtection, PluginRefusal, PluginResult, VariantSubject};
use crate::plugin::event_registry::{
    AllocationDependencies, DedupeIdentity, EventAllocationKey, EventCompletion, EventParent,
    EventRegistry, IdentitySnapshot, WaitRetention,
};
use crate::plugin::ffi;
use crate::plugin::groups::{DrainingAdmission, GroupFunction};
use crate::plugin::lifecycle::{LifecyclePhase, ProbeOwnerPermit};
use crate::plugin::repr::{
    ArtifactRepr, AttemptRecoveryOperationCapabilityRepr, BackendAttemptStatusRepr, BackendHandle,
    BackendSubmitIdentity, BatchedStepRepr, ContentHashRepr, DeviceHandle, DurabilityProofRepr,
    EncodeInput, EncodeInputRepr, EventHandle, ExecutableHandle, ExecutionBufferRepr,
    ModelArtifactLoadCapabilityRepr, ModelHandle, ModelLoadContextRepr, ModelLoadHandle,
    ModelLoadWorkspacePairRepr, ModelSnapshotRepr, MutSliceRepr, OpaqueHandle,
    OperationAttemptKeyRepr, PlacementLedgerRepr, PlacementReportRepr, PrefixContextRepr,
    ProfileRefRepr, QueueHandle, RecoveryDomainPositionRepr, SeatCapacityRepr, SeatContextRepr,
    SeatReservationRepr, SecurityEnvelope, SliceRepr, StateHandle,
    StateRepresentationRequirementRepr, StoreHandle, WorkspaceCapacityRepr, WorkspaceHandle,
    WorkspacePolicyRepr,
};
use std::fmt;

#[cfg(test)]
use std::cell::Cell;

#[cfg(test)]
thread_local! {
    static FAIL_RESERVATION: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn fail_next_reservation(function: GroupFunction) {
    fail_reservation_after(function, 0);
}

#[cfg(test)]
pub(crate) fn fail_reservation_after(function: GroupFunction, skips: usize) {
    FAIL_RESERVATION.with(|state| state.set(Some((function as usize, skips))));
}

#[cfg(test)]
fn reservation_is_injected(function: GroupFunction) -> bool {
    FAIL_RESERVATION.with(|state| {
        let Some((target, skips)) = state.get() else {
            return false;
        };
        if target != function as usize {
            return false;
        }
        if skips == 0 {
            state.set(None);
            true
        } else {
            state.set(Some((target, skips - 1)));
            false
        }
    })
}

#[cfg(not(test))]
fn reservation_is_injected(_function: GroupFunction) -> bool {
    false
}

/// How a plugin is hosted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum HostingMode {
    /// The library is loaded into this process and called through the versioned C ABI.
    InProcess,
    /// The plugin runs in its own process and the function table is bridged over IPC.
    WorkerProcess,
}

pub(crate) fn validate_device_entry(
    entry: DeviceEntryRepr,
    function: GroupFunction,
) -> PluginResult<()> {
    let length = usize::try_from(entry.adapter_path_kind_len)
        .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
    if entry.physical_device == 0
        || entry.adapter_instance == 0
        || !(1..=entry.adapter_path_kind.len()).contains(&length)
        || entry.adapter_path_version != 1
        || entry
            .adapter_path_kind
            .get(length..)
            .is_none_or(|tail| tail.iter().any(|byte| *byte != 0))
    {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    Ok(())
}

impl HostingMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InProcess => "in-process",
            Self::WorkerProcess => "worker-process",
        }
    }

    pub fn parse(text: &str) -> PluginResult<Self> {
        match text {
            "in-process" => Ok(Self::InProcess),
            "worker" | "worker-process" => Ok(Self::WorkerProcess),
            _ => Err(PluginRefusal::UnknownVariant {
                subject: VariantSubject::HostingMode,
            }),
        }
    }
}

impl fmt::Display for HostingMode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What an asynchronous state operation must come back with.
///
/// Chapter 34 asks for three things together — an event, the per-block replica leases and the
/// top-level representation generation lease — because the object set is only protected while all
/// three hold. [`AsyncStateOutcome::admit`] is where "must come back with" is a refusal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AsyncStateOutcome {
    pub event: EventHandle,
    pub block_replica_leases: Vec<u64>,
    pub representation_generation_lease: u64,
}

impl AsyncStateOutcome {
    /// Refuses an outcome that leaves any part of the object set unprotected.
    pub fn admit(self) -> PluginResult<Self> {
        if self.event.is_null() {
            return Err(PluginRefusal::AsyncStateWithoutProtection {
                missing: AsyncProtection::Event,
            });
        }
        if self.block_replica_leases.is_empty() {
            return Err(PluginRefusal::AsyncStateWithoutProtection {
                missing: AsyncProtection::BlockReplicaLease,
            });
        }
        if self.representation_generation_lease == 0 {
            return Err(PluginRefusal::AsyncStateWithoutProtection {
                missing: AsyncProtection::RepresentationGenerationLease,
            });
        }
        Ok(self)
    }
}

/// What a backend admitted doing to its own answers, on this side of the boundary.
///
/// Parsed from [`WrongAnswerDeclarationRepr`] and never built from a default. There is deliberately
/// no `Default`, no `none()` and no `unwrap_or_default` anywhere on its path: a value of this type
/// exists only because a backend answered, so "no probes" always means a backend said so.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WrongAnswerDeclaration {
    declared: bool,
    probes: Vec<String>,
}

impl WrongAnswerDeclaration {
    /// Reads a declaration a backend wrote, and refuses one that does not agree with itself.
    ///
    /// `names` is the prefix of the lent buffer the backend said it wrote. Splitting on commas and
    /// comparing the count with the field the backend stated is what makes the two halves check each
    /// other: a backend that miscounts is refused rather than believed.
    pub fn read(report: &WrongAnswerDeclarationRepr, names: &[u8]) -> PluginResult<Self> {
        if report.required_name_bytes > WrongAnswerDeclarationRepr::MAX_NAME_BYTES {
            return Err(PluginRefusal::WrongAnswerNamesTooLong {
                required: report.required_name_bytes,
                limit: WrongAnswerDeclarationRepr::MAX_NAME_BYTES,
            });
        }
        let text = std::str::from_utf8(names).map_err(|_| PluginRefusal::MalformedBuffer {
            function: GroupFunction::WrongAnswerProbes,
        })?;
        let probes: Vec<String> = text
            .split(',')
            .filter(|name| !name.is_empty())
            .map(str::to_owned)
            .collect();
        let declared = report.declared != 0;
        if probes.len() != report.probe_count as usize
            || report.name_bytes != names.len()
            || (!declared && report.probe_count != 0)
        {
            return Err(PluginRefusal::WrongAnswerDeclarationIncoherent {
                declared,
                probe_count: report.probe_count,
                named: probes.len(),
            });
        }
        Ok(Self { declared, probes })
    }

    /// Whether the run declared that a wrong answer is acceptable at all.
    ///
    /// True with an empty [`Self::probes`] is a real state and not a rounding of it: the declaration
    /// alone already stands guards down, so a run that carries it is not a result even when no probe
    /// variable was set.
    #[must_use]
    pub const fn declared(&self) -> bool {
        self.declared
    }

    /// The probes the backend admitted, in the order it wrote them.
    #[must_use]
    pub fn probes(&self) -> &[String] {
        &self.probes
    }
}

/// The generation a backend's handles and callbacks are live under, and the fence that retires it.
///
/// A worker restart is the case this exists for. The new incarnation is a new generation, and every
/// callback the old one had in flight — already sent, already queued, already on another thread —
/// is stamped with the old number. Delivering one would run a completion for work whose resources
/// have been reclaimed.
///
/// The fence is a single atomic and the check is one comparison, because it is on the path of every
/// callback: a fence expensive enough to skip is a fence somebody skips.
#[derive(Debug)]
pub struct GenerationFence {
    live: std::sync::atomic::AtomicU64,
}

impl GenerationFence {
    /// A fence live at one generation.
    #[must_use]
    pub const fn at(generation: u64) -> Self {
        Self {
            live: std::sync::atomic::AtomicU64::new(generation),
        }
    }

    /// The generation that is live now.
    #[must_use]
    pub fn live(&self) -> u64 {
        self.live.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Installs a new incarnation. Everything of the previous one is fenced from this point.
    pub fn install(&self, generation: u64) {
        self.live
            .store(generation, std::sync::atomic::Ordering::Release);
    }

    /// Admits a delivery, or refuses it because its generation is gone.
    pub fn deliver(&self, handle: OpaqueHandle) -> PluginResult<OpaqueHandle> {
        handle.fenced(self.live())
    }
}

/// Which operation kinds may be dispatched deduplicated.
///
/// The rule chapter 34 states — `dispatch_deduplicated` is called only for an operation kind
/// explicitly marked query+dedupe — is a rule about the *caller*, so it is enforced on the caller's
/// side. Asking the plugin to refuse would be asking the thing being constrained to apply the
/// constraint.
///
/// The levels come from `get_operation_capability`, which is the backend's own declaration; what
/// this type adds is that the declaration is consulted before the dispatch rather than after it.
#[derive(Clone, Debug, Default)]
pub struct DedupeAdmission {
    levels: Vec<(u32, u32)>,
}

impl DedupeAdmission {
    /// The level a backend must declare for a kind before that kind may be dispatched deduplicated.
    /// It is the third level of chapter 15's ladder — query *and* dedupe.
    pub const DEDUPE_LEVEL: u32 = 2;

    #[must_use]
    pub const fn new() -> Self {
        Self { levels: Vec::new() }
    }

    /// Records what the backend declared for one kind.
    pub fn declare(&mut self, operation_kind: u32, level: u32) {
        self.levels.retain(|(kind, _)| *kind != operation_kind);
        self.levels.push((operation_kind, level));
    }

    /// Admits a deduplicated dispatch, or refuses it by name.
    ///
    /// A kind nobody declared is refused too: an undeclared level is not a permissive one, which is
    /// the same rule chapter 11 applies to capabilities.
    pub fn admit(&self, operation_kind: u32, kind_name: &'static str) -> PluginResult<()> {
        for (kind, level) in &self.levels {
            if *kind == operation_kind && *level >= Self::DEDUPE_LEVEL {
                return Ok(());
            }
        }
        Err(PluginRefusal::DedupeForNonDedupeKind { kind: kind_name })
    }
}

/// The buffers one execution reads and writes, carried together.
///
/// Two slices in one argument rather than two arguments: they are one declaration — what goes in
/// and what comes out of the same submission — and an adapter method that took them separately
/// would let a caller pass one and forget the other. It also keeps
/// [`BackendAdapter::execute`] inside the argument count the lint allows, which is the shallow
/// reason and the honest one to record beside the real one.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExecutionBuffers<'a> {
    pub inputs: &'a [ExecutionBufferRepr],
    pub outputs: &'a [ExecutionBufferRepr],
}

impl<'a> ExecutionBuffers<'a> {
    #[must_use]
    pub const fn new(
        inputs: &'a [ExecutionBufferRepr],
        outputs: &'a [ExecutionBufferRepr],
    ) -> Self {
        Self { inputs, outputs }
    }

    /// How many bytes of output the core offered. What a plugin reports it wrote is checked against
    /// this, in [`crate::plugin::binding::ExecuteRequest::confirm`].
    #[must_use]
    pub fn offered_output_bytes(&self) -> u64 {
        self.outputs
            .iter()
            .fold(0_u64, |total, buffer| total.saturating_add(buffer.length))
    }
}

/// The adapter contract, identical in both hosting modes.
///
/// Every method takes and returns values, never pointers: the raw-pointer half of the ABI lives in
/// the in-process implementation and behind the bridge's codec, and nothing above this line has to
/// know which one it is talking to.
pub trait BackendAdapter {
    fn hosting(&self) -> HostingMode;

    fn terminally_fenced(&self) -> bool;

    /// The generation this adapter's handles and callbacks carry.
    fn generation(&self) -> u64;

    fn create(&mut self, info: BackendCreateInfo) -> PluginResult<BackendHandle>;
    fn destroy(&mut self, backend: BackendHandle) -> PluginResult<()>;
    fn probe(&mut self, backend: BackendHandle) -> PluginResult<Vec<DeviceEntryRepr>>;
    fn descriptor(&mut self, device: DeviceHandle) -> PluginResult<DeviceEntryRepr>;

    /// The PCI address the plugin says the retained opened context of `device` belongs to
    /// (ADR-0031).
    ///
    /// Returns only a report the host admitted. The report is exactly as trustworthy as the plugin
    /// and is never authority, ownership or permission: nothing here compares it with a descriptor,
    /// a registry or another registration. It binds neither path nor generation; a composition
    /// takes those from [`BackendAdapter::descriptor`] on the same handle and from the handle.
    ///
    /// A plugin with no identity to report for this handle answers the definite refusal
    /// `(PLUGIN_REFUSED, INVALID)`, which does not fence; an unfenced refusal means only that no
    /// report was produced and is never evidence about the handle, the context or the hardware.
    /// The output follows the descriptor rule: an uncertain outcome or an inadmissible report fences.
    fn opened_device_identity(
        &mut self,
        device: DeviceHandle,
    ) -> PluginResult<OpenedDeviceIdentityReport>;

    /// **Why the last load, open or execution on `device` was refused** (ABI 42 group 39, ADR-0013
    /// amendment of 2026-11-04): a closed code and a bounded UTF-8 detail, or the host's refusal
    /// when the plugin does not declare `refusal-reason`. A record that breaks
    /// [`crate::plugin::repr::RefusalReasonRepr::admit`] fences. Advisory text for the operator and
    /// the client; the refused word's status stays authoritative.
    fn refusal_reason(
        &mut self,
        device: DeviceHandle,
    ) -> PluginResult<crate::plugin::repr::RefusalReasonRepr>;

    /// **What `device` is, for placement: its tiers, its charge, its alignment and its headroom**
    /// (ADR-0039, group 18). Answerable before anything is loaded on it.
    ///
    /// Returns only a report the host admitted
    /// ([`crate::plugin::repr::PlacementCapabilitiesRepr::admit`]): a zero granule, alignment or
    /// headroom is refused, not defaulted, and so is a tier with more free than it has. An
    /// inadmissible report fences, as an inadmissible descriptor does. The figures are a
    /// description, never a reservation or a permission.
    fn placement_capabilities(
        &mut self,
        device: DeviceHandle,
    ) -> PluginResult<crate::plugin::repr::PlacementCapabilitiesRepr>;

    /// **Which key and value cache pairs `device` computes** (ABI 19, ADR-0039 amendment of
    /// 2026-10-06): an admitted row, or the refusal. A row that is not one fences, as the report's
    /// rule is; a host holds it beside the placement report before any load.
    fn cache_encodings(
        &mut self,
        device: DeviceHandle,
    ) -> PluginResult<crate::plugin::repr::CacheEncodingRowRepr>;

    /// **What one block of a key and value pool costs on `device`**, in the encoding pair the two
    /// explicit tags name, for `shape` (ADR-0039). A tag this ABI does not define, or a shape that
    /// is not one, is refused before the backend is reached, with no effect; an answer for another
    /// pair than the one asked for fences.
    fn kv_block_bytes(
        &mut self,
        device: DeviceHandle,
        shape: &crate::plugin::repr::ModelShapeRepr,
        key_encoding: u32,
        value_encoding: u32,
    ) -> PluginResult<crate::plugin::repr::KvBlockBytesRepr>;

    /// **The working set the engine that runs `shape` opens on `device`**, for `seats` seats over
    /// `positions` positions cut in prefill chunks of `chunk_tokens` (ADR-0039) — before anything is
    /// loaded. Zero seats, positions or chunk, or a shape that is not one, is refused before the
    /// backend is reached, with no effect.
    fn working_set(
        &mut self,
        device: DeviceHandle,
        shape: &crate::plugin::repr::ModelShapeRepr,
        seats: u64,
        positions: u64,
        chunk_tokens: u64,
    ) -> PluginResult<crate::plugin::repr::WorkingSetRepr>;

    /// **Which numeric format `device` computes per compute-precision role** (ABI 22, group 24,
    /// ADR-0050): the admitted rows, at least one and at most
    /// [`crate::plugin::repr::PRECISION_PLAN_MAX_ROLES`], roles strictly increasing, each with its
    /// native flag. A row that is not one fences, as the placement report's rule is.
    fn precision_capabilities(
        &mut self,
        device: DeviceHandle,
    ) -> PluginResult<Vec<crate::plugin::repr::PrecisionCapabilityRepr>>;

    /// **The working set the engine that runs `shape` opens on `device` under a precision plan**
    /// (ABI 22, group 24): ABI 14's [`Self::working_set`], its pass the plan's `prompt-pass` and
    /// every buffer a lossy role adds counted. Zero seats or positions, a shape that is not one or a
    /// plan [`crate::plugin::repr::admit_precision_plan`] refuses is refused before the backend is
    /// reached, with no effect; a required role the backend does not compute is its `UNSUPPORTED`.
    ///
    /// **`manifest` is the model's encoded manifest and its content address** (ABI 57), or `None` to price from the shape
    /// alone; **`metadata` is the model's encoded resident metadata and the address the manifest's resident-metadata
    /// section names** (ABI 58), or `None`; metadata beside no manifest, or either one [`admit_working_set_artifacts`]
    /// refuses, is refused before the backend. An answer whose `device_weight_bytes` passes the device's own memory (its
    /// placement report's `device_total`) fences; a nonzero figure on a device that answers no placement report is
    /// refused, since nothing holds it.
    #[allow(clippy::too_many_arguments)]
    fn plan_working_set(
        &mut self,
        device: DeviceHandle,
        shape: &crate::plugin::repr::ModelShapeRepr,
        manifest: Option<(&[u8], ContentHashRepr)>,
        metadata: Option<(&[u8], ContentHashRepr)>,
        seats: u64,
        positions: u64,
        plan: &[crate::plugin::repr::PrecisionRoleRepr],
    ) -> PluginResult<crate::plugin::repr::WorkingSetRepr>;

    /// **Each stage's working set of a span by layers** (ABI 56, group 23 under `stage-working-set`), before anything is
    /// loaded: one admitted [`crate::plugin::repr::WorkingSetRepr`] a stage, in stage order, each under `plan` as
    /// [`Self::plan_working_set`] answers a whole model's, a seam's slots in the receiving stage's `exchange_bytes`. A span
    /// [`crate::plugin::repr::admit_stage_working_set_question`] refuses, zero seats or positions, a shape that is not one
    /// or a plan [`crate::plugin::repr::admit_precision_plan`] refuses is refused before the backend, with no effect; an
    /// answer that is not one fences. `manifest` and `metadata` as [`Self::plan_working_set`]'s (ABI 57 and 58); a stage's
    /// `device_weight_bytes` is held to its own device's memory.
    #[allow(clippy::too_many_arguments)]
    fn plan_stage_working_set(
        &mut self,
        device: DeviceHandle,
        shape: &crate::plugin::repr::ModelShapeRepr,
        manifest: Option<(&[u8], ContentHashRepr)>,
        metadata: Option<(&[u8], ContentHashRepr)>,
        seats: u64,
        positions: u64,
        plan: &[crate::plugin::repr::PrecisionRoleRepr],
        stages: &[crate::plugin::repr::DeviceStageRepr],
    ) -> PluginResult<Vec<crate::plugin::repr::WorkingSetRepr>>;

    /// **What every rank of a tensor-parallel group of `query.ranks` devices holds of a model of
    /// `shape`** whose manifest `manifest` names (ABI 23, group 25), before anything is loaded: one
    /// admitted [`crate::plugin::repr::TensorPlacementRepr`] a rank, in rank order. The working
    /// set is ABI 14's at the query's pass beside an empty `plan`, ABI 22's under a nonempty one.
    /// A query [`crate::plugin::repr::TensorPlacementQueryRepr::admit`] refuses, a shape that is
    /// not one, a manifest the load could not begin with or a plan
    /// [`crate::plugin::repr::admit_precision_plan`] refuses is refused before the backend is
    /// reached, with no effect; an answer [`crate::plugin::repr::admit_tensor_placement`] refuses
    /// fences. `metadata` is the resident metadata the manifest's section names (ABI 83), held to
    /// [`admit_metadata_for`]'s rule before the backend is reached; `None` asks as ABI 82 did.
    #[allow(clippy::too_many_arguments)]
    fn tensor_placement(
        &mut self,
        device: DeviceHandle,
        shape: &crate::plugin::repr::ModelShapeRepr,
        manifest: &[u8],
        manifest_hash: ContentHashRepr,
        metadata: Option<(&[u8], ContentHashRepr)>,
        query: &crate::plugin::repr::TensorPlacementQueryRepr,
        plan: &[crate::plugin::repr::PrecisionRoleRepr],
    ) -> PluginResult<Vec<crate::plugin::repr::TensorPlacementRepr>>;

    /// **What a window of `slots` host-memory staging slots costs on `device`** for a model of
    /// `shape`, how many of its layers can stream, and how many bytes of the arena `manifest`
    /// describes never stream (ADR-0040, group 19). Answerable before any load; it reads no device.
    /// Zero slots, a shape that is not one, an empty manifest, one past the transport's cap or a
    /// content address that is not canonical is refused before the backend is reached, with no
    /// effect; an answer for another slot count, a slot of no bytes or a window smaller than its
    /// slots fences.
    fn streaming_window(
        &mut self,
        device: DeviceHandle,
        shape: &crate::plugin::repr::ModelShapeRepr,
        manifest: &[u8],
        manifest_hash: ContentHashRepr,
        slots: u64,
    ) -> PluginResult<crate::plugin::repr::StreamingWindowRepr>;

    /// **What a model of `shape` whose manifest `manifest` names places by unit on `device`**
    /// (ABI 47, group 19, ADR-0068 section 13.2), before anything is loaded: per unit class a
    /// unit's bytes and the count, the bytes that never move, and how many counts of the routing
    /// `profile` (one an expert unit, empty for none) the backend read. A shape that is not one, a
    /// manifest the load could not begin with or a profile past
    /// [`crate::plugin::repr::UNIT_PROFILE_MAX_COUNTS`] is refused before the backend is reached,
    /// with no effect; an answer [`crate::plugin::repr::UnitTierPlanRepr::admit`] refuses fences.
    fn plan_unit_tiers(
        &mut self,
        device: DeviceHandle,
        shape: &crate::plugin::repr::ModelShapeRepr,
        manifest: &[u8],
        manifest_hash: ContentHashRepr,
        profile: &[u32],
    ) -> PluginResult<crate::plugin::repr::UnitTierPlanRepr>;

    fn open_device(
        &mut self,
        backend: BackendHandle,
        physical_device: u64,
        security: SecurityEnvelope,
    ) -> PluginResult<DeviceHandle>;
    fn close_device(&mut self, device: DeviceHandle) -> PluginResult<()>;
    fn destroy_queue(&mut self, queue: QueueHandle) -> PluginResult<()>;
    fn query_event(&mut self, event: EventHandle) -> PluginResult<u32>;
    fn wait_event(&mut self, event: EventHandle, timeout_nanoseconds: u64) -> PluginResult<()>;
    /// [`Self::wait_event`] for a caller whose typed front retires with the wait (ADR-0036).
    ///
    /// The same callback, the same statuses and the same refusals. What differs is only what the
    /// host keeps after a successful wait: no terminal record of the handle, because the typed
    /// session that calls this answers every later use of its retired front itself. An execute
    /// still raises its watermark and a submit or dispatch still keeps its terminal identity, so
    /// a repeated identity is refused exactly as after [`Self::wait_event`].
    fn wait_event_retiring_front(
        &mut self,
        event: EventHandle,
        timeout_nanoseconds: u64,
    ) -> PluginResult<()>;
    fn cancel_event(&mut self, event: EventHandle) -> PluginResult<()>;
    fn unload_region(&mut self, executable: ExecutableHandle) -> PluginResult<()>;
    fn release_state(&mut self, state: StateHandle) -> PluginResult<()>;
    fn close_store(&mut self, store: StoreHandle) -> PluginResult<()>;
    fn capabilities(&mut self, device: DeviceHandle) -> PluginResult<CapabilityBlobRepr>;
    fn health(&mut self, device: DeviceHandle) -> PluginResult<HealthRepr>;

    /// What this backend was told to do to its own answers.
    ///
    /// Beside `health` rather than in a group of its own, because it is the same kind of statement:
    /// whether what this device answers can be trusted right now. It answers on every conforming
    /// backend, and the empty answer — nothing declared, no probes — is a statement a backend makes
    /// rather than one this side assumes. See [`WrongAnswerDeclarationRepr`] for why absence is a
    /// refused registration and not an empty declaration. `evidence/TF-P02-029/` records this as
    /// G12: without it, cutting a core's direct dependency on a backend crate deletes the probe
    /// declaration from every run's output, together with the line that would have reported it.
    fn wrong_answer_declaration(
        &mut self,
        device: DeviceHandle,
    ) -> PluginResult<WrongAnswerDeclaration>;

    /// Allocates device memory and answers with the plugin's identifier for it.
    ///
    /// The memory group reaches the adapter contract at all only since this card's second round.
    /// Before it, `evidence/TF-P02-028/abi-gaps.md` G5 recorded that nothing in the memory group
    /// could be exercised in worker hosting — which meant the execution I/O below could be declared
    /// and never driven through a socket.
    fn alloc(&mut self, device: DeviceHandle, bytes: u64) -> PluginResult<u64>;
    fn free(&mut self, device: DeviceHandle, allocation: u64) -> PluginResult<()>;

    /// Copies host bytes into a device allocation, and answers with the event that settles it.
    ///
    /// One half of the answer to G1: without it there is no way to give a backend an input at all,
    /// because `copy` names two device allocations and the only byte-carrying functions in the ABI
    /// were `read_block`/`write_block`, gated by a *durability* capability.
    fn copy_from_host(
        &mut self,
        device: DeviceHandle,
        allocation: u64,
        offset: u64,
        source: &[u8],
    ) -> PluginResult<EventHandle>;

    /// Copies bytes out of a device allocation into host memory the caller owns.
    ///
    /// The other half of the answer to G1. The destination is the caller's buffer and is lent for
    /// the duration of the call only, which is why it is a `&mut [u8]` here and a
    /// [`MutSliceRepr`] on the wire.
    fn copy_to_host(
        &mut self,
        device: DeviceHandle,
        allocation: u64,
        offset: u64,
        destination: &mut [u8],
    ) -> PluginResult<EventHandle>;

    /// Moves the plugin to a lifecycle phase.
    ///
    /// **On the adapter contract because chapter 34's draining sequence is not optional.** Until
    /// ABI version 6 no ABI function carried it: the phase was core-side state and each backend ran
    /// its own transitions through its own module, so a plugin hosted in a worker process was never
    /// told it was draining and could not refuse work for that reason
    /// (`evidence/TF-P02-028/abi-gaps.md` G3).
    fn set_lifecycle_phase(
        &mut self,
        backend: BackendHandle,
        phase: LifecyclePhase,
    ) -> PluginResult<()>;

    fn create_queue(&mut self, device: DeviceHandle, kind: u32) -> PluginResult<QueueHandle>;
    fn submit(
        &mut self,
        queue: QueueHandle,
        identity: &BackendSubmitIdentity,
        state_read_leases: &[u64],
    ) -> PluginResult<EventHandle>;

    fn compile_region(
        &mut self,
        device: DeviceHandle,
        artifact: &ArtifactRepr,
    ) -> PluginResult<ExecutableHandle>;
    /// Binds an executable over the allocations its binding schema names.
    ///
    /// `allocations` is passed beside `info` for the same reason `preconditions` is passed beside
    /// it in [`Self::execute`]: a slice descriptor is an address in the sender's process, and the
    /// bridge rebuilds one over its own copy.
    fn bind(
        &mut self,
        executable: ExecutableHandle,
        info: &BindInfoRepr,
        allocations: &[ExecutionBufferRepr],
    ) -> PluginResult<()>;
    fn execute(
        &mut self,
        executable: ExecutableHandle,
        info: &ExecuteInfoRepr,
        preconditions: &[StateRepresentationRequirementRepr],
        publication_contracts: &[ContentHashRepr],
        state_read_leases: &[u64],
        buffers: ExecutionBuffers<'_>,
    ) -> PluginResult<ExecuteResultRepr>;

    fn materialize_state(
        &mut self,
        device: DeviceHandle,
        requirement: StateRepresentationRequirementRepr,
    ) -> PluginResult<StateHandle>;
    fn maintenance_commit(
        &mut self,
        state: StateHandle,
        info: &MaintenanceCommitInfoRepr,
        transitions: &[StateTransitionRepr],
    ) -> PluginResult<EventHandle>;
    fn prefetch_blocks(
        &mut self,
        state: StateHandle,
        range: BlockRangeRepr,
    ) -> PluginResult<AsyncStateOutcome>;

    fn open_store(&mut self, device: DeviceHandle, store: u64) -> PluginResult<StoreHandle>;
    fn durability_proof(
        &mut self,
        store: StoreHandle,
        manifest: ContentHashRepr,
    ) -> PluginResult<DurabilityProofRepr>;

    fn recovery_position(
        &mut self,
        backend: BackendHandle,
    ) -> PluginResult<RecoveryDomainPositionRepr>;
    fn recoverable_incarnations(&mut self, backend: BackendHandle) -> PluginResult<Vec<u64>>;
    fn operation_capability(
        &mut self,
        backend: BackendHandle,
        operation_kind: u32,
    ) -> PluginResult<AttemptRecoveryOperationCapabilityRepr>;
    fn query_attempt_status(
        &mut self,
        backend: BackendHandle,
        key: &OperationAttemptKeyRepr,
    ) -> PluginResult<BackendAttemptStatusRepr>;
    fn dispatch_deduplicated(
        &mut self,
        backend: BackendHandle,
        key: &OperationAttemptKeyRepr,
        identity: &BackendSubmitIdentity,
        state_read_leases: &[u64],
    ) -> PluginResult<EventHandle>;

    /// The boundary's own dedupe gate, asked before the dispatch travels.
    ///
    /// [`DedupeAdmission`] is the caller-side gate and stays where it is; this is the same rule at
    /// the boundary, so a caller that skips the gate does not reach a plugin's
    /// `dispatch_deduplicated` for a kind nobody declared at query+dedupe. The level comes from the
    /// backend's own `get_operation_capability`, which is the only party that knows it.
    fn admit_dedupe_kind(&mut self, backend: BackendHandle, operation_kind: u32) -> PluginResult<()>
    where
        Self: Sized,
    {
        let capability = self.operation_capability(backend, operation_kind)?;
        if capability.level < DedupeAdmission::DEDUPE_LEVEL {
            return Err(PluginRefusal::DedupeForNonDedupeKind {
                kind: "an operation kind declared below query+dedupe",
            });
        }
        Ok(())
    }
}

/// The actual installation reply, retained before status classification.
pub enum SourceParentInstallReply {
    Returned(crate::plugin::status::Status),
    Panic(crate::plugin::RetainedPanic),
}

/// The original initialized Begin destination, retained before any callback interpretation.
pub struct SourceModelBeginReply {
    pub output: ModelLoadWorkspacePairRepr,
    pub completion: SourceModelBeginCompletion,
    pub transport_panic: Option<crate::plugin::RetainedPanic>,
}

pub enum SourceModelBeginCompletion {
    Entered,
    Returned(crate::plugin::status::Status),
    Panic(crate::plugin::RetainedPanic),
}

impl SourceModelBeginReply {
    pub fn entered() -> Self {
        Self {
            output: ModelLoadWorkspacePairRepr {
                struct_size: 0,
                load: ModelLoadHandle::NULL,
                workspace: WorkspaceHandle::NULL,
            },
            completion: SourceModelBeginCompletion::Entered,
            transport_panic: None,
        }
    }

    fn capture(
        original: &mut Option<Self>,
        callback: impl FnOnce(&mut ModelLoadWorkspacePairRepr) -> crate::plugin::status::Status,
    ) -> PluginResult<()> {
        if original.is_some() {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::BeginModelLoad,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        *original = Some(Self::entered());
        let reply = original.as_mut().ok_or(PluginRefusal::StatePoisoned)?;
        reply.completion = match ffi::call_retained(|| callback(&mut reply.output)) {
            Ok(status) => SourceModelBeginCompletion::Returned(status),
            Err(panic) => {
                SourceModelBeginCompletion::Panic(crate::plugin::RetainedPanic::new(panic))
            }
        };
        match &reply.completion {
            SourceModelBeginCompletion::Returned(status) => {
                status.into_result(GroupFunction::BeginModelLoad)
            }
            SourceModelBeginCompletion::Panic(_) => Err(PluginRefusal::PluginPanicked {
                function: GroupFunction::BeginModelLoad,
            }),
            SourceModelBeginCompletion::Entered => Err(PluginRefusal::StatePoisoned),
        }
    }
}

/// The model and workspace operations that may be used by trusted local or worker infrastructure.
///
/// This trait is intentionally separate from the ordinary execution surface; it is a
/// trusted transport seam and is not an authorization boundary.
pub trait TrustedModelTransport {
    fn install_source_parent(
        &mut self,
        device: DeviceHandle,
        endpoint: &crate::plugin::repr::SourceParentEndpoint,
        context: &crate::plugin::repr::SourceOperationContext,
        original_reply: &mut Option<SourceParentInstallReply>,
    ) -> PluginResult<()>;
    fn get_model_load_capability(
        &mut self,
        device: DeviceHandle,
        profile: ProfileRefRepr,
        source_context: &crate::plugin::repr::SourceOperationContext,
    ) -> PluginResult<ModelArtifactLoadCapabilityRepr>;
    #[allow(clippy::too_many_arguments)]
    fn begin_model_load(
        &mut self,
        device: DeviceHandle,
        context: &ModelLoadContextRepr,
        manifest_bytes: &[u8],
        artifact_hash: ContentHashRepr,
        snapshot: &ModelSnapshotRepr,
        policy: &WorkspacePolicyRepr,
        original_reply: &mut Option<SourceModelBeginReply>,
    ) -> PluginResult<ModelLoadWorkspacePairRepr>;
    /// **Writes `bytes` at `offset` of a load's `component`** (group 13), verified against
    /// `chunk_hash` before any effect; writes never overlap.
    ///
    /// **Order** (ADR-0013 amendment of 2026-12-06): the metadata (component 2) and the constants
    /// (component 1) are written before the first weights write (component 0); within the weights,
    /// **each tensor's bytes are written ascending**, a tensor being one record of the resident
    /// metadata (one manifest tensor) and its destination range: the part of a write that lies in a
    /// tensor's range begins where that tensor's earlier writes ended. A write may span several
    /// tensors' ranges, and the writes of different tensors interleave in no fixed order. So a
    /// backend may place a tensor as it arrives, carrying at most one unit of its transform between
    /// writes. A receiver that does may hold a write ahead of its tensor's order up to
    /// [`ModelArtifactLoadCapabilityRepr::MOST_HELD_AHEAD_BYTES`] a load and refuses one past that as
    /// `INVALID` before any effect; a receiver that keeps a whole image accepts any order.
    fn write_model_chunk(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        component: u32,
        offset: u64,
        bytes: &[u8],
        chunk_hash: ContentHashRepr,
    ) -> PluginResult<()>;
    /// **Sets a load's weight tiers before its first write** (ADR-0040, group 19): the most of the
    /// host tier its weights may take, the most of the disk its spill file may take, and the
    /// directory the backend makes that file in. Refused before any effect: tiers that are not
    /// ones ([`crate::plugin::repr::WeightTiersRepr::admit`]), a load this caller does not own,
    /// and — as `INVALID` — a load that has been written to or already had its tiers set.
    fn set_weight_tiers(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        tiers: &crate::plugin::repr::WeightTiersRepr,
    ) -> PluginResult<()>;
    /// **Sets a load's own disk directory before its first write** (ABI 66, group 46): where the backend makes the load's
    /// own unnamed disk files (the key/value disk tier's, plan role `kv-disk-store`). Refused before any effect: a
    /// directory that is not one ([`crate::plugin::repr::DiskDirectoryRepr::admit`]), a load this caller does not own,
    /// and, as `INVALID`, a load that has been written to or already had its directory set.
    fn set_disk_directory(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        directory: &crate::plugin::repr::DiskDirectoryRepr,
    ) -> PluginResult<()>;
    /// **Sets a load's unit homes before its first write** (ABI 47, group 19, ADR-0068): per unit
    /// class how many units the card, host and disk homes hold, the card pool's and host cache's
    /// slots and the routing profile's address. Refused before any effect: homes that are not ones
    /// ([`crate::plugin::repr::UnitHomesRepr::admit`]), a load this caller does not own, and — as
    /// `INVALID` — a load that has been written to or already had its homes set. Homes that do not
    /// add up to the model's units are the backend's `INVALID`, with no effect.
    fn set_unit_homes(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        homes: &crate::plugin::repr::UnitHomesRepr,
    ) -> PluginResult<()>;
    /// **Splits the model a load is loading by layer range across several devices** (ABI 21,
    /// group 23), between its begin and its first write. Refused before crossing: stages that are
    /// not a span ([`crate::plugin::repr::admit_device_span`]), a load this caller does not own, a
    /// stage device this caller has not opened under the load's envelope, and a load whose state is
    /// uncertain. The backend refuses a span after the first write, a second span, a first stage
    /// that is not the loading device, and — possibly only at plan time — a last layer end that is
    /// not the model's layer count.
    fn span_model(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        stages: &[crate::plugin::repr::DeviceStageRepr],
    ) -> PluginResult<()>;
    /// **Requests the compute-precision plan of the model a load is loading** (ABI 22, group 24),
    /// between its begin and its first write, and writes the backend's answer — one entry per
    /// request, what it will compute and why it differs — into `answer`, which has the request's
    /// length. Refused before crossing: a plan [`crate::plugin::repr::admit_precision_plan`]
    /// refuses, an answer destination of another length, a load this caller does not own, and a
    /// load whose state is uncertain. A required entry the backend cannot compute is its
    /// `UNSUPPORTED`, with no effect. An `OK` answer that breaks
    /// [`crate::plugin::repr::admit_precision_answer`] fences.
    ///
    /// **The `Ok` value is the arena a seat takes under the plan** (ABI 69): a graph load's, which is the begin's
    /// `arena_bytes_per_seat` where the plan changed nothing, and zero for any other load. An answer that breaks
    /// [`crate::plugin::graph::admit_planned_arena`] fences.
    fn set_precision_plan(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        plan: &[crate::plugin::repr::PrecisionRoleRepr],
        answer: &mut [crate::plugin::repr::PrecisionRoleRepr],
    ) -> PluginResult<u64>;
    /// **Makes a graph load hold a reference on the weights span of a sealed graph model** (ABI 39,
    /// group 37), between its begin and its first write. Refused before crossing: a load this caller
    /// does not own, a model this caller does not own or that is released, a load or a model that
    /// is not a graph's, the two on different devices, and a load whose state is uncertain. The
    /// backend refuses, `INVALID` with no effect, a span root hash that differs (`weights-differ`),
    /// a load that has written (`weights-after-write`) and an empty span (`weights-empty`); a
    /// refused load may still be filled by chunks.
    fn share_graph_weights(
        &mut self,
        load: ModelLoadHandle,
        from: ModelHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<()>;
    /// **Runs the model a load is loading as a tensor-parallel group of devices** (ABI 23, group
    /// 25), between its begin and its first write. Refused before crossing: ranks that are not a
    /// group ([`crate::plugin::repr::admit_tensor_span`]), a load this caller does not own, a rank
    /// device this caller has not opened under the load's envelope, and a load whose state is
    /// uncertain. The backend refuses a group after the first write, a second span of either kind,
    /// a rank zero that is not the loading device, and — possibly only at plan time — a group its
    /// engines do not run.
    fn span_tensor(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        ranks: &[crate::plugin::repr::TensorRankRepr],
    ) -> PluginResult<()>;
    /// **Declares the model a load is loading one member of a tensor group composed across plugin
    /// instances** (ABI 25, group 27), between its begin and its first write, in place of
    /// `span_tensor`: the listed devices run ranks `member.first_rank ..` of a group of
    /// `member.ranks`, and every other rank runs in another plugin instance reached through the
    /// host's exchange link. Refused before crossing: a member and list
    /// [`crate::plugin::repr::admit_tensor_member`] refuses, a load this caller does not own, a
    /// listed device this caller has not opened under the load's envelope, and a load whose state
    /// is uncertain. The backend refuses a join after the first write, beside a span of either
    /// kind, a first listed device that is not the loading device, and a group its engines do not
    /// run.
    fn join_tensor_group(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        member: &crate::plugin::repr::TensorMemberRepr,
        ranks: &[crate::plugin::repr::TensorRankRepr],
    ) -> PluginResult<()>;
    fn seal_model(
        &mut self,
        load: ModelLoadHandle,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<ModelHandle>;
    fn abort_model_load(
        &mut self,
        load: ModelLoadHandle,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<()>;
    fn release_model(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<()>;
    fn attach_workspace(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
        policy: &WorkspacePolicyRepr,
    ) -> PluginResult<WorkspaceHandle>;
    fn get_workspace_capacity(
        &mut self,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<WorkspaceCapacityRepr>;
    fn release_workspace(
        &mut self,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<()>;

    // ---- model execution state (ADR-0034 Stage 2, group 15) ------------------------------------
    //
    // The thirteen join this trait for the reason the nine above are here: they are a trusted
    // transport seam and not the ordinary execution surface. Each is one method with one
    // in-process arm and one bridge arm, so the conformance that runs over the composed transport
    // covers both without asking which it has.
    //
    // **The miss/refusal split is the serving core's and it is preserved in the status.** A park
    // that found no room, an unpark that found no handle and a graft a backend has not implemented
    // are `Ok` with a zero out-parameter, not refusals: a commit that turned eleven of these into
    // errors broke a run with prefix sharing on, because the caller took the error rather than
    // prefilling.

    /// Associates an executable with the `(model, workspace)` pair the seat context names.
    ///
    /// This is what lets one process hold several resident models on one card: without it an
    /// `execute` carries no model handle and the backend has to infer the device's single resident
    /// model. It is a binding, not an authorization — the envelope must be unchanged on return and
    /// no token crosses.
    fn bind_model(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
    ) -> PluginResult<()>;

    /// Promises the seat room for `positions`, or answers the shortfall.
    fn reserve_seat(
        &mut self,
        seat: &SeatContextRepr,
        positions: u64,
    ) -> PluginResult<SeatReservationRepr>;

    /// Gives back what the seat holds above `positions`, answering the blocks recovered.
    fn truncate_seat(&mut self, seat: &SeatContextRepr, positions: u64) -> PluginResult<u64>;

    /// Answers the seat's figures and the workspace's placement report **in one call**.
    ///
    /// One call and not two, deliberately: both are read off the same pool under the same lock at
    /// the same instant, so a caller cannot print a line whose halves never coexisted.
    fn get_seat_capacity(
        &mut self,
        seat: &SeatContextRepr,
    ) -> PluginResult<(SeatCapacityRepr, PlacementReportRepr)>;

    /// Parks the seat's prefix under the context's handle. `0` is no room, which is a miss.
    fn park_prefix(&mut self, prefix: &PrefixContextRepr) -> PluginResult<u32>;

    /// Brings a parked prefix back into the seat, answering the positions it now holds.
    /// `0` is this store holding no such handle, which is a miss.
    fn unpark_prefix(&mut self, prefix: &PrefixContextRepr) -> PluginResult<u64>;

    /// Forgets one parked prefix, answering whether this store held it.
    fn drop_parked_prefix(&mut self, prefix: &PrefixContextRepr) -> PluginResult<u32>;

    /// Reads a parked prefix into `destination`, answering the positions it holds.
    ///
    /// A destination shorter than the prefix is `MalformedBuffer`, never a truncated read;
    /// `SeatCapacityRepr::widest_parked_prefix_bytes` is how a caller sizes it.
    fn read_parked_prefix(
        &mut self,
        prefix: &PrefixContextRepr,
        destination: &mut [u8],
    ) -> PluginResult<u64>;

    /// Puts a prefix that came back from a tier below into the store, answering whether it fit.
    fn admit_parked_prefix(
        &mut self,
        prefix: &PrefixContextRepr,
        bytes: &[u8],
    ) -> PluginResult<u32>;

    /// Puts bytes straight into the seat, without going through the store.
    fn restore_prefix_bytes(
        &mut self,
        prefix: &PrefixContextRepr,
        bytes: &[u8],
    ) -> PluginResult<u32>;

    /// Grafts a stored span into the seat at `at`, turning it from `was_at` (ADR-0010).
    fn graft_prefix_bytes(&mut self, prefix: &PrefixContextRepr, bytes: &[u8])
    -> PluginResult<u32>;

    /// Runs one decode step for several requests in a single dispatch.
    ///
    /// `steps` is in submitted order and `presence` takes one byte per step in the same order: `1`
    /// when a row for that step was written into the output allocation, `0` when it was not. The
    /// answer is the number of rows written, which must equal the count of ones. A presence buffer
    /// whose length is not `steps.len()` is `MalformedBuffer`.
    ///
    /// **A bare count cannot carry this.** The host may prepare nothing for a step, or may hold the
    /// count of an older unclaimed batch, and pairing rows to steps by position alone would hand
    /// one request another's logits.
    fn decode_batched(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        presence: &mut [u8],
    ) -> PluginResult<u64>;

    /// Gives the seat back.
    fn release_seat(&mut self, seat: &SeatContextRepr) -> PluginResult<()>;

    // ---- one step into rows the caller owns (ADR-0038, group 17) -------------------------------

    /// **Runs one decode step per entry of `steps` and writes each row into its own destination.**
    ///
    /// `rows[i]` is where step `i`'s row goes and each destination is one vocabulary wide;
    /// `rows.len()` must equal `steps.len()` and anything else is `MalformedBuffer` before any step
    /// runs. `presence` carries one byte per step and the answer is the number of rows written,
    /// exactly as [`Self::decode_batched`] defines them.
    ///
    /// **Complete on return**: no event is minted and there is nothing to wait on. A batch of one
    /// is a serial step and a batch of several is a batched dispatch — the two roads a backend
    /// already has, and the caller does not choose between them.
    fn step_rows(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        rows: &mut [&mut [f32]],
        presence: &mut [u8],
    ) -> PluginResult<u64>;

    // ---- a non-generating forward into rows the caller owns (ADR-0043, group 20) ---------------

    /// **Runs each input as a whole sequence from position zero and writes each answer into its
    /// own destination.**
    ///
    /// `outputs[i]` is input `i`'s: the model's hidden width for a hidden-state input, exactly as
    /// many words as it selects for a selected-logits one. `outputs.len()` must equal
    /// `inputs.len()`; anything else, and any input [`admit_encode_request`] refuses, is
    /// `MalformedBuffer` before the plugin is reached. The answer is the number of destinations
    /// written, which must be all of them.
    ///
    /// The seat is scratch: it holds no positions before or after the call. **Complete on
    /// return**: no event is minted and there is nothing to wait on.
    fn encode(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        inputs: &[EncodeInput<'_>],
        outputs: &mut [&mut [f32]],
    ) -> PluginResult<u64>;

    // ---- speculative verification on a live seat (ABI 20, group 22) ----------------------------

    /// **Answers the logits row of every proposed token of every run in one call, leaving each
    /// named seat verify-pending.**
    ///
    /// Batched as [`Self::step_rows`] is: `seat` names the model and workspace and each run its
    /// own slot, at most once. Run `r`'s `tokens[i]` sits at `first_position + i` of its seat, and
    /// its row — in run order then token order in `rows` — receives, bit for bit and whatever the
    /// other runs are, the row a single `step_rows` of `(slot, tokens[i], first_position + i)`
    /// answers after the earlier tokens were stepped one at a time. Everything
    /// [`admit_verify_rows_request`] refuses is `MalformedBuffer` before the plugin is reached. The
    /// answer is the number of rows written, which must be all of them. Each seat must hold
    /// exactly its `first_position` positions and not be verify-pending; the backend refuses
    /// otherwise. After `Ok` every word naming a run's seat but [`Self::commit_verified`] and
    /// [`Self::release_seat`] is refused `BUSY` until the verify is committed.
    fn verify_rows(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        runs: &[crate::plugin::repr::VerifyRunInput<'_>],
        rows: &mut [&mut [f32]],
    ) -> PluginResult<u64>;

    /// **Ends the pending verify of every named seat, keeping its first `kept` tokens**, and
    /// answers how many seats were committed — all of them. Each seat then holds
    /// `first_position + kept` positions; a recurrent state becomes, bit for bit, the state after
    /// decoding only the kept tokens; an attached drafter's context is cut to the same positions.
    /// Refused by the backend for a seat that is not verify-pending or a `kept` past its verified
    /// count, and before crossing for no commits, too many or a slot named twice
    /// ([`admit_commit_request`]).
    fn commit_verified(
        &mut self,
        seat: &SeatContextRepr,
        commits: &[crate::plugin::repr::CommitVerifiedRepr],
    ) -> PluginResult<u64>;

    /// **Associates a drafter model with a target model**, slot for slot of their workspaces. Both
    /// contexts name a sealed model and its workspace with `slot == 0`; a drafter context whose
    /// model handle is null detaches. Refused by the backend unless every target seat holds no
    /// positions, except a drafter coming back from a yield of its room to the pool (ADR-0057
    /// amendment of 2026-11-13, the plan role `drafter-yield`), which attaches beside seats that hold
    /// positions and drafts only for the seats that start after it. Only under `speculative-draft`: a
    /// backend without it leaves the word null and the host refuses it before crossing.
    fn attach_drafter(
        &mut self,
        target: &SeatContextRepr,
        drafter: &SeatContextRepr,
    ) -> PluginResult<()>;

    /// **Proposes up to `out.len()` tokens following `last_token`**, the committed token at the
    /// position the seat holds and not yet fed, and answers how many it wrote. The target seat does
    /// not change. One to [`crate::plugin::repr::SPECULATIVE_VERIFY_MAX_TOKENS`] slots, refused
    /// before crossing otherwise; refused by the backend when no drafter is attached. Only under
    /// `speculative-draft`, as [`Self::attach_drafter`].
    fn draft(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        last_token: u32,
        out: &mut [u32],
    ) -> PluginResult<u64>;

    /// **The rows one verify call of the model `workspace` names takes** (ABI 84, group 22; `slot == 0`): the backend's
    /// answer read by [`crate::plugin::repr::verify_call_rows_of`], zero the default
    /// [`crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS`]. An answer outside the word's bounds is a broken bound
    /// and fences the adapter. From the answer on, every verify word and `commit_verified` naming the model is held to
    /// it before crossing; a model never asked is held to the default.
    fn verify_call_rows(&mut self, workspace: &SeatContextRepr) -> PluginResult<u64>;

    /// **The host's gate let the request on `seat` go** (ABI 86, group 22): it asks no draft for the seat again in its
    /// request, and the backend feeds its drafter nothing for the seat, lets its context go and keeps no rule of a seat
    /// that may draft for it, until the seat's next request starts at position zero. Admitted as a seat word whose
    /// workspace this caller owns; a live ticket on the seat refuses nothing (the backend lets a step in flight go at
    /// its next pass boundary). `OK` with no effect where no drafter is attached.
    fn let_go_drafting(&mut self, seat: &SeatContextRepr) -> PluginResult<()>;

    /// **The verify records of the live seat `seat` names go back to the pool for a waiting request** (ABI 92, group 22;
    /// `held`), or are promised to it again where they fit. Answers the bytes moved: zero after a hold, nothing was given and
    /// the seat drafts on; zero after a release, there is no room and it stays held. Admitted as [`Self::let_go_drafting`].
    fn hold_drafting(&mut self, seat: &SeatContextRepr, held: bool) -> PluginResult<u64>;

    // ---- a seated speech model streamed a patch at a time (ABI 87 group 51) ------------------------

    /// **Answers what the loaded speech model is** (`get_speech_patches`), the sealed model and its load context as
    /// [`Self::get_voice`] takes them. The host writes [`crate::plugin::repr::SpeechPatchesInfoRepr::UNWRITTEN`] first;
    /// an answer that breaks [`crate::plugin::repr::SpeechPatchesInfoRepr::admit`] fences. From the answer on, the
    /// model's seat words are held to it before crossing; a model never asked refuses them (`MalformedBuffer`).
    fn get_speech_patches(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<crate::plugin::repr::SpeechPatchesInfoRepr>;

    /// **Encodes a reference's samples into latent patches** (`encode_reference`), answering the patch count. Refused
    /// `MalformedBuffer` before the plugin is reached: a reference that is not a whole number of patches, past
    /// `max_patches`, or a destination shorter than its patches' latents
    /// ([`crate::plugin::repr::SpeechPatchesInfoRepr::admit_reference`]). An answer other than the reference's patch
    /// count fences.
    fn encode_reference(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
        samples: &[f32],
        latents: &mut [f32],
    ) -> PluginResult<u64>;

    /// **Runs each named seat's prompt** (`prefill_speech`, ABI 88): `workspace` names the workspace (its slot only the
    /// call's, as [`Self::step_speech_rows`]), each row's seat holds no position, and the answer is one
    /// [`crate::plugin::repr::SpeechPrefillAnswerRepr`] a row. Everything
    /// [`crate::plugin::repr::admit_speech_prefill_rows`] refuses against the model's answer is `MalformedBuffer` before
    /// the plugin is reached; answers that break [`crate::plugin::repr::SpeechPrefillAnswerRepr::admit_all`] fence. A
    /// `PARTIAL` refusal of the call is the backend's word that rows failed after they began to run: the caller releases
    /// every seat the call named.
    fn prefill_speech(
        &mut self,
        executable: ExecutableHandle,
        workspace: &SeatContextRepr,
        rows: &[crate::plugin::repr::SpeechPrefillRowInput<'_>],
    ) -> PluginResult<Vec<crate::plugin::repr::SpeechPrefillAnswerRepr>>;

    /// **Makes each named seat's next patch** (`step_speech_rows`): `workspace` names the workspace (its slot only the
    /// call's, as [`Self::step_rows`]), `rows[i]`'s samples land in `destinations[i]`, and the answer is one
    /// [`crate::plugin::repr::SpeechStepAnswerRepr`] a row. Everything [`crate::plugin::repr::admit_speech_rows`]
    /// refuses is `MalformedBuffer` before the plugin is reached; a row the backend refuses is that row's status and the
    /// others run; an answer that breaks [`crate::plugin::repr::SpeechStepAnswerRepr::admit`] fences. A `PARTIAL`
    /// refusal of the call is the backend's word that rows failed after they began to run: the caller releases every
    /// seat the call named.
    fn step_speech_rows(
        &mut self,
        executable: ExecutableHandle,
        workspace: &SeatContextRepr,
        rows: &[crate::plugin::repr::SpeechStepInput<'_>],
        destinations: &mut [&mut [f32]],
    ) -> PluginResult<Vec<crate::plugin::repr::SpeechStepAnswerRepr>>;

    // ---- a loaded tensor graph on caller-owned tensors (ADR-0045, group 21) --------------------

    /// **Begins a group-13 load of a specialised graph** in place of `begin_model_load`.
    ///
    /// The artifact crosses as a decoder's manifest does; `load` names the ports, and its two
    /// identity hashes must equal the host's own recomputation. Everything
    /// [`crate::plugin::graph::admit_graph_load`] refuses is `MalformedBuffer` before the plugin
    /// is reached. The answer's workspace is the graph's only one: `attach_workspace` and
    /// `get_workspace_capacity` are refused on it, and so is every decoder seat word.
    fn begin_graph_load(
        &mut self,
        device: DeviceHandle,
        context: &ModelLoadContextRepr,
        artifact_bytes: &[u8],
        artifact_hash: ContentHashRepr,
        load: &crate::plugin::graph::GraphLoad<'_>,
    ) -> PluginResult<crate::plugin::repr::GraphLoadAnswerRepr>;

    /// **Runs one to `max_requests` requests on the slot `seat` names** of a graph's workspace.
    ///
    /// Each output's `rank`, `shape` and `written` are filled on an `Ok` answer only, after the
    /// host checked them against its own copy of the load; an answer that breaks a bound refuses
    /// and fences. The answer is the number of requests answered, which is all of them.
    fn run_graph(
        &mut self,
        seat: &SeatContextRepr,
        requests: &mut [crate::plugin::graph::GraphRequest<'_, '_>],
    ) -> PluginResult<u64>;

    // ---- graph calls in flight (ABI 67, group 47) ----------------------------------------------

    /// **Accepts one graph call under `ticket` and returns before the device has finished** (ADR-0013 amendment of
    /// 2026-12-01 on graph calls in flight). The requests are admitted as [`Self::run_graph`] admits them, and request `i`
    /// runs in seat `seat.slot + i`, inside the load's seats. Refused before any effect: a ticket live on the workspace
    /// (`INVALID`), [`crate::plugin::graph::GRAPH_MAX_IN_FLIGHT`] calls already in flight on the backend, or a seat a live
    /// ticket holds (`BUSY`). The outputs' storage is not kept: only each one's port, type and capacity.
    fn enqueue_graph(
        &mut self,
        seat: &SeatContextRepr,
        requests: &mut [crate::plugin::graph::GraphRequest<'_, '_>],
        ticket: u64,
    ) -> PluginResult<()>;

    /// **Where a graph ticket stands**, with no wait; an unknown ticket is `INVALID` and a `DONE` answer does not retire it.
    fn poll_graph(
        &mut self,
        seat: &SeatContextRepr,
        ticket: u64,
    ) -> PluginResult<crate::plugin::repr::StepStateRepr>;

    /// **Waits for a graph ticket and writes its outputs as [`Self::run_graph`] would have**, then retires it. `requests`
    /// are the ticket's, in order, with no inputs and each output's port, type and capacity as enqueued. A ticket that
    /// failed answers `run_graph`'s refusal.
    fn collect_graph(
        &mut self,
        seat: &SeatContextRepr,
        ticket: u64,
        requests: &mut [crate::plugin::graph::GraphRequest<'_, '_>],
    ) -> PluginResult<u64>;

    // ---- serving support (ADR-0037, group 16) --------------------------------------------------
    //
    // The three join this trait for the reason group 15 is here: the same trusted seam, one
    // in-process arm and one bridge arm, the same ownership comparison against the retained
    // workspace record. Each names a seat context; the first two act on its workspace.

    /// Sets the host bytes the workspace's prefix store may hold. Zero switches the store off.
    ///
    /// Configuration, not an authorization. A backend refuses it `BUSY` while a prefix is parked.
    fn set_prefix_store_budget(&mut self, seat: &SeatContextRepr, bytes: u64) -> PluginResult<()>;

    /// Answers the figures of the operator's placement line for the workspace's model.
    ///
    /// **Held to the byte** (ADR-0040 §4): where group 19 is declared the host also reads the
    /// seat's [`Self::get_weights_on_disk`], and a ledger whose weights in host memory are not
    /// exactly the arena less the card's part less that figure fences, as does a disk share past
    /// the disk ceiling set on the model's load — zero for a load no disk tier was set on.
    fn get_placement_ledger(&mut self, seat: &SeatContextRepr)
    -> PluginResult<PlacementLedgerRepr>;

    /// **The bytes of the seat's model its spill file streams** (ADR-0040, group 19): what the
    /// placement ledger's host figure leaves out. An answer past the disk ceiling set on the
    /// model's load — zero for a load no disk tier was set on — fences.
    fn get_weights_on_disk(
        &mut self,
        seat: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::WeightsOnDiskRepr>;

    /// **The unit tiers of the seat's model** (ABI 47, group 19, ADR-0068): its homes and caches by
    /// class in bytes and the descriptive counters since the load. An answer
    /// [`crate::plugin::repr::admit_unit_tiers`] refuses — more on disk than the disk ceiling set on
    /// the model's load, or anything placed by unit for a model whose load set no homes — fences.
    fn get_unit_tiers(
        &mut self,
        seat: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::UnitTierLedgerRepr>;

    /// **One stage's placement ledger of the model the seat names** (ABI 21, group 23): stage
    /// `stage` of a spanned model, or — for a model loaded without a span — stage zero, its whole
    /// ledger. A stage at or past the model's stage count is the backend's `INVALID`; one at or past
    /// [`crate::plugin::repr::DEVICE_SPAN_MAX_STAGES`] is refused before crossing. The answer is
    /// held to the ledger's own rules, its disk share — what its weights leave out of both the card
    /// and host — no more than the disk ceiling set on the model's load; a ledger that breaks them
    /// fences.
    fn get_stage_ledger(
        &mut self,
        seat: &SeatContextRepr,
        stage: u32,
    ) -> PluginResult<PlacementLedgerRepr>;

    /// **The effective compute-precision plan of the sealed model the seat names** (ABI 22, group
    /// 24): one entry per role the backend computes, written into `out` (one to
    /// [`crate::plugin::repr::PRECISION_PLAN_MAX_ROLES`] entries), and the count. An answer that
    /// breaks [`crate::plugin::repr::admit_effective_plan`], or a count past the destination,
    /// fences.
    fn get_precision_plan(
        &mut self,
        seat: &SeatContextRepr,
        out: &mut [crate::plugin::repr::PrecisionRoleRepr],
    ) -> PluginResult<u64>;

    /// **The links between the ranks of the sealed tensor group the seat names** (ABI 23, group
    /// 25), as the backend measured them at load, written into `out` (one to
    /// [`crate::plugin::repr::TENSOR_LINKS_MAX`] entries), and the count: zero for a model that is
    /// not a tensor group. An answer that breaks [`crate::plugin::repr::admit_tensor_links`], or a
    /// count past the destination, fences.
    fn get_tensor_links(
        &mut self,
        seat: &SeatContextRepr,
        out: &mut [crate::plugin::repr::TensorLinkRepr],
    ) -> PluginResult<u64>;

    /// **What the sealed model the seat names is composed as** (ABI 24, group 26): its group size
    /// (one for a model that is no tensor group), attention layout, sum rule, canonical depth,
    /// exchange algorithms and exchange precision, as its load settled them. An answer that breaks
    /// [`crate::plugin::repr::TensorCompositionRepr::admit`] fences.
    fn get_tensor_composition(
        &mut self,
        seat: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::TensorCompositionRepr>;

    /// Answers the device time of the seat's last step in nanoseconds, or `u64::MAX` for unknown.
    fn last_step_occupancy(&mut self, seat: &SeatContextRepr) -> PluginResult<u64>;

    // ---- prefix blocks shared between seats (ADR-0052, ABI 26 group 28) ------------------------

    /// **Freezes the seat's first `positions` positions as the handle the host names**: 1 published,
    /// 0 when the backend does not share that prefix (a miss with no effect). Both sides admit the
    /// word by [`crate::plugin::repr::PrefixShareRepr::admit`]; an answer above 1 fences.
    fn publish_prefix(&mut self, share: &crate::plugin::repr::PrefixShareRepr)
    -> PluginResult<u32>;

    /// **Maps the handle's first `positions` positions into an empty seat**, answering the positions
    /// attached: `positions` or 0 (no such handle, or one the scope does not admit). An answer that
    /// is neither fences.
    fn attach_prefix(&mut self, share: &crate::plugin::repr::PrefixShareRepr) -> PluginResult<u64>;

    /// **Gives the handle's reference back**, answering 1 when it was held. An answer above 1 fences.
    fn drop_prefix(&mut self, share: &crate::plugin::repr::PrefixShareRepr) -> PluginResult<u32>;

    /// **How many blocks the handle and the seat are each the last holder of.** An answer that
    /// breaks [`crate::plugin::repr::PrefixHoldingRepr::admit`] fences.
    fn get_prefix_holding(
        &mut self,
        share: &crate::plugin::repr::PrefixShareRepr,
    ) -> PluginResult<crate::plugin::repr::PrefixHoldingRepr>;

    /// **Asks up to `blocks` of the handle's blocks no seat maps into its model's host store** (ABI 59, `prefix-spill`),
    /// answering the blocks the backend planned to move: the move is asynchronous and lands when a later word settles it.
    /// Fewer where the store is full, the handle is held by a move or no block is unmapped; zero where the model has no
    /// store, and zero for a foreign or absent handle. Zero blocks is answered zero without the backend; an answer past
    /// `blocks` fences.
    fn spill_prefix(
        &mut self,
        share: &crate::plugin::repr::PrefixShareRepr,
        blocks: u64,
    ) -> PluginResult<u64>;

    // ---- recurrent-state snapshots (ADR-0053, ABI 27 group 29) ---------------------------------

    /// **Sets the host bytes the workspace's recurrent snapshot store may hold.** Zero switches it
    /// off. Configuration, not an authorization; a backend refuses it `BUSY` while any snapshot is
    /// held.
    fn set_snapshot_budget(&mut self, seat: &SeatContextRepr, bytes: u64) -> PluginResult<()>;

    /// **Answers the shape of the workspace's recurrent snapshot store.** An answer that breaks
    /// [`crate::plugin::repr::SnapshotStoreRepr::admit`] fences.
    fn get_snapshot_store(
        &mut self,
        seat: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::SnapshotStoreRepr>;

    // ---- seat lifecycle (ADR-0067, ABI 41 group 38) --------------------------------------------

    /// **Takes a seat from the workspace's pools** and answers its id, or the pool that could not
    /// give (nothing taken). The context names the workspace and its `slot` must be zero. An answer
    /// that breaks [`crate::plugin::repr::SeatAcquireRepr::admit`] fences.
    fn acquire_seat(
        &mut self,
        workspace: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::SeatAcquireRepr>;

    /// **Gives a seat and everything it held back.** Refused `BUSY` with no effect while the seat
    /// holds blocks, a park, a prefix attachment or a pending verify. Not [`Self::release_seat`],
    /// which ends a request on a seat that stays.
    fn retire_seat(&mut self, seat: &SeatContextRepr) -> PluginResult<()>;

    /// **How many more seats can be taken now**, the bound of the id range and the bytes a seat
    /// costs. Advisory. The context names the workspace and its `slot` must be zero. An answer that
    /// breaks [`crate::plugin::repr::SeatSupplyRepr::admit`] fences.
    fn get_seat_supply(
        &mut self,
        workspace: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::SeatSupplyRepr>;

    /// **Pins a seat (`pinned` 1) or lifts its pin (0)** (ABI 53, `seat-pin`): a pinned seat's blocks move only when
    /// nothing unpinned can. Advisory, no effect on any bit; any other word is refused before the backend.
    fn pin_seat(&mut self, seat: &SeatContextRepr, pinned: u32) -> PluginResult<()>;

    /// **Spills up to `blocks` of a seat's blocks into its model's host store** (ABI 56, `seat-spill`): its oldest
    /// unshared blocks below its keep tail, the freed card room given back to the card's ledger; answers the blocks moved
    /// (fewer where the store is full or the seat pinned or held by a move, zero where the model has no store). Zero
    /// blocks is answered zero without the backend; an answer past `blocks` fences.
    fn spill_seat(&mut self, seat: &SeatContextRepr, blocks: u64) -> PluginResult<u64>;

    // ---- prefix transfer images (ADR-0054, ABI 28 group 30) ------------------------------------

    /// **One `export_prefix` window.** A query (`image_bytes == 0`, empty destination) stages the
    /// handle's whole image and answers its length or 0; a read copies the window at `offset` and
    /// answers `image_bytes` or 0. Both sides admit the word by
    /// [`crate::plugin::repr::PrefixTransferRepr::admit_window`]; an answer outside
    /// [`crate::plugin::repr::PrefixTransferRepr::answer_in_bounds`] fences.
    fn export_prefix(
        &mut self,
        transfer: &crate::plugin::repr::PrefixTransferRepr,
        destination: &mut [u8],
    ) -> PluginResult<u64>;

    /// **One `import_prefix` window**, in order: 0 on every window but the completing one, which
    /// answers `share.positions` (the seat stands there as after an attach) or 0 (a miss). Admitted
    /// and bounded as [`Self::export_prefix`] is.
    fn import_prefix(
        &mut self,
        transfer: &crate::plugin::repr::PrefixTransferRepr,
        source: &[u8],
    ) -> PluginResult<u64>;

    // ---- seat images (ABI 49 group 43) ---------------------------------------------------------

    /// **One `export_seat` window.** A query (`image_bytes == 0`, empty destination) answers the
    /// length of the image of the seat's positions `[start, start + len)` or 0 and stages nothing;
    /// a read copies the window at `offset` straight from the seat and answers `image_bytes` or 0.
    /// Both sides admit the word by [`crate::plugin::repr::SeatImageRepr::admit_window`] and refuse
    /// a seat a live ticket holds `BUSY`; an answer outside
    /// [`crate::plugin::repr::SeatImageRepr::export_answer_in_bounds`] fences.
    fn export_seat(
        &mut self,
        image: &crate::plugin::repr::SeatImageRepr,
        destination: &mut [u8],
    ) -> PluginResult<u64>;

    /// **One `import_seat` window**, in order: nothing on every window but the completing one,
    /// which answers the seat standing at `start + len`, a miss, or the pool that could not give
    /// (nothing taken). Admitted as [`Self::export_seat`] is; an answer outside
    /// [`crate::plugin::repr::SeatImageRepr::import_answer_in_bounds`] fences.
    fn import_seat(
        &mut self,
        image: &crate::plugin::repr::SeatImageRepr,
        source: &[u8],
    ) -> PluginResult<crate::plugin::repr::SeatImageAnswerRepr>;

    /// **What a seat image of this model can be.** The context names the workspace and its `slot`
    /// must be zero. An answer that breaks [`crate::plugin::repr::SeatImageLimitsRepr::admit`]
    /// fences.
    fn get_seat_image_limits(
        &mut self,
        workspace: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::SeatImageLimitsRepr>;

    // ---- asynchronous prefix transfers (ABI 54 group 44) ----------------------------------------

    /// **Registers `region`, host memory for asynchronous transfers,** and answers its id (ABI 54). The host makes the
    /// region ([`crate::plugin::ffi::TransferRegion::zeroed`], or [`crate::plugin::ffi::TransferRegion::touched`] on worker
    /// threads, so the word itself pays no page faults: AMD's measurement of 2026-11-17, 0.8 s of the serve loop's for a 155K
    /// image's chunks; the serving host reserves its whole move pool so at start, owner decision of 2026-11-18); whole
    /// pages, its length a multiple of the model's `alignment`, which its address must be a multiple of too (every region's is a multiple of [`crate::plugin::ffi::TRANSFER_REGION_ALIGN`]; a model that asks more is refused `UNSUPPORTED`). From then on the adapter owns it: the host reaches its bytes through [`Self::transfer_region`].
    /// The context names the workspace, `slot` zero. A refusal has no effect but the region's drop.
    fn register_region(
        &mut self,
        workspace: &SeatContextRepr,
        region: crate::plugin::ffi::TransferRegion,
    ) -> PluginResult<u64>;

    /// **Gives a region up** (ABI 54): refused `BUSY` while a transfer names it, and (ABI 76) for a region the backend
    /// lent while any handle but the adapter's holds it (a reader, a writer); the memory is freed once the backend
    /// answers `OK` (the host's by the host, a lent region's by the backend).
    fn unregister_region(&mut self, workspace: &SeatContextRepr, region: u64) -> PluginResult<()>;

    /// **A region of the backend's own memory** (ABI 76, group 49): `bytes` (a nonzero multiple of the model's
    /// `alignment`) the backend allocates where the system's reclaim never takes them, mapped into every card of the
    /// model, answered as a group 44 region's id. From then on it is a region as [`Self::register_region`]'s are, but its
    /// memory is the backend's: the adapter never frees it and gives it back through [`Self::unregister_region`] only
    /// once nothing else holds it. Refused before any effect: a model past its `max_registered_bytes` (`BUSY`), a size
    /// that is not whole aligned pages (`MalformedBuffer`). An answer that breaks the word's bound fences.
    fn lend_region(&mut self, workspace: &SeatContextRepr, bytes: u64) -> PluginResult<u64>;

    /// **Stages the host's side rows of the next row-carrying step word on the workspace** (ABI 78, group 50
    /// `stage_side_rows`): for every row of that word, keyed by its slot, token and position, the bytes the host gathered
    /// for it (a routed-stream model's n-gram table rows). The context names the workspace, `slot` zero. Refused before
    /// any effect: a payload past [`crate::plugin::repr::StepSideRowsRepr::admit`]'s bounds (`MalformedBuffer`), a
    /// plugin without the group, and (the backend's `INVALID`) a model whose step reads no side rows or rows of another
    /// shape.
    fn stage_side_rows(
        &mut self,
        workspace: &SeatContextRepr,
        rows: &crate::plugin::repr::StepSideRows,
    ) -> PluginResult<()>;

    /// **Stages the side rows of the chained call `ticket` already enqueued on the workspace** (ABI 79, group 50
    /// `stage_side_rows_behind`, under `side-rows-behind`): its steps read their tokens from the previous picks, and its
    /// pass waits on the device before the first layer that reads side rows until these land. Keyed as
    /// [`Self::stage_side_rows`], each row's token the pick the host collected for that row's source. Refused before any
    /// effect: a payload past [`crate::plugin::repr::StepSideRowsRepr::admit`]'s bounds (`MalformedBuffer`), a plugin
    /// without the word, and (the backend's `INVALID`) a ticket that waits for no rows or a payload that is not its rows.
    fn stage_side_rows_behind(
        &mut self,
        workspace: &SeatContextRepr,
        ticket: u64,
        rows: &crate::plugin::repr::StepSideRows,
    ) -> PluginResult<()>;

    /// **A region's bytes, to write**, refused `BUSY` while a transfer in flight names it (the host writes no export
    /// segment, and rewrites no import segment, between enqueue and collect) or a reader holds it.
    fn transfer_region(
        &mut self,
        workspace: &SeatContextRepr,
        region: u64,
    ) -> PluginResult<&mut [u8]>;

    /// **A reader's handle to `length` bytes of a region from `offset`** (ABI 54): the bytes an export left there, shared
    /// (the memory tier keeps the image in them, the disk worker reads them); refused `BUSY` while an export into that
    /// range is in flight, `INVALID` for a range past the region. While a reader holds it no export is enqueued into the
    /// range and the host cannot write the region.
    fn share_transfer_region(
        &mut self,
        workspace: &SeatContextRepr,
        region: u64,
        range: (u64, u64),
    ) -> PluginResult<std::sync::Arc<crate::plugin::ffi::RegionPart>>;

    /// **Lends a registered region to one writer** (ABI 54; the disk read-back into a move pool's chunks), refused `BUSY`
    /// while a move names it or a reader holds it; while the writer lives the region is shared with no reader, named in no
    /// move and not given up ([`crate::plugin::ffi::RegionWriter`]'s exclusivity argument).
    fn region_writer(
        &mut self,
        workspace: &SeatContextRepr,
        region: u64,
    ) -> PluginResult<crate::plugin::ffi::RegionWriter>;

    /// **Enqueues a handle's whole transfer image into `segments` under `ticket`** (ABI 54). Refused before any effect: a
    /// transfer that is not a whole image, segments the model's limits refuse or that leave their regions or overlap a
    /// move in flight (`MalformedBuffer`/`INVALID`), a live ticket (`INVALID`), a model with `max_in_flight` moves already
    /// (`BUSY`). The handle stays held until collect.
    fn enqueue_export_prefix(
        &mut self,
        transfer: &crate::plugin::repr::PrefixTransferRepr,
        segments: &[crate::plugin::repr::TransferSegmentRepr],
        ticket: u64,
    ) -> PluginResult<()>;

    /// **Enqueues a handle's whole image from `segments` into the empty seat `transfer.share.slot`** (ABI 54), admitted as
    /// [`Self::enqueue_export_prefix`] is and refused `BUSY` on a seat a ticket holds; the seat is import-pending until
    /// collect. **Or one window of it** (ABI 60) where the model's limits state import windows
    /// ([`crate::plugin::repr::TransferAsyncLimitsRepr::admits_import_window`]): beside the seat's own chain's windows in
    /// flight only when it starts where the last of them ends, of the same image, under `max_import_windows_per_seat`.
    fn enqueue_import_prefix(
        &mut self,
        transfer: &crate::plugin::repr::PrefixTransferRepr,
        segments: &[crate::plugin::repr::TransferSegmentRepr],
        ticket: u64,
    ) -> PluginResult<()>;

    /// **Enqueues a seat range's whole image into `segments`** (ABI 54, `seat-image`); the seat is export-pending until
    /// collect.
    fn enqueue_export_seat(
        &mut self,
        image: &crate::plugin::repr::SeatImageRepr,
        segments: &[crate::plugin::repr::TransferSegmentRepr],
        ticket: u64,
    ) -> PluginResult<()>;

    /// **Enqueues a seat range's whole image from `segments` into the acquired seat standing at `image.start`** (ABI 54,
    /// `seat-image`); the seat is import-pending until collect. A window of it as [`Self::enqueue_import_prefix`] takes one
    /// (ABI 60).
    fn enqueue_import_seat(
        &mut self,
        image: &crate::plugin::repr::SeatImageRepr,
        segments: &[crate::plugin::repr::TransferSegmentRepr],
        ticket: u64,
    ) -> PluginResult<()>;

    /// **Where a move stands** (ABI 54); a poll may advance it. An answer that breaks
    /// [`crate::plugin::repr::TransferStateRepr::admit`] fences.
    ///
    /// **The records of an `INVALID` at `poll_transfer`, `cancel_transfer` and `collect_transfer`, the contract of
    /// every backend that declares the group** (the AMD coordinator's ruling of 2026-11-20; AMD since
    /// `660b4ccd7`), both code `OTHER`, read by the detail's opening:
    ///
    /// - [`TRANSFER_UNKNOWN_TICKET`] ` ticket=<N>`: the backend holds no move under this ticket (it never did, or
    ///   it dropped it). The move has ended and did not land; nothing of it will ever answer. From all three words.
    /// - [`TRANSFER_WINDOW_OUT_OF_ORDER`] ` ticket=<N> seat=<S> offset=<O> expected_ticket=<T|none>
    ///   expected_offset=<E|unknown>`: collect's order check. The ticket is LIVE: an earlier window of its chain
    ///   is to be collected first.
    ///
    /// A host ends a move on the first and never on the second; an `INVALID` with any other record, or none, says
    /// nothing about the ticket.
    fn poll_transfer(
        &mut self,
        workspace: &SeatContextRepr,
        ticket: u64,
    ) -> PluginResult<crate::plugin::repr::TransferStateRepr>;

    /// **Stops feeding a move** (ABI 54): it completes `FAILED` once what was submitted drains.
    fn cancel_transfer(&mut self, workspace: &SeatContextRepr, ticket: u64) -> PluginResult<()>;

    /// **Retires a finished move and answers what it did** (ABI 54): `BUSY` while it is pending. An answer that breaks
    /// [`crate::plugin::repr::TransferAnswerRepr::admit`], or an import landing anywhere but the image's end, fences.
    fn collect_transfer(
        &mut self,
        workspace: &SeatContextRepr,
        ticket: u64,
    ) -> PluginResult<crate::plugin::repr::TransferAnswerRepr>;

    /// **What a model's asynchronous moves may be** (ABI 54). An answer that breaks
    /// [`crate::plugin::repr::TransferAsyncLimitsRepr::admit`] fences.
    fn get_transfer_async_limits(
        &mut self,
        workspace: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::TransferAsyncLimitsRepr>;

    // ---- prompt chunks of several seats in one call (ADR-0058, ABI 30 group 31) ----------------

    /// **Runs one prompt chunk on each named seat in one call**, and answers how many rows it
    /// wrote — one per deciding chunk, all of them.
    ///
    /// Batched as [`Self::verify_rows`] is: `seat` names the model and workspace and each chunk its
    /// own slot, at most once. Each chunk is, bit for bit and whatever the others are, the ordinary
    /// prefill of that chunk on that seat; a deciding chunk's row goes to the next destination of
    /// `rows`, in chunk order. Everything [`admit_prefill_rows_request`] refuses is
    /// `MalformedBuffer` before the plugin is reached; the seats' positions, pending verifies,
    /// reservations and the vocabulary are the backend's to check.
    fn prefill_rows(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
        rows: &mut [&mut [f32]],
    ) -> PluginResult<u64>;

    /// **[`Self::prefill_rows`] carrying a cut budget of `cut_ms` milliseconds** (ABI 80, ADR-0013 amendment of
    /// 2026-12-10 on a prompt pass cut by its layers): the backend may stop the pass at a layer's end after about that
    /// long, answering the ordinary `BUSY` recorded [`crate::plugin::repr::PROMPT_PASS_CUT`] with nothing committed, and
    /// the same call goes on with it. The default sends no budget: the pass runs whole, which the word permits.
    fn prefill_rows_cut(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
        rows: &mut [&mut [f32]],
        cut_ms: u16,
    ) -> PluginResult<u64> {
        let _ = cut_ms;
        self.prefill_rows(executable, seat, chunks, rows)
    }

    // ---- one seat's consecutive prompt chunks in one word (ABI 72 group 48) ---------------------

    /// **Runs one seat's consecutive prompt chunks in one word**, each bit for bit the `prefill_rows` call of that one
    /// chunk after the ones before it, and answers the chunks written whole: every one on `Ok`.
    ///
    /// `completed` is the word's out parameter, written on every answer past admission: on a refusal it says how many
    /// chunks were written whole before the one that failed (an ordinary code leaves the seat exactly at their end,
    /// `PARTIAL` where nothing can say). Everything [`admit_prefill_chunk_run_request`] refuses is `MalformedBuffer`
    /// before the plugin is reached, with `completed` left at zero; a count past the run fences.
    fn prefill_chunk_run(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
        rows: &mut [&mut [f32]],
        completed: &mut u64,
    ) -> PluginResult<u64>;

    /// **[`Self::prefill_chunk_run`] carrying a cut budget of `cut_ms` milliseconds** (ABI 93, ADR-0013 amendment of
    /// 2026-12-25 on a run held between its layers): the backend may stop the run after about that long, answering the
    /// ordinary `BUSY` recorded [`crate::plugin::repr::PROMPT_PASS_CUT`] with `completed` zero and nothing committed, and
    /// the same run goes on with it. The default sends no budget: the run is written whole, which the word permits.
    fn prefill_chunk_run_cut(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
        rows: &mut [&mut [f32]],
        completed: &mut u64,
        cut_ms: u16,
    ) -> PluginResult<u64> {
        let _ = cut_ms;
        self.prefill_chunk_run(executable, seat, chunks, rows, completed)
    }

    // ---- a speech encoder window and its cross region (ADR-0060, ABI 31 group 32) --------------

    /// **Runs the model's speech encoder on one feature window and keeps its product in the seat**,
    /// answering the cross positions written. The seat holds no cross region and no positions
    /// (`BUSY` otherwise). Everything [`admit_encode_features_request`] refuses is `MalformedBuffer`
    /// before the plugin is reached; an answer of zero, or above the region the model declares,
    /// fences. **An image window with a cut budget** (ABI 91) may answer the ordinary `BUSY` recorded
    /// [`crate::plugin::repr::TOWER_PASS_CUT`] with nothing committed; the same window goes on.
    fn encode_features(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        window: &crate::plugin::repr::FeatureWindowInput<'_>,
    ) -> PluginResult<u64>;

    /// **Answers what a seat of the model must hold for an encoder product.** An answer that breaks
    /// [`crate::plugin::repr::CrossRegionRepr::admit`] fences.
    fn get_cross_region(
        &mut self,
        seat: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::CrossRegionRepr>;

    /// **Releases the seat's cross region.** A seat holding none is untouched.
    fn drop_cross(&mut self, seat: &SeatContextRepr) -> PluginResult<()>;

    // ---- asynchronous steps: accept now, answer later (ADR-0064, ABI 36 group 35) -------------

    /// **Accepts one `step_rows` under `ticket` and returns at once.** The steps are copied; no
    /// destination is named, so nothing is written until [`Self::collect_step`]. Refused before
    /// any effect: a request [`admit_enqueue_step_rows_request`] refuses (`MalformedBuffer`), a
    /// `ticket` that is live on the executable (`INVALID`), and a seat any of whose steps has a
    /// live ticket (`BUSY`). The backend's own `BUSY` past its `max_in_flight` passes through.
    fn enqueue_step_rows(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        ticket: u64,
    ) -> PluginResult<()>;

    /// **Accepts one `encode_features` under `ticket` and returns at once.** Refused as
    /// [`Self::enqueue_step_rows`] is, and — `INVALID`, by name — for a model whose seats hold no
    /// cross region (no group 32 semantics).
    fn enqueue_encode_features(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        window: &crate::plugin::repr::FeatureWindowInput<'_>,
        ticket: u64,
    ) -> PluginResult<()>;

    /// **Where a ticket stands.** An unknown or already collected ticket is `INVALID`; a `DONE`
    /// answer does not retire the ticket. An answer that breaks
    /// [`crate::plugin::repr::StepStateRepr::admit`] fences.
    fn poll_step(
        &mut self,
        executable: ExecutableHandle,
        ticket: u64,
    ) -> PluginResult<crate::plugin::repr::StepStateRepr>;

    /// **Waits for a ticket and writes its answer as the synchronous word would have**, then
    /// retires it. `rows` and `presence` are the destinations of a step ticket (one row per step,
    /// one presence byte per step) and empty for an encode ticket, whose answer is the cross
    /// positions. A ticket that failed answers the synchronous word's refusal.
    fn collect_step(
        &mut self,
        executable: ExecutableHandle,
        ticket: u64,
        rows: &mut [&mut [f32]],
        presence: &mut [u8],
    ) -> PluginResult<u64>;

    // ---- chained greedy steps (ABI 44 group 41) ------------------------------------------------

    /// **Accepts greedy steps under `ticket` and returns at once** (ABI 44). Refused before any
    /// effect: a request [`admit_enqueue_step_greedy_request`] refuses (`MalformedBuffer`), a
    /// `ticket` that is live on the executable (`INVALID`), a step with `PREVIOUS_PICK` whose seat
    /// holds no live chained ticket (`INVALID`), and a seat that holds a ticket of another word,
    /// two chained tickets already, or (for a `GIVEN` step) any ticket (`BUSY`). The backend's own
    /// `BUSY` (a dry pool, the window, a drain it would need, an executable whose capability row
    /// says one ticket a seat) passes through.
    fn enqueue_step_greedy(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[crate::plugin::repr::ChainedStepRepr],
        ticket: u64,
    ) -> PluginResult<()>;

    /// **Waits for a chained ticket and writes one pick per step**, then retires it. A ticket of
    /// another word is `INVALID` (as is `collect_step` of a chained ticket). A record that breaks
    /// [`crate::plugin::repr::GreedyPickRepr::admit`] fences.
    fn collect_step_greedy(
        &mut self,
        executable: ExecutableHandle,
        ticket: u64,
        answers: &mut [crate::plugin::repr::GreedyPickRepr],
    ) -> PluginResult<u64>;

    /// **[`Self::enqueue_step_greedy`] with a kind and a parameter record a step** (ABI 70): `kinds[i]` is `1` for a
    /// step answering its greedy pick and `2` for one answering its sampled pick under `params[i]`. Refused before any
    /// effect: everything [`admit_enqueue_step_picks_request`] refuses (`MalformedBuffer`) and every rule of
    /// [`Self::enqueue_step_greedy`], whose per-seat rule counts the tickets of both chained words alike. The backend's
    /// own `BUSY` passes through.
    fn enqueue_step_picks(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[crate::plugin::repr::ChainedStepRepr],
        kinds: &[u8],
        params: &[crate::plugin::repr::SamplingParamsRepr],
        ticket: u64,
    ) -> PluginResult<()>;

    /// **Waits for a ticket of [`Self::enqueue_step_picks`] and writes its picks** (ABI 70): one greedy record a step of
    /// kind `1` into `greedy` and one sampled record a step of kind `2` into `sampled`, each in step order, then retires
    /// it. A ticket of another word is `INVALID`; destinations that are not the ticket's counts are `MalformedBuffer`
    /// and leave it live; an answer of another count, or a record that breaks its own `admit`, fences.
    fn collect_step_picks(
        &mut self,
        executable: ExecutableHandle,
        ticket: u64,
        greedy: &mut [crate::plugin::repr::GreedyPickRepr],
        sampled: &mut [crate::plugin::repr::SampledPickRepr],
    ) -> PluginResult<u64>;

    // ---- a vision tower lent to a text model (ABI 38 group 36, ADR-0065) ---------------------

    /// **Pairs a vision tower model with a text model**, slot for slot of their workspaces: text
    /// seat `s` reads, in place, the image rows `encode_features` left in tower seat `s`. Both
    /// contexts name a sealed model and its workspace with `slot == 0`, two distinct models; a
    /// tower context whose model handle is null detaches. Refused before crossing by
    /// [`admit_attach_tower_request`]; refused `INVALID` by the backend, with no effect, for a
    /// second model that is not a tower, a first that takes no image rows, a width or type
    /// mismatch, a tower with fewer slots, or a text seat holding positions or a tower seat
    /// holding a region (`attach-busy`).
    fn attach_tower(&mut self, text: &SeatContextRepr, tower: &SeatContextRepr)
    -> PluginResult<()>;

    // ---- a voice: ids in, samples out (ABI 35 group 34) ---------------------------------------

    /// **Answers what the loaded voice is.** An answer that breaks
    /// [`crate::plugin::repr::VoiceInfoRepr::admit`] fences.
    fn get_voice(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<crate::plugin::repr::VoiceInfoRepr>;

    /// **Synthesises one request into `samples`**, answering the count written. Everything
    /// [`admit_synthesize_request`] refuses is `MalformedBuffer` before the plugin is reached; an
    /// answer of zero, above `samples.len()` or above `ids x max_frames_per_id x hop` fences.
    fn synthesize(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
        request: &crate::plugin::repr::SynthesisInput<'_>,
        samples: &mut [f32],
    ) -> PluginResult<u64>;

    /// **Synthesises several requests of one voice in one call** (ABI 43, group 40), answering
    /// one [`crate::plugin::repr::SynthesisAnswerRepr`] a row: `destinations[i]` receives request
    /// `i`'s samples, bit for bit what [`Self::synthesize`] writes for it alone. The host admits
    /// the call's shape and every row as it admits a single `synthesize`
    /// ([`admit_synthesize_rows_request`]) before the plugin is reached; what the backend refuses
    /// of a row afterwards is that row's status, and the others run. An answer that breaks
    /// [`crate::plugin::repr::SynthesisAnswerRepr::admit`] fences. Only under `speech-batch`.
    fn synthesize_rows(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
        requests: &[crate::plugin::repr::SynthesisInput<'_>],
        destinations: &mut [&mut [f32]],
    ) -> PluginResult<Vec<crate::plugin::repr::SynthesisAnswerRepr>>;

    // ---- greedy picks in place of logits rows (ADR-0063, ABI 32 group 33) ----------------------

    /// **[`Self::step_rows`] with a flag a step**: `picks[i]` is `0` for a step whose row goes to
    /// the next destination of `rows` and `1` for one whose greedy pick
    /// ([`crate::plugin::repr::GreedyPickRepr`]) goes to the next record of `answers`, both in
    /// step order; `presence` and the answer are [`Self::step_rows`]'s. Every seat moves and every
    /// row is bit for bit what [`Self::step_rows`] of the same steps moves and answers, and every
    /// pick is the scan of the row it stands for. Everything [`admit_step_greedy_request`] refuses
    /// is `MalformedBuffer` before the plugin is reached; an answer whose count or presence breaks
    /// [`Self::step_rows`]'s rule, or one of whose answered records breaks
    /// [`crate::plugin::repr::GreedyPickRepr::admit`], fences.
    #[allow(
        clippy::too_many_arguments,
        reason = "the word's own arguments, as the C table spells them"
    )]
    fn step_greedy(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        picks: &[u8],
        rows: &mut [&mut [f32]],
        answers: &mut [crate::plugin::repr::GreedyPickRepr],
        presence: &mut [u8],
    ) -> PluginResult<u64>;

    /// **[`Self::prefill_rows`] with a flag a chunk**: `picks[i]` is `1` only on a deciding chunk
    /// whose pick goes to the next record of `answers`; every other deciding chunk's row goes to
    /// the next destination of `rows`, both in chunk order. The answer is the number of deciding
    /// chunks. Every seat, row and chunk is bit for bit what [`Self::prefill_rows`] of the same
    /// chunks leaves and answers. Everything [`admit_prefill_greedy_request`] refuses is
    /// `MalformedBuffer` before the plugin is reached; an answer counting another number, or a
    /// record that breaks [`crate::plugin::repr::GreedyPickRepr::admit`], fences.
    fn prefill_greedy(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
        picks: &[u8],
        rows: &mut [&mut [f32]],
        answers: &mut [crate::plugin::repr::GreedyPickRepr],
    ) -> PluginResult<u64>;

    /// **[`Self::verify_rows`] with a flag a run** (ABI 33): `picks[i]` is `0` for a run whose rows
    /// go to the next destinations of `rows` and `1` for one whose greedy picks
    /// ([`crate::plugin::repr::GreedyPickRepr`], one per token) go to the next records of
    /// `answers`, both in run order then token order. The answer is the number of rows answered,
    /// rows and picks together. Every seat moves exactly as [`Self::verify_rows`] of the same runs
    /// moves it (verify-pending), every row is bit for bit the row [`Self::verify_rows`] answers
    /// and every pick is the scan of the row it stands for. Everything
    /// [`admit_verify_greedy_request`] refuses is `MalformedBuffer` before the plugin is reached;
    /// an answer counting another number, or a record that breaks
    /// [`crate::plugin::repr::GreedyPickRepr::admit`], fences.
    fn verify_greedy(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        runs: &[crate::plugin::repr::VerifyRunInput<'_>],
        picks: &[u8],
        rows: &mut [&mut [f32]],
        answers: &mut [crate::plugin::repr::GreedyPickRepr],
    ) -> PluginResult<u64>;

    // ---- sampled picks in place of logits rows (ABI 45 group 42) -------------------------------

    /// **[`Self::step_rows`] with a kind a step** (ABI 45): `kinds[i]` is `0` for a step whose row
    /// goes to the next destination of `rows`, `1` for one whose greedy pick goes to the next
    /// record of `greedy` and `2` for one whose sampled pick
    /// ([`crate::plugin::repr::SampledPickRepr::of_row`] under `params[i]`) goes to the next record
    /// of `sampled`, each in step order; `presence` and the answer are [`Self::step_rows`]'s. Every
    /// seat moves and every row is bit for bit what [`Self::step_rows`] of the same steps moves and
    /// answers. Everything [`admit_step_sampled_request`] refuses is `MalformedBuffer` before the
    /// plugin is reached; an answer whose count or presence breaks [`Self::step_rows`]'s rule, or
    /// one of whose answered records breaks its own `admit`, fences.
    #[allow(
        clippy::too_many_arguments,
        reason = "the word's own arguments, as the C table spells them"
    )]
    fn step_sampled(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        kinds: &[u8],
        params: &[crate::plugin::repr::SamplingParamsRepr],
        rows: &mut [&mut [f32]],
        greedy: &mut [crate::plugin::repr::GreedyPickRepr],
        sampled: &mut [crate::plugin::repr::SampledPickRepr],
        presence: &mut [u8],
    ) -> PluginResult<u64>;

    /// **[`Self::verify_rows`] with a kind a run** (ABI 45): `kinds[i]` is `0` for a run whose rows
    /// go to the next destinations of `rows`, `1` for one whose greedy picks go to the next records
    /// of `greedy` and `2` for one whose sampled picks (row `r` of the run drawn under
    /// `params[i].at_row(r)`) go to the next records of `sampled`, each in run order then token
    /// order. The answer is the number of rows answered, of every kind together. Every seat moves
    /// exactly as [`Self::verify_rows`] of the same runs moves it (verify-pending). Everything
    /// [`admit_verify_sampled_request`] refuses is `MalformedBuffer` before the plugin is reached;
    /// an answer counting another number, or a record that breaks its own `admit`, fences.
    #[allow(
        clippy::too_many_arguments,
        reason = "the word's own arguments, as the C table spells them"
    )]
    fn verify_sampled(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        runs: &[crate::plugin::repr::VerifyRunInput<'_>],
        kinds: &[u8],
        params: &[crate::plugin::repr::SamplingParamsRepr],
        rows: &mut [&mut [f32]],
        greedy: &mut [crate::plugin::repr::GreedyPickRepr],
        sampled: &mut [crate::plugin::repr::SampledPickRepr],
    ) -> PluginResult<u64>;

    // ---- speculative rejection sampling (ABI 46 group 42) --------------------------------------

    /// **[`Self::verify_sampled`] with speculative runs** (ABI 46): a run of kind `3` hands one
    /// proposal record for each of its tokens after the first (`proposals`, in run order) and
    /// answers one speculative record a row into `speculative`
    /// ([`crate::plugin::repr::SpeculativePickRepr::of_row`], row `r` before the last judging the
    /// run's token `r + 1`, the last row the plain draw). Everything
    /// [`admit_verify_speculative_request`] refuses is `MalformedBuffer` before the plugin is
    /// reached; an answer counting another number, or a record breaking its own `admit`, fences.
    #[allow(
        clippy::too_many_arguments,
        reason = "the word's own arguments, as the C table spells them"
    )]
    fn verify_speculative(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        runs: &[crate::plugin::repr::VerifyRunInput<'_>],
        kinds: &[u8],
        params: &[crate::plugin::repr::SamplingParamsRepr],
        proposals: &[crate::plugin::repr::DraftProposalRepr],
        rows: &mut [&mut [f32]],
        greedy: &mut [crate::plugin::repr::GreedyPickRepr],
        sampled: &mut [crate::plugin::repr::SampledPickRepr],
        speculative: &mut [crate::plugin::repr::SpeculativePickRepr],
    ) -> PluginResult<u64>;

    /// **[`Self::draft`] with a draw** (ABI 46): at most `proposals.len()` proposal records for
    /// the seat after `last_token`, record `i` drawn from its candidates under `params` moved to
    /// row `i`. Parameters and a count [`crate::plugin::repr::admit_draft_sampled`] refuses are
    /// `MalformedBuffer` before the plugin is reached; an answered record that is not its own draw
    /// fences.
    fn draft_sampled(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        last_token: u32,
        params: &crate::plugin::repr::SamplingParamsRepr,
        proposals: &mut [crate::plugin::repr::DraftProposalRepr],
    ) -> PluginResult<u64>;
}

/// The complete worker transport surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WorkerOwnerState {
    Clear,
    RetryablePreflight,
    UnknownAcquisition,
    FreeEnteredUncertain,
    Terminal,
}

pub trait WorkerTransport: BackendAdapter + TrustedModelTransport {
    fn worker_owner_state(&self) -> WorkerOwnerState;
    fn prepare_worker_exit(&mut self) -> PluginResult<WorkerOwnerState>;
}

/// The plugin in this process, called through its function table.
pub struct InProcessAdapter {
    /// The plugin's tables, and the admission they passed when they entered this adapter.
    ///
    /// The type carries the admission: see [`crate::plugin::api::AdmittedTables`]. Every read
    /// below goes through its `Deref`, which is shared-only, and there is no path in this file or
    /// any other that writes the field after construction.
    tables: crate::plugin::api::AdmittedTables,
    generation: u64,
    event_registry: EventRegistry,
    /// The registration's lifecycle, when this adapter came from one.
    ///
    /// `None` for the worker-side adapter: the worker hosts the plugin for a core that holds the
    /// lifecycle, and a second lifecycle in the worker would be a second opinion about draining.
    lifecycle: Option<crate::plugin::lifecycle::LifecycleHandle>,
    device_contexts: HandleMap<(u64, u64), DeviceContext>,
    model_loads: HandleMap<(u64, u64), ModelOwner>,
    load_workspaces: HandleMap<(u64, u64), WorkspaceHandle>,
    sealed_loads: HandleMap<(u64, u64), crate::plugin::repr::ModelHandle>,
    released_models: HandleSet<(u64, u64)>,
    models: HandleMap<(u64, u64), ModelOwner>,
    workspaces: HandleMap<(u64, u64), WorkspaceOwner>,
    closing_devices: HandleSet<(u64, u64)>,
    uncertain_begins: HandleSet<(u64, u64)>,
    uncertain_writes: HandleSet<(u64, u64)>,
    /// **Loads whose weight tiers can no longer be set** (ADR-0040): one written to, or one whose
    /// tiers were set already. A tier set after a write would change where bytes already placed
    /// belong, so it is refused before the backend is reached.
    tiers_closed: HandleSet<(u64, u64)>,
    /// **Loads whose disk directory can no longer be set** (ABI 66, group 46): one written to, or one whose directory was
    /// set already, as `tiers_closed`.
    directory_closed: HandleSet<(u64, u64)>,
    /// **The disk ceiling each load's accepted tiers set** (ADR-0040 §4), by load: what a model
    /// sealed from that load may report streaming. A load with no entry was given no disk tier,
    /// and its model may report none.
    disk_ceilings: HandleMap<(u64, u64), u64>,
    /// **Loads whose unit homes can no longer be set** (ABI 47), by load: one written to (`false`)
    /// or one whose homes were asked (`true` once the backend took them). A model sealed from a
    /// load with no `true` entry places nothing by unit.
    unit_homes: HandleMap<(u64, u64), bool>,
    /// **The load kind, by workspace** (ADR-0045): every workspace `begin_graph_load` minted, with
    /// the host's own copy of the load it was admitted under. A decoder word on one of these, and
    /// `run_graph` on any other, is refused before the backend is reached.
    graph_workspaces: HandleMap<(u64, u64), crate::plugin::graph::GraphLoadRecord>,
    /// Every model sealed from a graph load: `attach_workspace` on one is refused.
    graph_models: HandleSet<(u64, u64)>,
    seal_reservations: HandleMap<(u64, u64), SealReservation>,
    post_callback_fenced: bool,
    /// **Whether a proven one-device `DEVICE_LOST` fences that device alone** (TF-P02-121): set
    /// only by [`Self::registered`], the adapter a core hosts. The worker-side adapter
    /// ([`Self::new`]) keeps the old rule, and its bridge client reads every `DEVICE_LOST` as a
    /// lost worker anyway.
    contains_device_loss: bool,
    /// **The devices a step word proved lost** (TF-P02-121), by handle key: every later word naming
    /// one, a model or workspace on it, or a handle it owns is answered
    /// [`PluginRefusal::DeviceFenced`] before the backend is reached, cleanup words included, so
    /// what the device holds stays charged to it (ADR-0032). Only grows.
    lost_devices: HandleSet<(u64, u64)>,
    /// **Loads that asked to run on more than one device** (`span_model`, `span_tensor`,
    /// `join_tensor_group`, whatever the backend answered): a model sealed from one never has a
    /// `DEVICE_LOST` narrowed to one device. Only grows.
    spanning_loads: HandleSet<(u64, u64)>,
    /// **Models whose words reach more than one device another way**: a target with a drafter
    /// attached on another device (or one that itself spans), and that drafter. Only grows.
    multi_device_models: HandleSet<(u64, u64)>,
    /// **The rows one verify call of a model takes** (ABI 84), as its `verify_call_rows` answered through this adapter,
    /// read by [`crate::plugin::repr::verify_call_rows_of`]: every verify word and `commit_verified` naming the model
    /// is held to it before it crosses. A model never asked takes the default,
    /// [`crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS`].
    verify_call_rows: HandleMap<(u64, u64), u64>,
    /// **What each speech model is** (ABI 87), as its `get_speech_patches` answered through this adapter: every seat word
    /// of group 51 naming the model is held to it before it crosses. A model never asked refuses them.
    speech_patches: HandleMap<(u64, u64), crate::plugin::repr::SpeechPatchesInfoRepr>,
    /// **Tickets accepted and not yet collected** (ADR-0064), by `(executable raw, generation,
    /// ticket)`: what each was accepted for, so a collect is held to it and a seat with a live
    /// ticket refuses every word that would change it. Bounded per executable by
    /// [`crate::plugin::repr::ModelArtifactLoadCapabilityRepr::MAX_IN_FLIGHT_LIMIT`].
    async_tickets: HandleMap<(u64, u64, u64), AsyncTicket>,
    /// **Graph calls in flight** (ABI 67), by `(workspace raw, generation, ticket)`: what each was admitted for, so a
    /// collect is held to it and the load's other words wait for it. At most
    /// [`crate::plugin::graph::GRAPH_MAX_IN_FLIGHT`] on the adapter.
    graph_tickets: HandleMap<(u64, u64, u64), GraphTicket>,
    /// **The asynchronous transfers** (ABI 54): registered regions and moves in flight.
    transfers: Transfers,
    /// **The tower each text model reads image rows from** (ABI 38, `attach_tower`), by text
    /// model key: recorded after the backend answered `OK`, cleared by a detach and by the release
    /// of either model. An `OK` that names as the text model one this table holds as a tower, or
    /// as the tower one it holds as a text model, contradicts what the backend answered before (a
    /// tower takes no image rows, a text model is no tower) and fences.
    tower_pairings: HandleMap<(u64, u64), (u64, u64)>,
    /// **What is left of a record that was reclaimed** (ADR-0013 amendment of 2026-11-04): the owner of a load, workspace or model whose family was
    /// fully released and made room for a new load, so its word answered after that is `ALREADY_RELEASED`, not the refusal of a handle never seen.
    /// At most [`RECLAIMED_MEMORY`] keys, the oldest forgotten first (a handle forgotten answers as a handle never seen). A backend never reissues
    /// a handle, and a begin that answers a key held here is refused as a duplicate.
    reclaimed: HandleMap<(u64, u64, u64), Reclaimed>,
    reclaimed_order: std::collections::VecDeque<(u64, u64, u64)>,
    local_phase: LifecyclePhase,
    probe_owner: Option<ProbeOwner>,
}

/// A reclaimed record's owner: enough to tell the caller it once held the handle, and nobody else.
#[derive(Clone, Copy)]
struct Reclaimed {
    source: RetainedModelSourceAffiliation,
    security: SecurityEnvelope,
    device_incarnation: u64,
    /// The record was a load that was aborted: its abort replays `Ok`, as it did while the record lived.
    aborted: bool,
}

/// **What a graph call in flight was admitted for** (ABI 67): the host's own copy of the load, the seat context, the
/// seats it holds, and each request's input shapes (no bytes) and output capacities, so the answer is held to them.
#[derive(Clone, Debug)]
struct GraphTicket {
    record: crate::plugin::graph::GraphLoadRecord,
    seat: SeatContextRepr,
    slots: std::ops::Range<u32>,
    inputs: Vec<Vec<crate::plugin::graph::GraphTensor<'static>>>,
    capacities: Vec<Vec<u64>>,
    output_types: Vec<Vec<(u32, u32)>>,
}

/// What an accepted ticket is for (ADR-0064).
#[derive(Clone, Debug)]
struct AsyncTicket {
    kind: AsyncTicketKind,
    /// The seat context the word was enqueued under: the workspace its slots belong to, and the
    /// scope a lost device is judged by at collect.
    seat: SeatContextRepr,
    /// The slots the word moves, each held `BUSY` until the ticket is collected.
    slots: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AsyncTicketKind {
    /// A `step_rows` of this many steps.
    Steps(usize),
    /// An `encode_features`.
    Encode,
    /// An `enqueue_step_greedy` of this many steps (ABI 44).
    Chained(usize),
    /// An `enqueue_step_picks` of this many greedy and this many sampled steps (ABI 70): a chained ticket to the per-seat
    /// rule, collected by its own word.
    Picks(usize, usize),
}

struct ProbeOwner {
    backend: BackendHandle,
    list: Option<ProbeList>,
    free: extern "C" fn(BackendHandle, DeviceListRepr) -> crate::plugin::status::Status,
    permit: Option<ProbeOwnerPermit>,
    state: WorkerOwnerState,
}

#[derive(Clone, Copy)]
struct ProbeList {
    pointer: usize,
    length: usize,
}

impl ProbeList {
    fn from_repr(list: DeviceListRepr) -> Self {
        Self {
            pointer: list.devices.ptr as usize,
            length: list.devices.len,
        }
    }

    fn repr(self) -> DeviceListRepr {
        DeviceListRepr {
            devices: SliceRepr {
                ptr: self.pointer as *const DeviceEntryRepr,
                len: self.length,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RetainedModelSourceAffiliation {
    endpoint: u64,
    parent: u64,
    row: u64,
    row_incarnation: u64,
    transport: u64,
}

impl RetainedModelSourceAffiliation {
    fn of(context: &crate::plugin::repr::SourceOperationContext) -> Self {
        Self {
            endpoint: context.endpoint_id,
            parent: context.parent_incarnation,
            row: context.row_id,
            row_incarnation: context.row_incarnation,
            transport: context.transport_incarnation,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ModelOwner {
    source: RetainedModelSourceAffiliation,
    device: (u64, u64),
    physical_device: u64,
    security: SecurityEnvelope,
}
struct SealReservation {
    owner: ModelOwner,
    outcome: SealReservationOutcome,
}

enum SealReservationOutcome {
    Refused(PluginRefusal),
    MalformedSuccess,
}

impl SealReservation {
    fn uncertain(&self) -> bool {
        match &self.outcome {
            SealReservationOutcome::Refused(error) => uncertain_backend_outcome(error),
            SealReservationOutcome::MalformedSuccess => true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WorkspaceOwner {
    source: RetainedModelSourceAffiliation,
    model: (u64, u64),
    device: (u64, u64),
    security: SecurityEnvelope,
    released: bool,
    aborted: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeviceContext {
    physical_device: u64,
    security: SecurityEnvelope,
    /// The predicates the device's `get_capabilities` last answered through this adapter, none before it was asked:
    /// what a sampled word's records are held to (ABI 71's `sampled-soft-cap`). Both blob words (ABI 87).
    predicates: u128,
}
pub(crate) const MAX_PROBE_ENTRIES: usize = 64;
const MAX_HOST_DEVICE_RECORDS: usize = 64;
/// The most records of each kind the adapter holds, live or released and not yet reclaimed. A full table makes room by reclaiming the oldest
/// fully released family of loads (see [`InProcessAdapter::make_room`]); only 64 families that are not fully released refuse the next load.
const MAX_HOST_MODEL_RECORDS: usize = 64;
/// How many reclaimed handles the adapter remembers well enough to answer `ALREADY_RELEASED`.
const RECLAIMED_MEMORY: usize = 1024;
/// The kinds of handle a reclaimed key is of (a load, a workspace and a model may carry one raw number).
const KIND_LOAD: u64 = 0;
const KIND_WORKSPACE: u64 = 1;
const KIND_MODEL: u64 = 2;

fn uncertain_backend_outcome(error: &PluginRefusal) -> bool {
    matches!(
        error,
        PluginRefusal::PluginPanicked { .. }
            | PluginRefusal::MissingOutput { .. }
            | PluginRefusal::UnknownStatus { .. }
            | PluginRefusal::BridgeProtocol { .. }
            | PluginRefusal::PluginRefused {
                status: crate::plugin::status::Status::PANIC
                    | crate::plugin::status::Status::DEVICE_LOST,
                ..
            }
    )
}

impl fmt::Debug for InProcessAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("InProcessAdapter")
            .field("generation", &self.generation)
            .finish()
    }
}

impl InProcessAdapter {
    /// Wraps a table that has already been through the registry.
    ///
    /// It takes the generation rather than inventing one: the registry issues generations, and an
    /// adapter that made up its own would let a restarted worker reuse a fenced one.
    pub fn new(tables: PluginTables, generation: u64) -> PluginResult<Self> {
        Ok(Self {
            tables: crate::plugin::api::AdmittedTables::admit(tables)?,
            generation,
            event_registry: EventRegistry::new(generation),
            lifecycle: None,
            device_contexts: HandleMap::default(),
            model_loads: HandleMap::default(),
            load_workspaces: HandleMap::default(),
            sealed_loads: HandleMap::default(),
            released_models: HandleSet::default(),
            models: HandleMap::default(),
            workspaces: HandleMap::default(),
            closing_devices: HandleSet::default(),
            uncertain_begins: HandleSet::default(),
            uncertain_writes: HandleSet::default(),
            tiers_closed: HandleSet::default(),
            directory_closed: HandleSet::default(),
            disk_ceilings: HandleMap::default(),
            unit_homes: HandleMap::default(),
            graph_workspaces: HandleMap::default(),
            graph_models: HandleSet::default(),
            seal_reservations: HandleMap::default(),
            post_callback_fenced: false,
            contains_device_loss: false,
            lost_devices: HandleSet::default(),
            spanning_loads: HandleSet::default(),
            multi_device_models: HandleSet::default(),
            verify_call_rows: HandleMap::default(),
            speech_patches: HandleMap::default(),
            async_tickets: HandleMap::default(),
            graph_tickets: HandleMap::default(),
            transfers: Transfers::default(),
            tower_pairings: HandleMap::default(),
            reclaimed: HandleMap::default(),
            reclaimed_order: std::collections::VecDeque::new(),
            local_phase: LifecyclePhase::Active,
            probe_owner: None,
        })
    }

    /// The adapter of a registered plugin, carrying that registration's lifecycle.
    ///
    /// Built by [`crate::plugin::registry::RegisteredPlugin::host`], which is the path a core takes.
    pub fn registered(
        tables: PluginTables,
        generation: u64,
        lifecycle: crate::plugin::lifecycle::LifecycleHandle,
    ) -> PluginResult<Self> {
        Ok(Self {
            tables: crate::plugin::api::AdmittedTables::admit(tables)?,
            generation,
            event_registry: EventRegistry::new(generation),
            lifecycle: Some(lifecycle),
            device_contexts: HandleMap::default(),
            model_loads: HandleMap::default(),
            load_workspaces: HandleMap::default(),
            sealed_loads: HandleMap::default(),
            released_models: HandleSet::default(),
            models: HandleMap::default(),
            workspaces: HandleMap::default(),
            closing_devices: HandleSet::default(),
            uncertain_begins: HandleSet::default(),
            uncertain_writes: HandleSet::default(),
            tiers_closed: HandleSet::default(),
            directory_closed: HandleSet::default(),
            disk_ceilings: HandleMap::default(),
            unit_homes: HandleMap::default(),
            graph_workspaces: HandleMap::default(),
            graph_models: HandleSet::default(),
            seal_reservations: HandleMap::default(),
            post_callback_fenced: false,
            contains_device_loss: true,
            lost_devices: HandleSet::default(),
            spanning_loads: HandleSet::default(),
            multi_device_models: HandleSet::default(),
            verify_call_rows: HandleMap::default(),
            speech_patches: HandleMap::default(),
            async_tickets: HandleMap::default(),
            graph_tickets: HandleMap::default(),
            transfers: Transfers::default(),
            tower_pairings: HandleMap::default(),
            reclaimed: HandleMap::default(),
            reclaimed_order: std::collections::VecDeque::new(),
            local_phase: LifecyclePhase::Active,
            probe_owner: None,
        })
    }

    #[must_use]
    pub const fn tables(&self) -> &PluginTables {
        self.tables.get()
    }

    /// [`Self::require`], for the tests that witness what a hosted call refuses and in what order.
    #[cfg(test)]
    pub(crate) fn test_require(&self, function: GroupFunction) -> PluginResult<()> {
        self.require(function)
    }

    #[cfg(test)]
    pub(crate) fn test_register_cleanup_handles(
        &mut self,
        events: &[EventHandle],
    ) -> PluginResult<()> {
        self.event_registry.test_register_cleanup_handles(events)
    }

    /// The function pointer for a call, or the refusal that says the capability did not name it.
    /// The memory table, or the refusal that says the group is not offered.
    fn memory(&self) -> PluginResult<&crate::plugin::api::MemoryApi> {
        self.tables
            .memory
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::Memory,
                capability: "memory-and-copy and memory-caps",
            })
    }

    /// The two questions every call asks before it reaches a function pointer: did the capability
    /// declare this function, and does the backend's phase still serve a call of this kind.
    ///
    /// Both are here rather than at the call sites. The capability half always was; the phase half
    /// used to be a `self.admit_work()?` line that ten of twenty-four adapter methods happened to
    /// carry, which is why a draining backend went on compiling regions, prefetching blocks and
    /// opening stores. The answer now comes from [`GroupFunction::draining_admission`], so a method
    /// that omits it does not exist: omitting the check means omitting the capability check too,
    /// and then the function pointer is never looked up.
    ///
    /// Order matters and is deliberate: a capability that never declared the function is refused as
    /// that, not as a phase refusal, in every phase.
    fn require(&self, function: GroupFunction) -> PluginResult<()> {
        // The admission is [`crate::plugin::api::AdmittedTables`]'s, taken once where the table
        // entered this adapter and carried by its type ever since; the lookup below is this call's.
        // The two used to be one line and were paid three times over on every call — `admit`, then
        // `require`, which admits and then calls `present`, which admits again — of a `Copy` value
        // this adapter owns privately and nothing can reach to change.
        self.tables.require(function)?;
        // One classification a call, not three: this arm, the local phase below, and
        // `LifecycleHandle::admit_draining` all ask the same question of the same function.
        let admission = function.draining_admission();
        if self.post_callback_fenced && admission != DrainingAdmission::Drain {
            return Err(PluginRefusal::WorkerLost {
                incarnation: self.generation,
            });
        }
        match &self.lifecycle {
            Some(lifecycle) => lifecycle.admit_draining(admission),
            None if self.local_phase.admits(admission) => Ok(()),
            None => Err(PluginRefusal::NotAcceptingWork {
                phase: self.local_phase,
            }),
        }
    }

    fn require_cleanup(&self, function: GroupFunction) -> PluginResult<()> {
        self.require(function)?;
        if self.post_callback_fenced {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(())
    }

    /// The group-15 table, or the refusal that says the group is not offered.
    fn model_execution_state_table(
        &self,
    ) -> PluginResult<&crate::plugin::api::ModelExecutionStateApi> {
        self.tables
            .model_execution_state
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::ModelExecutionState,
                capability: "model-artifact-load and model-execution-state",
            })
    }

    fn model_step_rows_table(&self) -> PluginResult<&crate::plugin::api::ModelStepRowsApi> {
        self.tables
            .model_step_rows
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::ModelStepRows,
                capability: "model-artifact-load and model-execution-state and model-step-rows",
            })
    }

    fn tensor_graph_async_table(&self) -> PluginResult<&crate::plugin::api::TensorGraphAsyncApi> {
        self.tables
            .tensor_graph_async
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::TensorGraphAsync,
                capability: "model-artifact-load, tensor-graph and tensor-graph-async",
            })
    }

    /// **A live graph ticket of the seat's workspace** (ABI 67), or `INVALID` for an unknown or collected one.
    fn live_graph_ticket(
        &self,
        seat: &SeatContextRepr,
        ticket: u64,
        function: GroupFunction,
    ) -> PluginResult<GraphTicket> {
        self.graph_tickets
            .get(&(seat.workspace.0.raw, seat.workspace.0.generation, ticket))
            .filter(|live| {
                live.seat.model == seat.model
                    && live.seat.security == seat.security
                    && live.seat.device_incarnation == seat.device_incarnation
                    && live.slots.start == seat.slot
            })
            .cloned()
            .ok_or(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::INVALID,
            })
    }

    /// **Retires a graph ticket whose collect was refused** (ABI 67), as [`Self::retire_collected`] does a step's: a
    /// refusal of the call (its failure, a lost device) ends it; an `INVALID` answer to the collect's own arguments ends
    /// it only where the backend's poll no longer knows the ticket, so a ticket the backend still holds stays collectable.
    fn retire_collected_graph(
        &mut self,
        seat: &SeatContextRepr,
        ticket: u64,
        error: &PluginRefusal,
    ) {
        let key = (seat.workspace.0.raw, seat.workspace.0.generation, ticket);
        let argument_refusal = matches!(
            error,
            PluginRefusal::PluginRefused {
                status: crate::plugin::status::Status::INVALID,
                ..
            }
        );
        let still_held = argument_refusal
            && self
                .tensor_graph_async_table()
                .ok()
                .and_then(|table| table.poll_graph)
                .is_some_and(|poll| {
                    ffi::call_out_unwitnessed(
                        GroupFunction::PollGraph,
                        crate::plugin::repr::StepStateRepr::UNWRITTEN,
                        |out| poll(seat, ticket, out),
                    )
                    .is_ok_and(|state| state.admit().is_ok())
                });
        if !still_held {
            self.graph_tickets.remove(&key);
        }
    }

    /// **Whether a graph call of `workspace` is in flight** (ABI 67): its load's other words wait for the collect.
    fn graph_call_in_flight(&self, workspace: (u64, u64)) -> bool {
        self.graph_tickets
            .keys()
            .any(|key| (key.0, key.1) == workspace)
    }

    fn tensor_graph_table(&self) -> PluginResult<&crate::plugin::api::TensorGraphApi> {
        self.tables
            .tensor_graph
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::TensorGraph,
                capability: "model-artifact-load and tensor-graph",
            })
    }

    fn model_encode_table(&self) -> PluginResult<&crate::plugin::api::ModelEncodeApi> {
        self.tables
            .model_encode
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::ModelEncode,
                capability: "model-artifact-load and model-execution-state and model-encode",
            })
    }

    fn speculative_verify_table(&self) -> PluginResult<&crate::plugin::api::SpeculativeVerifyApi> {
        self.tables
            .speculative_verify
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::SpeculativeVerify,
                capability: "model-artifact-load and model-execution-state and speculative-verify",
            })
    }

    fn batched_prefill_table(&self) -> PluginResult<&crate::plugin::api::BatchedPrefillApi> {
        self.tables
            .batched_prefill
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::BatchedPrefill,
                capability: "model-artifact-load and model-execution-state and batched-prefill",
            })
    }

    fn prompt_chunk_run_table(&self) -> PluginResult<&crate::plugin::api::PromptChunkRunApi> {
        self.tables
            .prompt_chunk_run
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::PromptChunkRun,
                capability: "model-artifact-load and model-execution-state and batched-prefill and prompt-chunk-run",
            })
    }

    /// **A chunk run's count against its answer** (ABI 72): on `OK` the crossing's check already held it to the run; on a
    /// refusal the count the backend wrote is at most the run's, and a count past it is a backend that broke the word's
    /// bound, which fences. The answer itself is returned as it came.
    /// **A run's count after its answer** (ABI 72): a refusal's count must be short of the run (an `OK` answer's was held to
    /// the run by the answer check). A count that breaks that fences, and on every fenced or malformed answer the count is
    /// zero: nothing of the run is the host's to commit. Only a plugin's own refusal (its status, `PARTIAL` included)
    /// carries a count past it.
    fn settle_chunk_run_count(
        &mut self,
        chunks: usize,
        completed: &mut u64,
        answer: PluginResult<u64>,
    ) -> PluginResult<u64> {
        let Err(refusal) = answer else {
            return answer;
        };
        if crate::plugin::repr::admit_chunk_run_answer(chunks as u64, *completed, false).is_none() {
            *completed = 0;
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::PrefillChunkRun,
            });
        }
        if self.terminally_fenced()
            || !matches!(
                refusal,
                PluginRefusal::PluginRefused {
                    function: GroupFunction::PrefillChunkRun,
                    ..
                }
            )
        {
            *completed = 0;
        }
        Err(refusal)
    }

    fn speech_window_table(&self) -> PluginResult<&crate::plugin::api::SpeechWindowApi> {
        self.tables
            .speech_window
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::SpeechWindow,
                capability: "model-artifact-load and model-execution-state and speech-window",
            })
    }

    /// **The ticket this call names, or `INVALID`** (ADR-0064): unknown, already collected, or
    /// never accepted, all before the backend is reached.
    fn live_ticket(
        &self,
        executable: ExecutableHandle,
        ticket: u64,
        function: GroupFunction,
    ) -> PluginResult<AsyncTicket> {
        self.async_tickets
            .get(&(executable.0.raw, executable.0.generation, ticket))
            .cloned()
            .ok_or(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::INVALID,
            })
    }

    /// **A new ticket is `INVALID` when it is live** and `BUSY` past the most any executable may
    /// keep, both before the backend is reached.
    fn admit_new_ticket(
        &self,
        executable: ExecutableHandle,
        ticket: u64,
        function: GroupFunction,
    ) -> PluginResult<()> {
        let key = (executable.0.raw, executable.0.generation, ticket);
        if self.async_tickets.contains_key(&key) {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::INVALID,
            });
        }
        let live_here = self
            .async_tickets
            .keys()
            .filter(|(raw, generation, _)| (*raw, *generation) == (key.0, key.1))
            .count();
        if live_here
            >= crate::plugin::repr::ModelArtifactLoadCapabilityRepr::MAX_IN_FLIGHT_LIMIT as usize
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        Ok(())
    }

    /// **Forgets a ticket a collect refused unless the backend still holds it** (ADR-0064): a
    /// failed ticket is retired by the collect that reports it, and an argument refusal
    /// (`INVALID`, no effect) leaves it live. When the answer is `INVALID` the backend is asked,
    /// and a poll it refuses says the ticket is gone.
    fn retire_collected(
        &mut self,
        executable: ExecutableHandle,
        ticket: u64,
        error: &PluginRefusal,
    ) {
        let key = (executable.0.raw, executable.0.generation, ticket);
        let argument_refusal = matches!(
            error,
            PluginRefusal::PluginRefused {
                status: crate::plugin::status::Status::INVALID,
                ..
            }
        );
        if argument_refusal {
            let still_held = self
                .tables
                .async_step
                .as_ref()
                .ok()
                .and_then(|wrapper| wrapper)
                .and_then(|table| table.poll_step)
                .is_some_and(|poll| {
                    ffi::call_out_unwitnessed(
                        GroupFunction::PollStep,
                        crate::plugin::repr::StepStateRepr::UNWRITTEN,
                        |out| poll(executable, ticket, out),
                    )
                    .is_ok()
                });
            if still_held {
                return;
            }
        }
        self.async_tickets.remove(&key);
    }

    fn tower_attachment_table(&self) -> PluginResult<&crate::plugin::api::TowerAttachmentApi> {
        self.tables
            .tower_attachment
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::TowerAttachment,
                capability: "model-artifact-load and model-execution-state and speech-window and tower-attachment",
            })
    }

    /// **The tower a text model reads image rows from**, as the adapter recorded it after the
    /// backend's last `OK` to `attach_tower` (ABI 38); `None` when none is attached.
    #[must_use]
    pub fn attached_tower(&self, text: ModelHandle) -> Option<(u64, u64)> {
        self.tower_pairings
            .get(&(text.0.raw, text.0.generation))
            .copied()
    }

    fn async_step_table(&self) -> PluginResult<&crate::plugin::api::AsyncStepApi> {
        self.tables
            .async_step
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::AsyncStep,
                capability: "model-artifact-load and model-execution-state and async-step",
            })
    }

    fn chained_greedy_table(&self) -> PluginResult<&crate::plugin::api::ChainedGreedyApi> {
        self.tables
            .chained_greedy
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::ChainedGreedy,
                capability: "model-artifact-load, model-execution-state, async-step, greedy-rows and chained-greedy",
            })
    }

    /// **The live tickets of `workspace`'s `slot`, as (chained, other)** (ABI 44).
    fn live_tickets_of_slot(&self, workspace: WorkspaceHandle, slot: u32) -> (usize, usize) {
        let mut chained = 0;
        let mut other = 0;
        for ticket in self.async_tickets.values() {
            if ticket.seat.workspace == workspace && ticket.slots.contains(&slot) {
                if matches!(
                    ticket.kind,
                    AsyncTicketKind::Chained(_) | AsyncTicketKind::Picks(..)
                ) {
                    chained += 1;
                } else {
                    other += 1;
                }
            }
        }
        (chained, other)
    }

    /// **`BUSY` when a slot of `workspace` has a live ticket** (ADR-0064): a seat's state changes
    /// only at completion, and its next word is accepted only after `collect_step` returned.
    /// Observation words are never asked.
    /// **[`Self::refuse_live_slots`] for step tickets alone**: the context slot of a batched word, which names the
    /// workspace and not a seat a move could hold.
    fn refuse_live_steps(
        &self,
        workspace: WorkspaceHandle,
        slots: impl IntoIterator<Item = u32>,
        function: GroupFunction,
    ) -> PluginResult<()> {
        for slot in slots {
            let busy = self
                .async_tickets
                .values()
                .any(|ticket| ticket.seat.workspace == workspace && ticket.slots.contains(&slot));
            if busy {
                return Err(PluginRefusal::PluginRefused {
                    function,
                    status: crate::plugin::status::Status::BUSY,
                });
            }
        }
        Ok(())
    }

    fn refuse_live_slots(
        &self,
        workspace: WorkspaceHandle,
        slots: impl IntoIterator<Item = u32>,
        function: GroupFunction,
    ) -> PluginResult<()> {
        if self.async_tickets.is_empty() && self.transfers.tickets.is_empty() {
            return Ok(());
        }
        for slot in slots {
            // a seat a step ticket holds, or one a move in flight holds pending (ABI 54)
            let busy =
                self.async_tickets.values().any(|ticket| {
                    ticket.seat.workspace == workspace && ticket.slots.contains(&slot)
                }) || self.transfers.holds_seat(workspace, slot);
            if busy {
                return Err(PluginRefusal::PluginRefused {
                    function,
                    status: crate::plugin::status::Status::BUSY,
                });
            }
        }
        Ok(())
    }

    fn speech_synthesis_table(&self) -> PluginResult<&crate::plugin::api::SpeechSynthesisApi> {
        self.tables
            .speech_synthesis
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::SpeechSynthesis,
                capability: "model-artifact-load and speech-synthesis",
            })
    }

    fn speech_batch_table(&self) -> PluginResult<&crate::plugin::api::SpeechBatchApi> {
        self.tables
            .speech_batch
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::SpeechBatch,
                capability: "model-artifact-load, speech-synthesis and speech-batch",
            })
    }

    fn greedy_rows_table(&self) -> PluginResult<&crate::plugin::api::GreedyRowsApi> {
        self.tables
            .greedy_rows
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::GreedyRows,
                capability: "model-artifact-load and model-execution-state and greedy-rows",
            })
    }

    fn sampled_rows_table(&self) -> PluginResult<&crate::plugin::api::SampledRowsApi> {
        self.tables
            .sampled_rows
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::SampledRows,
                capability: "model-artifact-load, model-execution-state, greedy-rows, greedy-verify and sampled-rows",
            })
    }

    fn shared_graph_weights_table(
        &self,
    ) -> PluginResult<&crate::plugin::api::SharedGraphWeightsApi> {
        self.tables
            .shared_graph_weights
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::SharedGraphWeights,
                capability: "tensor-graph and shared-graph-weights",
            })
    }

    fn device_span_table(&self) -> PluginResult<&crate::plugin::api::DeviceSpanApi> {
        self.tables
            .device_span
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::DeviceSpan,
                capability: "model-artifact-load and model-execution-state and device-span",
            })
    }

    fn compute_precision_table(&self) -> PluginResult<&crate::plugin::api::ComputePrecisionApi> {
        self.tables
            .compute_precision
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::ComputePrecision,
                capability: "model-artifact-load and model-execution-state and compute-precision",
            })
    }

    fn tensor_span_table(&self) -> PluginResult<&crate::plugin::api::TensorSpanApi> {
        self.tables
            .tensor_span
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::TensorSpan,
                capability: "model-artifact-load and model-execution-state and device-span and \
                             tensor-span",
            })
    }

    /// The group-28 table, or the refusal that says the group is not offered (ADR-0052).
    fn cache_sharing_table(&self) -> PluginResult<&crate::plugin::api::CacheSharingApi> {
        self.tables
            .cache_sharing
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::CacheSharing,
                capability: "model-artifact-load and model-execution-state and cache-sharing",
            })
    }

    /// The group-29 table, or the refusal that says the group is not offered (ADR-0053).
    fn recurrent_snapshots_table(
        &self,
    ) -> PluginResult<&crate::plugin::api::RecurrentSnapshotsApi> {
        self.tables
            .recurrent_snapshots
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::RecurrentSnapshots,
                capability: "model-artifact-load and model-execution-state and cache-sharing and \
                             recurrent-snapshots",
            })
    }

    /// The group-38 table, or the refusal that says the group is not offered (ADR-0067).
    fn seat_lifecycle_table(&self) -> PluginResult<&crate::plugin::api::SeatLifecycleApi> {
        self.tables
            .seat_lifecycle
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::SeatLifecycle,
                capability: "model-artifact-load and model-execution-state and seat-lifecycle",
            })
    }

    /// **The preamble of the two seat-lifecycle words that name no seat yet** (`acquire_seat`,
    /// `get_seat_supply`): the word is offered, the context is well formed with `slot == 0` and the
    /// workspace is the caller's. No live-slot check: no seat is named.
    fn admit_workspace_call(
        &self,
        workspace: &SeatContextRepr,
        function: GroupFunction,
    ) -> PluginResult<()> {
        self.require(function)?;
        workspace.admit(function)?;
        if workspace.slot != 0 {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.admit_seat_owner(
            workspace.model,
            workspace.workspace,
            workspace.security,
            workspace.device_incarnation,
            function,
        )
    }

    /// The group-30 table, or the refusal that says the group is not offered (ADR-0054).
    fn prefix_transfer_table(&self) -> PluginResult<&crate::plugin::api::PrefixTransferApi> {
        self.tables
            .prefix_transfer
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::PrefixTransfer,
                capability: "model-artifact-load and model-execution-state and cache-sharing and \
                             prefix-transfer",
            })
    }

    /// **The preamble of a group 30 word** (ADR-0054): the phase, the word's own admission with its
    /// window, and ownership of the workspace under the share's envelope — group 28's order.
    fn admit_transfer_call(
        &self,
        transfer: &crate::plugin::repr::PrefixTransferRepr,
        window: usize,
        function: GroupFunction,
    ) -> PluginResult<()> {
        self.require(function)?;
        transfer.admit_window(function, window)?;
        self.admit_seat_owner(
            transfer.share.model,
            transfer.share.workspace,
            transfer.share.security,
            transfer.share.device_incarnation,
            function,
        )
    }

    /// **A group 44 seat move** (ABI 54): the word's whole-image admission, ownership, no ticket on the seat, then the
    /// enqueue's own admission; the seat is export- or import-pending until collect.
    fn enqueue_seat_move(
        &mut self,
        image: &crate::plugin::repr::SeatImageRepr,
        segments: &[crate::plugin::repr::TransferSegmentRepr],
        ticket: u64,
        function: GroupFunction,
    ) -> PluginResult<()> {
        self.require(function)?;
        image.admit(function)?;
        let seat = image.seat;
        self.admit_seat_owner(
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
            function,
        )?;
        let import = function == GroupFunction::EnqueueImportSeat;
        // an import window may ride beside its own chain's windows in flight (ABI 60): those are asked of the enqueue's
        // admission below; a step ticket on the seat refuses it here
        if import {
            self.refuse_live_steps(seat.workspace, [seat.slot], function)?;
        } else {
            self.refuse_live_slots(seat.workspace, [seat.slot], function)?;
        }
        let workspace = SeatContextRepr { slot: 0, ..seat };
        self.admit_transfer_enqueue(
            &workspace,
            (image.offset, image.image_bytes, import.then_some(seat.slot)),
            segments,
            ticket,
            function,
        )?;
        let table = self.prefix_transfer_async_table()?;
        let enqueue = if import {
            table.enqueue_import_seat
        } else {
            table.enqueue_export_seat
        }
        .ok_or(PluginRefusal::MissingOutput { function })?;
        let slice = SliceRepr::of(segments);
        match ffi::call(function, || enqueue(image, slice, ticket)) {
            Ok(()) => {
                // an import lands where its range ends at its last window's collect, every earlier window with none
                let completes = image
                    .offset
                    .checked_add(segments.iter().map(|segment| segment.length).sum())
                    == Some(image.image_bytes);
                let (kind, positions) = if import {
                    (
                        crate::plugin::repr::TRANSFER_KIND_IMPORT,
                        if completes {
                            image.end().unwrap_or(0)
                        } else {
                            0
                        },
                    )
                } else {
                    (crate::plugin::repr::TRANSFER_KIND_EXPORT, 0)
                };
                self.note_transfer(
                    &workspace,
                    ticket,
                    TransferTicket::of(
                        kind,
                        image.image_bytes,
                        &workspace,
                        Some(seat.slot),
                        None,
                        positions,
                        segments,
                    )
                    .at(image.offset)
                    .of_seat_image(),
                );
                Ok(())
            }
            Err(error) => Err(self.fenced_if_uncertain(error)),
        }
    }

    /// **Gives back every region the backend lent the model `seat` names, before its last workspace is released**
    /// (ABI 76; the review's Mediums of 5d2f17f65). A model another workspace still serves keeps its regions. Otherwise
    /// the release is refused `BUSY`, with no effect, while a move of the model is in flight (the backend's release
    /// refuses then, so nothing may be given back before it) or a reader or a writer still holds a lent region (once the
    /// workspace is gone nothing could give that region back, and its memory would stay mapped for the process). Then
    /// every lent region is given back; a give-back the backend refuses refuses the release with its status.
    fn give_back_lent_regions(
        &mut self,
        workspace: WorkspaceHandle,
        seat: SeatContextRepr,
    ) -> PluginResult<()> {
        let function = GroupFunction::ReleaseWorkspace;
        let model = (seat.model.0.raw, seat.model.0.generation);
        let others = self.workspaces.iter().any(|(key, owner)| {
            owner.model == model
                && !owner.released
                && *key != (workspace.0.raw, workspace.0.generation)
        });
        let lent: Vec<u64> = self
            .transfers
            .regions
            .iter()
            .filter(|(key, held)| (key.0, key.1) == model && held.backend_memory())
            .map(|(key, _)| key.2)
            .collect();
        if others || lent.is_empty() {
            return Ok(());
        }
        let busy = PluginRefusal::PluginRefused {
            function,
            status: crate::plugin::status::Status::BUSY,
        };
        let moving = self
            .transfers
            .tickets
            .keys()
            .any(|ticket| (ticket.0, ticket.1) == model);
        let held = lent.iter().any(|region| {
            self.transfers
                .regions
                .get(&(model.0, model.1, *region))
                .is_some_and(|held| held.has_writer() || std::sync::Arc::strong_count(held) > 1)
        });
        if moving || held {
            return Err(busy);
        }
        for region in lent {
            self.unregister_region(&seat, region)
                .map_err(|error| match error {
                    PluginRefusal::PluginRefused { status, .. } => {
                        PluginRefusal::PluginRefused { function, status }
                    }
                    other => other,
                })?;
        }
        Ok(())
    }

    /// The group-49 table, or the refusal that says the group is not offered (ABI 76).
    fn region_lending_table(&self) -> PluginResult<&crate::plugin::api::RegionLendingApi> {
        self.tables.region_lending.as_ref()?.ok_or(
            PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::RegionLending,
                capability: "model-artifact-load, model-execution-state, prefix-transfer, prefix-transfer-async and \
                             region-lending",
            },
        )
    }

    /// The group-50 table, or the refusal that says the group is not offered (ABI 78).
    fn speech_patches_table(&self) -> PluginResult<&crate::plugin::api::SpeechPatchesApi> {
        self.tables.speech_patches.as_ref()?.ok_or(
            PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::SpeechPatches,
                capability: "model-artifact-load, model-execution-state, seat-lifecycle and speech-patches",
            },
        )
    }

    /// **What the speech model `seat` names is** (ABI 87), as its `get_speech_patches` answered; a model never asked
    /// refuses the word.
    fn speech_patches_of(
        &self,
        seat: &SeatContextRepr,
        function: GroupFunction,
    ) -> PluginResult<crate::plugin::repr::SpeechPatchesInfoRepr> {
        self.speech_patches
            .get(&(seat.model.0.raw, seat.model.0.generation))
            .copied()
            .ok_or(PluginRefusal::MalformedBuffer { function })
    }

    fn step_side_rows_table(&self) -> PluginResult<&crate::plugin::api::StepSideRowsApi> {
        self.tables.step_side_rows.as_ref()?.ok_or(
            PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::StepSideRows,
                capability: "model-artifact-load, model-execution-state, model-step-rows and step-side-rows",
            },
        )
    }

    /// The group-44 table, or the refusal that says the group is not offered (ABI 54).
    fn prefix_transfer_async_table(
        &self,
    ) -> PluginResult<&crate::plugin::api::PrefixTransferAsyncApi> {
        self.tables
            .prefix_transfer_async
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::PrefixTransferAsync,
                capability: "model-artifact-load, model-execution-state, prefix-transfer and prefix-transfer-async",
            })
    }

    /// **The preamble of a group 44 enqueue** (ABI 54): the phase, a ticket that is not live on the model, a model with
    /// room for one more move, segments the model's limits take, each inside a region registered for the model and
    /// overlapping no move in flight. Answers the segments as the plugin sees them.
    fn admit_transfer_enqueue(
        &mut self,
        workspace: &SeatContextRepr,
        (offset, image_bytes, importing): (u64, u64, Option<u32>),
        segments: &[crate::plugin::repr::TransferSegmentRepr],
        ticket: u64,
        function: GroupFunction,
    ) -> PluginResult<()> {
        self.require(function)?;
        let model = (workspace.model.0.raw, workspace.model.0.generation);
        if self
            .transfers
            .tickets
            .contains_key(&(model.0, model.1, ticket))
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::INVALID,
            });
        }
        let limits = self.get_transfer_async_limits(workspace)?;
        let in_flight = self
            .transfers
            .tickets
            .keys()
            .filter(|key| (key.0, key.1) == model)
            .count() as u64;
        if in_flight >= limits.max_in_flight {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        // an export may be a window of the image at an aligned offset (ABI 55); an import is the whole image, or where the
        // model's limits say so a window of a chain (ABI 60)
        let import = matches!(
            function,
            GroupFunction::EnqueueImportPrefix | GroupFunction::EnqueueImportSeat
        );
        let admitted = if import {
            limits
                .admits_import_window(segments, offset, image_bytes)
                .is_some()
        } else {
            offset.is_multiple_of(limits.alignment)
                && limits
                    .admits_window(segments, image_bytes.saturating_sub(offset))
                    .is_some()
        };
        if !admitted {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        // **an import window beside its own chain's windows in flight** (ABI 60): every move holding the seat is a window
        // of this one image of this word, the window starts where the last of them ends, and the seat has fewer than the
        // limits' windows in flight; anything else is the seat's move in flight (`BUSY`)
        if let Some(slot) = importing {
            let seat_image = function == GroupFunction::EnqueueImportSeat;
            let beside: Vec<&TransferTicket> = self
                .transfers
                .tickets
                .iter()
                .filter(|(key, live)| {
                    (key.0, key.1) == model
                        && live.workspace == workspace.workspace
                        && live.slot == Some(slot)
                })
                .map(|(_, live)| live)
                .collect();
            let joins = beside.iter().all(|live| {
                live.kind == crate::plugin::repr::TRANSFER_KIND_IMPORT
                    && live.image_bytes == image_bytes
                    && live.seat_image == seat_image
            }) && (beside.len() as u64) < limits.max_import_windows_per_seat
                && beside
                    .iter()
                    .map(|live| live.offset.saturating_add(live.window()))
                    .max()
                    .is_none_or(|end| end == offset);
            if !beside.is_empty() && !joins {
                return Err(PluginRefusal::PluginRefused {
                    function,
                    status: crate::plugin::status::Status::BUSY,
                });
            }
        }
        for segment in segments {
            let inside = self
                .transfers
                .regions
                .get(&(model.0, model.1, segment.region))
                .is_some_and(|region| {
                    segment
                        .offset
                        .checked_add(segment.length)
                        .is_some_and(|end| end <= region.len())
                });
            if !inside {
                return Err(PluginRefusal::PluginRefused {
                    function,
                    status: crate::plugin::status::Status::INVALID,
                });
            }
            let overlaps = self.transfers.tickets.iter().any(|(key, live)| {
                (key.0, key.1) == model
                    && live.segments.iter().any(|other| {
                        other.region == segment.region
                            && other.offset < segment.offset + segment.length
                            && segment.offset < other.offset + other.length
                    })
            });
            // an export writes its range of the region: never one a reader holds a byte of
            let exports = matches!(
                function,
                GroupFunction::EnqueueExportPrefix | GroupFunction::EnqueueExportSeat
            );
            let held = self
                .transfers
                .regions
                .get(&(model.0, model.1, segment.region));
            let read = self.transfers.read_in(
                (model.0, model.1, segment.region),
                (segment.offset, segment.length),
            );
            // a region lent to a writer is named in no move, export or import
            let lent = held.is_some_and(|region| region.has_writer());
            if overlaps || lent || (exports && read) {
                return Err(PluginRefusal::PluginRefused {
                    function,
                    status: crate::plugin::status::Status::BUSY,
                });
            }
        }
        Ok(())
    }

    /// The workspace's context (`slot` zero) of a group 30 transfer, for the group 44 words that name the model.
    fn transfer_workspace(transfer: &crate::plugin::repr::PrefixTransferRepr) -> SeatContextRepr {
        let share = transfer.share;
        SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: share.security,
            device_incarnation: share.device_incarnation,
            model: share.model,
            workspace: share.workspace,
            slot: 0,
            reserved: 0,
        }
    }

    /// **Records a move the backend accepted** (ABI 54): what it is, so its poll and collect are held to it, its seat is
    /// pending and its handle held until collect.
    fn note_transfer(
        &mut self,
        workspace: &SeatContextRepr,
        ticket: u64,
        transfer: TransferTicket,
    ) {
        self.transfers.tickets.insert(
            (workspace.model.0.raw, workspace.model.0.generation, ticket),
            transfer,
        );
    }

    /// The move `ticket` names on the workspace's model, or `INVALID`.
    fn live_transfer(
        &self,
        workspace: &SeatContextRepr,
        ticket: u64,
        function: GroupFunction,
    ) -> PluginResult<TransferTicket> {
        self.transfers
            .tickets
            .get(&(workspace.model.0.raw, workspace.model.0.generation, ticket))
            .cloned()
            .ok_or(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::INVALID,
            })
    }

    /// **A ticket the backend says it does not know is forgotten here too, before the refusal is passed up** (the
    /// AMD coordinator's rulings of 2026-11-20): the adapter noted a move at its enqueue and dropped it only after
    /// a collect the backend answered, so when the backend had dropped a live ticket the host ended the move while
    /// the adapter still held it: every word naming the move's seat was `BUSY` before the backend for good, a
    /// later move naming its regions was refused as overlapping, and the regions could not be unregistered. The
    /// ticket's entry is all the adapter holds of a move: the seat's pending note ([`Transfers::holds_seat`]), its
    /// regions' hold ([`Transfers::region_in_use`]) and its place in an import chain are all read from it.
    ///
    /// **Only on the backend's own sentence, read at that answer**: a backend has a second `INVALID` at collect,
    /// for a ticket that is still LIVE (a window collected before an earlier window of its chain), and forgetting
    /// that one would give its chunks back while the backend may still write them. So after an `INVALID` of the
    /// backend's `poll_transfer` or `collect_transfer` the device's group 39 record is read at once, and the
    /// ticket is forgotten only where its detail names THIS ticket unknown ([`names_unknown_ticket`]: the record
    /// is the device's last and may be an earlier ticket's); any other record, or
    /// none, leaves the ticket where it is (a host then holds the move's memory until the backend answers for
    /// it). An `INVALID` the adapter answers itself (the in-order rule, a ticket missing from this table, a
    /// workspace it no longer admits) is returned before the backend is reached and changes nothing.
    fn forgetting_a_ticket_the_backend_does_not_know<T>(
        &mut self,
        workspace: &SeatContextRepr,
        ticket: u64,
        result: PluginResult<T>,
    ) -> PluginResult<T> {
        let invalid = matches!(
            &result,
            Err(PluginRefusal::PluginRefused { status, .. })
                if *status == crate::plugin::status::Status::INVALID
        );
        if invalid {
            let model = (workspace.model.0.raw, workspace.model.0.generation);
            let unknown = self
                .models
                .get(&model)
                .map(|owner| owner.device)
                .and_then(|(raw, generation)| {
                    self.refusal_reason(DeviceHandle(crate::plugin::repr::OpaqueHandle {
                        raw,
                        generation,
                    }))
                    .ok()
                })
                .is_some_and(|record| {
                    record
                        .text()
                        .is_some_and(|detail| names_unknown_ticket(detail, ticket))
                });
            if unknown {
                self.transfers.tickets.remove(&(model.0, model.1, ticket));
            }
        }
        result
    }

    /// The group-43 table, or the refusal that says the group is not offered (ABI 49).
    fn seat_image_table(&self) -> PluginResult<&crate::plugin::api::SeatImageApi> {
        self.tables
            .seat_image
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::SeatImage,
                capability: "model-artifact-load, model-execution-state, seat-lifecycle, prefix-transfer and seat-image",
            })
    }

    /// **The preamble of a group 43 transfer word** (ABI 49): the phase, the word's own admission
    /// with its window, ownership of the workspace under the seat's envelope, and no live ticket
    /// on the seat — an export of a stepping seat would read bytes a step is writing, an import
    /// would write under one.
    fn admit_seat_image_call(
        &self,
        image: &crate::plugin::repr::SeatImageRepr,
        window: usize,
        function: GroupFunction,
    ) -> PluginResult<()> {
        self.require(function)?;
        image.admit_window(function, window)?;
        self.admit_seat_owner(
            image.seat.model,
            image.seat.workspace,
            image.seat.security,
            image.seat.device_incarnation,
            function,
        )?;
        self.refuse_live_slots(image.seat.workspace, [image.seat.slot], function)
    }

    /// **The preamble of a group 28 word** (ADR-0052): the phase (a drop is cleanup), the word's own
    /// admission, and ownership of the workspace under its envelope — group 15's order.
    fn admit_share_call(
        &self,
        share: &crate::plugin::repr::PrefixShareRepr,
        function: GroupFunction,
    ) -> PluginResult<()> {
        if matches!(
            function,
            GroupFunction::DropPrefix
                | GroupFunction::GetPrefixHolding
                | GroupFunction::SpillPrefix
        ) {
            self.require_cleanup(function)?;
        } else {
            self.require(function)?;
        }
        share.admit(function)?;
        self.admit_seat_owner(
            share.model,
            share.workspace,
            share.security,
            share.device_incarnation,
            function,
        )
    }

    fn tensor_composition_table(&self) -> PluginResult<&crate::plugin::api::TensorCompositionApi> {
        self.tables
            .tensor_composition
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::TensorComposition,
                capability: "model-artifact-load and model-execution-state and device-span and \
                             tensor-span and tensor-composition",
            })
    }

    fn tensor_exchange_table(&self) -> PluginResult<&crate::plugin::api::TensorExchangeApi> {
        self.tables
            .tensor_exchange
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::TensorExchange,
                capability: "model-artifact-load and model-execution-state and device-span and \
                             tensor-span and tensor-composition and tensor-exchange",
            })
    }

    /// **The gate of group 24's two device words**: the capability and the phase, the handle, a
    /// device this adapter opened, and the table — the placement words' order.
    fn precision_word(
        &self,
        function: GroupFunction,
        device: DeviceHandle,
    ) -> PluginResult<&crate::plugin::api::ComputePrecisionApi> {
        self.require(function)?;
        self.validate_cleanup_handle(function, device.0)?;
        if !self.event_registry.contains_device(device) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.refuse_lost_device((device.0.raw, device.0.generation), function)?;
        self.compute_precision_table()
    }

    fn serving_support_table(&self) -> PluginResult<&crate::plugin::api::ServingSupportApi> {
        self.tables
            .serving_support
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::ServingSupport,
                capability: "model-artifact-load and model-execution-state and serving-support",
            })
    }

    /// Refuses a seat whose workspace this adapter does not hold under this envelope.
    ///
    /// The same ownership comparison the nine model functions make, and it is made here rather than
    /// left to the plugin for the same reason: a workspace handle that names another tenant's
    /// workspace must not reach a plugin at all.
    fn admit_seat_owner(
        &self,
        model: ModelHandle,
        workspace: WorkspaceHandle,
        security: SecurityEnvelope,
        device_incarnation: u64,
        function: GroupFunction,
    ) -> PluginResult<()> {
        // **The load kind first** (ADR-0045): a decoder's seat word on a graph's workspace is
        // refused here, before ownership and before the backend.
        if self
            .graph_workspaces
            .contains_key(&(workspace.0.raw, workspace.0.generation))
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.admit_owner_of_any_kind(model, workspace, security, device_incarnation, function)
    }

    /// The ownership half of a seat word's preamble, whatever minted the workspace.
    fn admit_owner_of_any_kind(
        &self,
        model: ModelHandle,
        workspace: WorkspaceHandle,
        security: SecurityEnvelope,
        device_incarnation: u64,
        function: GroupFunction,
    ) -> PluginResult<()> {
        let owner = self
            .workspaces
            .get(&(workspace.0.raw, workspace.0.generation))
            .copied()
            .ok_or(PluginRefusal::MalformedBuffer { function })?;
        if owner.security != security
            || owner.device.1 != device_incarnation
            || owner.model != (model.0.raw, model.0.generation)
            || owner.model == (0, 0)
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.refuse_lost_device(owner.device, function)?;
        if owner.released {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        Ok(())
    }

    /// The whole preamble of a group-15 call: admission, struct admission and ownership.
    /// **The rows one verify call of the model `seat` names takes** (ABI 84): its `verify_call_rows` answer, or the
    /// default where it was never asked.
    fn verify_rows_of(&self, seat: &SeatContextRepr) -> u64 {
        self.verify_call_rows
            .get(&(seat.model.0.raw, seat.model.0.generation))
            .copied()
            .unwrap_or(crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS)
    }

    /// **Whether the device a workspace lives on declared `sampled-soft-cap`** (ABI 71), as its `get_capabilities`
    /// answered through this adapter; a device never asked declared nothing.
    fn soft_cap_declared(&self, workspace: crate::plugin::repr::WorkspaceHandle) -> bool {
        self.workspaces
            .get(&(workspace.0.raw, workspace.0.generation))
            .and_then(|owner| self.device_contexts.get(&owner.device))
            .is_some_and(|context| {
                context.predicates
                    & crate::plugin::groups::CapabilityPredicate::SampledSoftCap.mask()
                    != 0
            })
    }

    fn admit_seat_call(
        &self,
        seat: &SeatContextRepr,
        function: GroupFunction,
        cleanup: bool,
    ) -> PluginResult<()> {
        if cleanup {
            self.require_cleanup(function)?;
        } else {
            self.require(function)?;
        }
        seat.admit(function)?;
        self.admit_seat_owner(
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
            function,
        )?;
        if function.draining_admission() != DrainingAdmission::Observation {
            if names_seats_by_entries(function) {
                // a batched word names its workspace by its context's slot and its seats by its entries, which the
                // word's own preamble holds to every live ticket: a move holding the context's seat holds no other
                // entry's (AMD's A1 finding of 2026-11-17, an import-pending seat 0 refusing seat 2's prefill)
                self.refuse_live_steps(seat.workspace, [seat.slot], function)?;
            } else {
                self.refuse_live_slots(seat.workspace, [seat.slot], function)?;
            }
        }
        Ok(())
    }

    /// **The preamble of `run_graph`** (ADR-0045, refusals 1, 2 and 5): the phase, the seat
    /// structure, ownership under the envelope, a workspace `begin_graph_load` minted, and
    /// `slot < seats`. Answers the host's own copy of the load.
    fn admit_graph_seat(
        &self,
        seat: &SeatContextRepr,
        function: GroupFunction,
    ) -> PluginResult<crate::plugin::graph::GraphLoadRecord> {
        self.require(function)?;
        seat.admit(function)?;
        self.admit_owner_of_any_kind(
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
            function,
        )?;
        let record = self
            .graph_workspaces
            .get(&(seat.workspace.0.raw, seat.workspace.0.generation))
            .ok_or(PluginRefusal::MalformedBuffer { function })?;
        if seat.slot >= record.seats {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(record.clone())
    }

    /// The same preamble for the prefix operations.
    fn admit_prefix_call(
        &self,
        prefix: &PrefixContextRepr,
        function: GroupFunction,
        cleanup: bool,
    ) -> PluginResult<()> {
        if cleanup {
            self.require_cleanup(function)?;
        } else {
            self.require(function)?;
        }
        prefix.admit(function)?;
        self.admit_seat_owner(
            prefix.model,
            prefix.workspace,
            prefix.security,
            prefix.device_incarnation,
            function,
        )?;
        // **A seat with a live ticket changes only at completion** (ADR-0064): a prefix word that
        // reads or writes it waits for the collect. A drop gives a handle back and names a seat
        // only for the workspace.
        if function.draining_admission() != DrainingAdmission::Observation
            && !matches!(
                function,
                GroupFunction::DropParkedPrefix | GroupFunction::DropPrefix
            )
        {
            self.refuse_live_slots(prefix.workspace, [prefix.slot], function)?;
        }
        Ok(())
    }

    /// Fences the session when a backend answer left the outcome uncertain, and returns the error.
    fn fenced_if_uncertain(&mut self, error: PluginRefusal) -> PluginRefusal {
        if uncertain_backend_outcome(&error) {
            self.fence_post_callback();
        }
        error
    }

    /// **The placement group's table, for one of its three words on `device`** (ADR-0039): the
    /// capability and the phase, the handle, that the device is one this adapter opened, and the
    /// table — in that order, each refusal before any effect.
    fn placement_word(
        &self,
        function: GroupFunction,
        device: DeviceHandle,
    ) -> PluginResult<&PlacementCapabilitiesApi> {
        self.require(function)?;
        self.validate_cleanup_handle(function, device.0)?;
        if !self.event_registry.contains_device(device) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.refuse_lost_device((device.0.raw, device.0.generation), function)?;
        self.tables
            .placement_capabilities
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::PlacementCapabilities,
                capability: "placement-capabilities",
            })
    }

    /// **A descriptive word's answer, with the descriptor rule applied to its failure**: only an
    /// uncertain outcome fences; an ordinary refusal leaves the adapter serving.
    fn answered<T>(&mut self, answer: PluginResult<T>) -> PluginResult<T> {
        answer.inspect_err(|error| {
            if uncertain_backend_outcome(error) {
                self.fence_post_callback();
            }
        })
    }

    fn validate_cleanup_handle(
        &self,
        function: GroupFunction,
        handle: crate::plugin::repr::OpaqueHandle,
    ) -> PluginResult<()> {
        if handle.is_null() {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        handle.fenced(self.generation).map(|_| ())
    }

    fn device_owner(
        &self,
        device: DeviceHandle,
        security: SecurityEnvelope,
        function: GroupFunction,
    ) -> PluginResult<()> {
        if self
            .device_contexts
            .get(&(device.0.raw, device.0.generation))
            .is_some_and(|context| context.security == security)
        {
            self.refuse_lost_device((device.0.raw, device.0.generation), function)
        } else {
            Err(PluginRefusal::MalformedBuffer { function })
        }
    }

    /// **A word that names a device a step word proved lost is refused before the backend**
    /// (TF-P02-121), cleanup words included: nothing reaches that device again, and what it holds
    /// stays charged to it.
    fn refuse_lost_device(&self, device: (u64, u64), function: GroupFunction) -> PluginResult<()> {
        if self.lost_devices.contains(&device) {
            Err(PluginRefusal::DeviceFenced { function })
        } else {
            Ok(())
        }
    }

    /// [`Self::refuse_lost_device`] for a word that names a handle the event registry knows the
    /// device of.
    fn refuse_lost_parent(&self, parent: EventParent, function: GroupFunction) -> PluginResult<()> {
        match self.event_registry.device_for_parent(parent) {
            Some(device) => self.refuse_lost_device((device.0.raw, device.0.generation), function),
            None => Ok(()),
        }
    }

    /// **Whether a device other than `device` still serves a model** (TF-P02-121): opened, not lost,
    /// and holding a model this adapter sealed. A card opened with nothing on it does not count,
    /// so one model's card lost beside idle cards fences everything, as a lone card always did.
    fn another_device_serves(&self, device: (u64, u64)) -> bool {
        self.models.values().any(|model| {
            model.device != device
                && !self.lost_devices.contains(&model.device)
                && self.device_contexts.contains_key(&model.device)
        })
    }

    /// [`Self::refuse_lost_device`] for a word that names an event the registry knows the parent of.
    fn refuse_lost_event(&self, event: EventHandle, function: GroupFunction) -> PluginResult<()> {
        match self.event_registry.device_for_event(event) {
            Some(device) => self.refuse_lost_device((device.0.raw, device.0.generation), function),
            None => Ok(()),
        }
    }

    /// **The one device a `DEVICE_LOST` answer to a step word on `seat` may fence alone**
    /// (TF-P02-121), or the whole adapter. The host proves the attribution from its own records,
    /// never from the backend's word: the seat's workspace and model are this adapter's and on one
    /// device; the model was sealed from a load that never asked to span (`span_model`,
    /// `span_tensor`, `join_tensor_group`); no drafter on another device is attached to it; and
    /// another device this adapter opened is still serving, so the loss of the last device fences
    /// everything exactly as before. A registered adapter only: the worker-side one keeps the old
    /// rule.
    fn loss_scope(&mut self, seat: &SeatContextRepr) -> crate::plugin::overlap::LossScope {
        use crate::plugin::overlap::LossScope;
        if !self.contains_device_loss {
            return LossScope::Transport;
        }
        let Some(workspace) = self
            .workspaces
            .get(&(seat.workspace.0.raw, seat.workspace.0.generation))
            .copied()
        else {
            return LossScope::Transport;
        };
        let Some(model) = self.models.get(&workspace.model).copied() else {
            return LossScope::Transport;
        };
        let sealed_from = self
            .sealed_loads
            .iter()
            .find(|(_, sealed)| (sealed.0.raw, sealed.0.generation) == workspace.model)
            .map(|(load, _)| *load);
        let one_device = model.device == workspace.device
            && sealed_from.is_some_and(|load| !self.spanning_loads.contains(&load))
            && !self.multi_device_models.contains(&workspace.model);
        let another_serves = self.another_device_serves(model.device);
        // The set only grows by this one key, and its room is taken here, so the settle that
        // records the loss never allocates.
        // Room for every device that is not lost yet: several replicas' words may be across at once
        // (TF-P02-117), and each settle that records a loss must find room without allocating.
        let room = self
            .device_contexts
            .len()
            .saturating_sub(self.lost_devices.len());
        if one_device && another_serves && self.lost_devices.try_reserve(room).is_ok() {
            LossScope::Device(model.device)
        } else {
            LossScope::Transport
        }
    }

    fn load_owner(
        &self,
        load: crate::plugin::repr::ModelLoadHandle,
        context: &crate::plugin::repr::ModelLoadContextRepr,
        function: GroupFunction,
    ) -> PluginResult<ModelOwner> {
        let owner = self
            .model_loads
            .get(&(load.0.raw, load.0.generation))
            .copied()
            .ok_or(PluginRefusal::MalformedBuffer { function })?;
        if owner.source == RetainedModelSourceAffiliation::of(&context.source_operation)
            && owner.security == context.security
            && self
                .device_contexts
                .get(&owner.device)
                .is_some_and(|context| {
                    context.security == owner.security
                        && context.physical_device == owner.physical_device
                })
            && context.device_incarnation == owner.device.1
        {
            self.refuse_lost_device(owner.device, function)?;
            Ok(owner)
        } else {
            Err(PluginRefusal::MalformedBuffer { function })
        }
    }

    fn model_owner(
        &self,
        model: crate::plugin::repr::ModelHandle,
        context: &crate::plugin::repr::ModelLoadContextRepr,
        function: GroupFunction,
    ) -> PluginResult<ModelOwner> {
        let owner = self
            .models
            .get(&(model.0.raw, model.0.generation))
            .copied()
            .ok_or(PluginRefusal::MalformedBuffer { function })?;
        if owner.source == RetainedModelSourceAffiliation::of(&context.source_operation)
            && owner.security == context.security
            && self
                .device_contexts
                .get(&owner.device)
                .is_some_and(|context| {
                    context.security == owner.security
                        && context.physical_device == owner.physical_device
                })
            && context.device_incarnation == owner.device.1
        {
            self.refuse_lost_device(owner.device, function)?;
            Ok(owner)
        } else {
            Err(PluginRefusal::MalformedBuffer { function })
        }
    }

    /// Whether the family of `load` (its load, its workspaces and its model) is fully released, so no word can reach it again: a sealed model is
    /// released and every workspace of it is, or an unsealed load is aborted. A load being sealed, or with a write the backend may have taken, is not.
    fn family_is_terminal(&self, load: &(u64, u64)) -> bool {
        if self.seal_reservations.contains_key(load) || self.uncertain_writes.contains(load) {
            return false;
        }
        let Some(first_key) = self.load_workspaces.get(load) else {
            return false;
        };
        let Some(first) = self
            .workspaces
            .get(&(first_key.0.raw, first_key.0.generation))
        else {
            return false;
        };
        match self.sealed_loads.get(load) {
            // an aborted graph load is gone from its backend (ADR-0045); an aborted decoder load is gone from the host's view only once its
            // workspace is released too, as some backends keep the load's record until then
            None => {
                first.aborted
                    && (first.released
                        || self
                            .graph_workspaces
                            .contains_key(&(first_key.0.raw, first_key.0.generation)))
            }
            Some(model) => {
                let model = (model.0.raw, model.0.generation);
                self.released_models.contains(&model)
                    && self
                        .workspaces
                        .values()
                        .filter(|workspace| workspace.model == model)
                        .all(|workspace| workspace.released)
            }
        }
    }

    fn remember_reclaimed(&mut self, key: (u64, u64, u64), owner: Reclaimed) {
        if self.reclaimed.insert(key, owner).is_none() {
            self.reclaimed_order.push_back(key);
        }
        while self.reclaimed_order.len() > RECLAIMED_MEMORY {
            if let Some(oldest) = self.reclaimed_order.pop_front() {
                self.reclaimed.remove(&oldest);
            }
        }
    }

    /// Drops the family of `load` from every record map, remembering its handles as reclaimed (by kind: a load, a workspace and a model may carry
    /// the same raw number). Only a terminal family is passed; answers whether it was reclaimed (not when the memory to remember it could not be
    /// reserved, which leaves the family as it was).
    fn reclaim_family(&mut self, load: (u64, u64)) -> bool {
        let Some(owner) = self.model_loads.get(&load).copied() else {
            return false;
        };
        let first = self
            .load_workspaces
            .get(&load)
            .map(|workspace| (workspace.0.raw, workspace.0.generation));
        let model = self
            .sealed_loads
            .get(&load)
            .map(|model| (model.0.raw, model.0.generation));
        // an abort replays `Ok` only while the workspace was not released after it (a released one answers `ALREADY_RELEASED`)
        let aborted = first
            .and_then(|key| self.workspaces.get(&key))
            .is_some_and(|workspace| workspace.aborted && !workspace.released);
        let mut workspaces: Vec<(u64, u64)> = model.map_or_else(Vec::new, |model| {
            self.workspaces
                .iter()
                .filter(|(_, workspace)| workspace.model == model)
                .map(|(key, _)| *key)
                .collect()
        });
        if let Some(first) = first
            && !workspaces.contains(&first)
        {
            workspaces.push(first);
        }
        let remembered_count = 1 + workspaces.len() + usize::from(model.is_some());
        if self.reclaimed.try_reserve(remembered_count).is_err()
            || self.reclaimed_order.try_reserve(remembered_count).is_err()
        {
            return false;
        }
        let remembered = |aborted| Reclaimed {
            source: owner.source,
            security: owner.security,
            device_incarnation: owner.device.1,
            aborted,
        };
        self.remember_reclaimed((KIND_LOAD, load.0, load.1), remembered(aborted));
        for workspace in &workspaces {
            self.remember_reclaimed(
                (KIND_WORKSPACE, workspace.0, workspace.1),
                remembered(false),
            );
            self.workspaces.remove(workspace);
            self.graph_workspaces.remove(workspace);
        }
        if let Some(model) = model {
            self.remember_reclaimed((KIND_MODEL, model.0, model.1), remembered(false));
            self.models.remove(&model);
            self.released_models.remove(&model);
            self.graph_models.remove(&model);
            self.multi_device_models.remove(&model);
            self.verify_call_rows.remove(&model);
            self.speech_patches.remove(&model);
        }
        self.model_loads.remove(&load);
        self.load_workspaces.remove(&load);
        self.sealed_loads.remove(&load);
        self.tiers_closed.remove(&load);
        self.directory_closed.remove(&load);
        self.spanning_loads.remove(&load);
        self.disk_ceilings.remove(&load);
        self.unit_homes.remove(&load);
        true
    }

    /// **Makes room for a new load**: when a record table is full, the oldest (the lowest handle) fully released family is reclaimed.
    /// Called by a begin (`new_load`: it needs a place in every table) or by an attach (a workspace's place only) after every refusal of its own
    /// has passed, so a refused call reclaims nothing; a table full of families that are not fully released is left full, and the call's own
    /// reservation refuses.
    fn make_room(&mut self, new_load: bool) {
        let loads_full = [
            self.model_loads.len(),
            self.load_workspaces.len(),
            self.graph_workspaces.len(),
        ]
        .into_iter()
        .any(|held| held >= MAX_HOST_MODEL_RECORDS);
        let full = (new_load && loads_full) || self.workspaces.len() >= MAX_HOST_MODEL_RECORDS;
        if !full {
            return;
        }
        let oldest = self
            .model_loads
            .keys()
            .filter(|load| self.family_is_terminal(load))
            .min()
            .copied();
        if let Some(load) = oldest {
            let _reclaimed = self.reclaim_family(load);
        }
    }

    /// The refusal for a word naming `key`, which is no record: `ALREADY_RELEASED` to the caller that held it (a reclaimed handle), else the
    /// refusal of a handle never seen.
    fn unknown_handle(
        &self,
        key: (u64, u64, u64),
        context: &ModelLoadContextRepr,
        function: GroupFunction,
    ) -> PluginRefusal {
        match self.reclaimed.get(&key) {
            Some(held)
                if held.source == RetainedModelSourceAffiliation::of(&context.source_operation)
                    && held.security == context.security
                    && held.device_incarnation == context.device_incarnation =>
            {
                PluginRefusal::PluginRefused {
                    function,
                    status: crate::plugin::status::Status::ALREADY_RELEASED,
                }
            }
            _ => PluginRefusal::MalformedBuffer { function },
        }
    }

    fn reserve_record<K: Ord + std::hash::Hash, V>(
        map: &mut HandleMap<K, V>,
        limit: usize,
        function: GroupFunction,
    ) -> PluginResult<()> {
        if map.len() >= limit || reservation_is_injected(function) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        map.try_reserve(1)
            .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
        Ok(())
    }

    fn reserve_released_model(
        released_models: &mut HandleSet<(u64, u64)>,
        key: (u64, u64),
    ) -> PluginResult<()> {
        if released_models.contains(&key) {
            return Ok(());
        }
        if released_models.len() >= MAX_HOST_MODEL_RECORDS {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::ReleaseModel,
            });
        }
        if reservation_is_injected(GroupFunction::ReleaseModel) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::ReleaseModel,
            });
        }
        released_models
            .try_reserve(1)
            .map_err(|_| PluginRefusal::MalformedBuffer {
                function: GroupFunction::ReleaseModel,
            })
    }

    fn reserve_fence(fences: &mut HandleSet<(u64, u64)>, key: (u64, u64)) -> PluginResult<()> {
        if !fences.contains(&key) {
            if reservation_is_injected(GroupFunction::CloseDevice) {
                return Err(PluginRefusal::MalformedBuffer {
                    function: GroupFunction::CloseDevice,
                });
            }
            fences
                .try_reserve(1)
                .map_err(|_| PluginRefusal::MalformedBuffer {
                    function: GroupFunction::CloseDevice,
                })?;
        }
        Ok(())
    }

    fn reserve_set(
        set: &mut HandleSet<(u64, u64)>,
        key: (u64, u64),
        function: GroupFunction,
    ) -> PluginResult<()> {
        if set.contains(&key) {
            return Ok(());
        }
        if reservation_is_injected(function) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        set.try_reserve(1)
            .map_err(|_| PluginRefusal::MalformedBuffer { function })
    }

    fn reserve_model_slot(
        models: &mut HandleMap<(u64, u64), ModelOwner>,
        reservations: &mut HandleMap<(u64, u64), SealReservation>,
        sealed_loads: &mut HandleMap<(u64, u64), crate::plugin::repr::ModelHandle>,
    ) -> PluginResult<()> {
        if models.len().saturating_add(reservations.len()) >= MAX_HOST_MODEL_RECORDS {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::SealModel,
            });
        }
        let remaining_models = MAX_HOST_MODEL_RECORDS.saturating_sub(models.len());
        let remaining_reservations = MAX_HOST_MODEL_RECORDS.saturating_sub(reservations.len());
        let remaining_sealed_loads = MAX_HOST_MODEL_RECORDS.saturating_sub(sealed_loads.len());
        if reservation_is_injected(GroupFunction::SealModel) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::SealModel,
            });
        }
        models
            .try_reserve(remaining_models)
            .map_err(|_| PluginRefusal::MalformedBuffer {
                function: GroupFunction::SealModel,
            })?;
        reservations
            .try_reserve(remaining_reservations)
            .map_err(|_| PluginRefusal::MalformedBuffer {
                function: GroupFunction::SealModel,
            })?;
        sealed_loads
            .try_reserve(remaining_sealed_loads)
            .map_err(|_| PluginRefusal::MalformedBuffer {
                function: GroupFunction::SealModel,
            })
    }

    fn device_has_seal_reservation(
        reservations: &HandleMap<(u64, u64), SealReservation>,
        device: (u64, u64),
    ) -> bool {
        reservations
            .values()
            .any(|reservation| reservation.owner.device == device)
    }

    fn retain_seal_reservation(
        &mut self,
        load: (u64, u64),
        owner: ModelOwner,
        outcome: SealReservationOutcome,
    ) {
        if self
            .seal_reservations
            .get(&load)
            .is_some_and(SealReservation::uncertain)
        {
            return;
        }
        self.seal_reservations
            .insert(load, SealReservation { owner, outcome });
    }

    fn fence_post_callback(&mut self) {
        self.post_callback_fenced = true;
    }

    /// **A working-set answer's device weights, held to the device's own memory** (ABI 57): zero (the manifest's arena)
    /// passes; a nonzero figure is read beside `device`'s placement report and fences past its `device_total`; on a
    /// device whose placement report this host cannot read, a nonzero figure is refused, since nothing holds it.
    fn hold_device_weights(
        &mut self,
        device: DeviceHandle,
        report: &crate::plugin::repr::WorkingSetRepr,
    ) -> PluginResult<()> {
        if report.device_weight_bytes == 0 {
            return Ok(());
        }
        let Ok(placement) = self.placement_capabilities(device) else {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::PlanWorkingSetBytes,
            });
        };
        if let Err(error) = report.admit_device_weights_within(placement.device_total) {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(())
    }

    fn event_security(&self, device: DeviceHandle) -> SecurityEnvelope {
        self.device_contexts
            .get(&(device.0.raw, device.0.generation))
            .map_or(
                SecurityEnvelope {
                    security_context: 0,
                    tenant: 0,
                },
                |context| context.security,
            )
    }

    fn event_error<T>(
        &mut self,
        reservation: crate::plugin::event_registry::EventReservation,
        error: PluginRefusal,
        uncertain: bool,
    ) -> PluginResult<T> {
        if uncertain {
            self.event_registry.mark_uncertain(reservation);
            self.fence_post_callback();
        } else {
            self.event_registry.release_reservation(reservation);
        }
        Err(error)
    }

    /// The records this adapter's event registry holds (ADR-0036 witnesses).
    #[cfg(any(test, feature = "fixture"))]
    #[must_use]
    pub fn event_record_counts(&self) -> crate::plugin::session::EventRecordCounts {
        self.event_registry.record_counts()
    }

    /// The one wait of both [`BackendAdapter::wait_event`] and
    /// [`BackendAdapter::wait_event_retiring_front`]; `retention` is what a success leaves behind.
    fn wait_event_with(
        &mut self,
        event: EventHandle,
        timeout_nanoseconds: u64,
        retention: WaitRetention,
    ) -> PluginResult<()> {
        let mut leg = crate::hot_trace::Span::inner();
        self.require_cleanup(GroupFunction::WaitEvent)?;
        self.validate_cleanup_handle(GroupFunction::WaitEvent, event.0)?;
        self.refuse_lost_event(event, GroupFunction::WaitEvent)?;
        if self
            .event_registry
            .query(event, GroupFunction::WaitEvent)?
            .is_some()
        {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::WaitEvent,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        let table =
            self.tables
                .queues_events
                .as_ref()?
                .ok_or(PluginRefusal::CapabilityWithoutGroup {
                    group: crate::plugin::groups::FunctionGroup::QueuesEvents,
                    capability: "memory-and-copy",
                })?;
        let wait = table.wait_event.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::WaitEvent,
        })?;
        let _ = leg.lap(crate::hot_trace::Point::HostingWaitPreamble);
        let result = self.cleanup_result(ffi::call(GroupFunction::WaitEvent, || {
            wait(event, timeout_nanoseconds)
        }));
        let mut leg = crate::hot_trace::Span::inner();
        match &result {
            Ok(()) => self.event_registry.retire_waited(event, retention)?,
            Err(error) if uncertain_backend_outcome(error) => {
                self.event_registry.mark_event_uncertain(event);
            }
            _ => {}
        }
        let _ = leg.lap(crate::hot_trace::Point::HostingWaitRetire);
        result
    }

    fn cleanup_result<T>(&mut self, result: PluginResult<T>) -> PluginResult<T> {
        if let Err(error) = &result
            && uncertain_backend_outcome(error)
        {
            self.fence_post_callback();
        }
        result
    }
}

impl BackendAdapter for InProcessAdapter {
    fn hosting(&self) -> HostingMode {
        HostingMode::InProcess
    }

    fn terminally_fenced(&self) -> bool {
        self.post_callback_fenced
    }

    fn generation(&self) -> u64 {
        self.generation
    }

    fn create(&mut self, info: BackendCreateInfo) -> PluginResult<BackendHandle> {
        self.require(GroupFunction::Create)?;
        self.event_registry.reserve_backend()?;
        let create = self
            .tables
            .core
            .create
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::Create,
            })?;
        let handle = match ffi::call_out(GroupFunction::Create, BackendHandle::NULL, |out| {
            create(&info, out)
        }) {
            Ok(handle) => handle,
            Err(error) => {
                if uncertain_backend_outcome(&error) {
                    self.fence_post_callback();
                }
                return Err(error);
            }
        };
        if handle.is_null() || handle.generation() != self.generation {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::Create,
            });
        }
        if let Err(error) = self.event_registry.register_backend(handle, info.security) {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(handle)
    }

    fn probe(&mut self, backend: BackendHandle) -> PluginResult<Vec<DeviceEntryRepr>> {
        self.require(GroupFunction::Probe)?;
        if self.post_callback_fenced {
            return Err(PluginRefusal::WorkerLost {
                incarnation: self.generation,
            });
        }
        self.validate_cleanup_handle(GroupFunction::Probe, backend.0)?;
        if !self.event_registry.contains_backend(backend) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::Probe,
            });
        }
        self.require(GroupFunction::FreeDeviceList)?;
        let probe = self.tables.core.probe.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::Probe,
        })?;
        let free = self
            .tables
            .core
            .free_device_list
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::FreeDeviceList,
            })?;
        let mut entries = Vec::new();
        entries.try_reserve_exact(MAX_PROBE_ENTRIES).map_err(|_| {
            PluginRefusal::MalformedBuffer {
                function: GroupFunction::Probe,
            }
        })?;
        if let Some(mut owner) = self.probe_owner.take() {
            let Some(list) = owner.list.take() else {
                self.probe_owner = Some(owner);
                return Err(PluginRefusal::WorkerLost {
                    incarnation: self.generation,
                });
            };
            if owner.state != WorkerOwnerState::RetryablePreflight {
                owner.list = Some(list);
                self.probe_owner = Some(owner);
                self.fence_post_callback();
                return Err(PluginRefusal::WorkerLost {
                    incarnation: self.generation,
                });
            }
            let list_repr = list.repr();
            match ffi::call(GroupFunction::FreeDeviceList, || {
                (owner.free)(owner.backend, list_repr)
            }) {
                Ok(()) => {
                    if let Some(permit) = owner.permit.take()
                        && let Err(error) = permit.settle_clear()
                    {
                        owner.state = WorkerOwnerState::Terminal;
                        self.probe_owner = Some(owner);
                        self.fence_post_callback();
                        return Err(error);
                    }
                }
                Err(error) => {
                    let mut owner = owner;
                    owner.list = Some(list);
                    owner.state = WorkerOwnerState::FreeEnteredUncertain;
                    self.probe_owner = Some(owner);
                    self.fence_post_callback();
                    return Err(error);
                }
            }
        }
        let permit = self
            .lifecycle
            .as_ref()
            .map(|lifecycle| lifecycle.admit_probe_owner())
            .transpose()?;
        let witness = DeviceListRepr {
            devices: SliceRepr {
                ptr: std::ptr::NonNull::<DeviceEntryRepr>::dangling().as_ptr(),
                len: usize::MAX,
            },
        };
        let preserved = ffi::call_out_preserved_by(
            GroupFunction::Probe,
            witness,
            |left, right| {
                left.devices.ptr == right.devices.ptr && left.devices.len == right.devices.len
            },
            |out| probe(backend, out),
        );
        let list_changed = preserved.output.devices.ptr != witness.devices.ptr
            || preserved.output.devices.len != witness.devices.len;
        let list = ProbeList::from_repr(preserved.output);
        match preserved.result {
            Ok(_) => {
                let mut owner = ProbeOwner {
                    backend,
                    list: Some(list),
                    free,
                    permit,
                    state: WorkerOwnerState::RetryablePreflight,
                };
                self.probe_owner = Some(owner);
                let list = self
                    .probe_owner
                    .as_ref()
                    .and_then(|owner| owner.list)
                    .ok_or(PluginRefusal::MalformedBuffer {
                        function: GroupFunction::Probe,
                    })?;
                let copy_result = if (list.length == 0) != (list.pointer == 0) {
                    Err(PluginRefusal::MalformedBuffer {
                        function: GroupFunction::Probe,
                    })
                } else {
                    ffi::with_slice_bounded(
                        GroupFunction::Probe,
                        list.repr().devices,
                        MAX_PROBE_ENTRIES,
                        |values| {
                            entries.extend_from_slice(values);
                            Ok(())
                        },
                    )
                };
                let validation_error = match copy_result {
                    Err(error) => Some(error),
                    Ok(()) => {
                        let mut error = None;
                        for entry in entries.iter().copied() {
                            if let Err(found) = validate_device_entry(entry, GroupFunction::Probe) {
                                error = Some(found);
                                break;
                            }
                        }
                        error
                    }
                };
                if validation_error.is_some() {
                    self.fence_post_callback();
                }
                owner = self
                    .probe_owner
                    .take()
                    .ok_or(PluginRefusal::StatePoisoned)?;
                let list_repr = list.repr();
                match ffi::call(GroupFunction::FreeDeviceList, || {
                    (owner.free)(backend, list_repr)
                }) {
                    Ok(()) => {
                        if let Some(permit) = owner.permit.take()
                            && let Err(error) = permit.settle_clear()
                        {
                            owner.state = WorkerOwnerState::Terminal;
                            self.probe_owner = Some(owner);
                            self.fence_post_callback();
                            return Err(error);
                        }
                        validation_error.map_or(Ok(entries), Err)
                    }
                    Err(error) => {
                        owner.state = WorkerOwnerState::FreeEnteredUncertain;
                        self.probe_owner = Some(owner);
                        self.fence_post_callback();
                        Err(error)
                    }
                }
            }
            Err(error) => {
                // The callback was entered, so a non-OK, panicking, undefined or unchanged answer
                // leaves an acquisition nobody can establish: keep the owner and its count, fence.
                self.probe_owner = Some(ProbeOwner {
                    backend,
                    list: list_changed.then_some(list),
                    free,
                    permit,
                    state: WorkerOwnerState::UnknownAcquisition,
                });
                self.fence_post_callback();
                Err(error)
            }
        }
    }

    fn descriptor(&mut self, device: DeviceHandle) -> PluginResult<DeviceEntryRepr> {
        self.require(GroupFunction::GetDescriptor)?;
        self.validate_cleanup_handle(GroupFunction::GetDescriptor, device.0)?;
        if !self.event_registry.contains_device(device) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetDescriptor,
            });
        }
        let descriptor = self
            .tables
            .core
            .get_descriptor
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::GetDescriptor,
            })?;
        let witness = DeviceEntryRepr {
            physical_device: 0,
            adapter_instance: 0,
            adapter_path_kind: [0; 32],
            adapter_path_kind_len: 0,
            adapter_path_version: 0,
        };
        let preserved = ffi::call_out_preserved_by(
            GroupFunction::GetDescriptor,
            witness,
            |left, right| {
                left.physical_device == right.physical_device
                    && left.adapter_instance == right.adapter_instance
                    && left.adapter_path_kind == right.adapter_path_kind
                    && left.adapter_path_kind_len == right.adapter_path_kind_len
                    && left.adapter_path_version == right.adapter_path_version
            },
            |out| descriptor(device, out),
        );
        let entry = match preserved.result {
            Ok(entry) => entry,
            Err(error) => {
                if uncertain_backend_outcome(&error) {
                    self.fence_post_callback();
                }
                return Err(error);
            }
        };
        if let Err(error) = validate_device_entry(entry, GroupFunction::GetDescriptor) {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(entry)
    }

    fn opened_device_identity(
        &mut self,
        device: DeviceHandle,
    ) -> PluginResult<OpenedDeviceIdentityReport> {
        let function = GroupFunction::GetOpenedDeviceIdentity;
        self.require(function)?;
        self.validate_cleanup_handle(function, device.0)?;
        if !self.event_registry.contains_device(device) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.refuse_lost_device((device.0.raw, device.0.generation), function)?;
        let get = self
            .tables
            .opened_device_identity
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::OpenedDeviceIdentity,
                capability: "opened-device-identity",
            })?
            .get_opened_device_identity
            .ok_or(PluginRefusal::MissingOutput { function })?;
        // The slot is armed with the all-zero witness and read only after `OK`. The report is a
        // plain value copied into a host-owned slot, so the descriptor rule applies: only an
        // uncertain outcome or an inadmissible report fences, and an ordinary refusal such as the
        // no-identity `INVALID` leaves the adapter serving.
        let report = match ffi::call_out(function, OpenedDeviceIdentityReport::UNWRITTEN, |out| {
            get(device, out)
        }) {
            Ok(report) => report,
            Err(error) => {
                if uncertain_backend_outcome(&error) {
                    self.fence_post_callback();
                }
                return Err(error);
            }
        };
        if let Err(error) = report.admit() {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(report)
    }

    fn refusal_reason(
        &mut self,
        device: DeviceHandle,
    ) -> PluginResult<crate::plugin::repr::RefusalReasonRepr> {
        use crate::plugin::repr::RefusalReasonRepr;
        let function = GroupFunction::GetRefusalReason;
        self.require(function)?;
        self.validate_cleanup_handle(function, device.0)?;
        if !self.event_registry.contains_device(device) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.refuse_lost_device((device.0.raw, device.0.generation), function)?;
        let get = self
            .tables
            .refusal_reason
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::RefusalReason,
                capability: "refusal-reason",
            })?
            .get_refusal_reason
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let record = self.answered(ffi::call_out(
            function,
            RefusalReasonRepr::UNWRITTEN,
            |out| get(device, out),
        ))?;
        // A code nobody defined, a length past the buffer, text that is not UTF-8 or bytes after
        // the text: a backend that does not know what it says. It fences.
        if let Err(error) = record.admit() {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(record)
    }

    fn placement_capabilities(
        &mut self,
        device: DeviceHandle,
    ) -> PluginResult<crate::plugin::repr::PlacementCapabilitiesRepr> {
        let function = GroupFunction::GetPlacementCapabilities;
        let get = self
            .placement_word(function, device)?
            .get_placement_capabilities
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let witness = crate::plugin::repr::PlacementCapabilitiesRepr::UNWRITTEN;
        let report = self.answered(ffi::call_out(function, witness, |out| get(device, out)))?;
        // **Admitted here, and an inadmissible report fences** — the descriptor rule ADR-0031
        // set for the identity report: a zero granule is a backend that does not know its own
        // driver, and a free figure above its total is a report that contradicts itself.
        if let Err(error) = report.admit() {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(report)
    }

    fn cache_encodings(
        &mut self,
        device: DeviceHandle,
    ) -> PluginResult<crate::plugin::repr::CacheEncodingRowRepr> {
        let function = GroupFunction::GetCacheEncodings;
        let get = self
            .placement_word(function, device)?
            .get_cache_encodings
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let witness = crate::plugin::repr::CacheEncodingRowRepr::UNWRITTEN;
        let row = self.answered(ffi::call_out(function, witness, |out| get(device, out)))?;
        if let Err(error) = row.admit() {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(row)
    }

    fn kv_block_bytes(
        &mut self,
        device: DeviceHandle,
        shape: &crate::plugin::repr::ModelShapeRepr,
        key_encoding: u32,
        value_encoding: u32,
    ) -> PluginResult<crate::plugin::repr::KvBlockBytesRepr> {
        use crate::plugin::repr::KvBlockBytesRepr;
        let function = GroupFunction::GetKvBlockBytes;
        let get = self
            .placement_word(function, device)?
            .get_kv_block_bytes
            .ok_or(PluginRefusal::MissingOutput { function })?;
        // **Refused before the backend is reached, with no effect**: a tag this ABI does not define
        // is not an encoding (ADR-0013), and a shape that is not one sizes nothing.
        shape.admit_placement_shape(function)?;
        if !KvBlockBytesRepr::defines(key_encoding) || !KvBlockBytesRepr::defines(value_encoding) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let report = self.answered(ffi::call_out(
            function,
            KvBlockBytesRepr::UNWRITTEN,
            |out| get(device, shape, key_encoding, value_encoding, out),
        ))?;
        if let Err(error) = report.admit(key_encoding, value_encoding, shape.layers) {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(report)
    }

    fn working_set(
        &mut self,
        device: DeviceHandle,
        shape: &crate::plugin::repr::ModelShapeRepr,
        seats: u64,
        positions: u64,
        chunk_tokens: u64,
    ) -> PluginResult<crate::plugin::repr::WorkingSetRepr> {
        use crate::plugin::repr::WorkingSetRepr;
        let function = GroupFunction::WorkingSetBytes;
        let get = self
            .placement_word(function, device)?
            .working_set_bytes
            .ok_or(PluginRefusal::MissingOutput { function })?;
        shape.admit_for(function)?;
        if seats == 0 || positions == 0 || chunk_tokens == 0 {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let report = self.answered(ffi::call_out(function, WorkingSetRepr::UNWRITTEN, |out| {
            get(device, shape, seats, positions, chunk_tokens, out)
        }))?;
        if let Err(error) = report.admit() {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(report)
    }

    fn precision_capabilities(
        &mut self,
        device: DeviceHandle,
    ) -> PluginResult<Vec<crate::plugin::repr::PrecisionCapabilityRepr>> {
        use crate::plugin::repr::{PRECISION_PLAN_MAX_ROLES, PrecisionCapabilityRepr};
        let function = GroupFunction::GetPrecisionCapabilities;
        let get = self
            .precision_word(function, device)?
            .get_precision_capabilities
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let mut rows = [PrecisionCapabilityRepr::UNWRITTEN; PRECISION_PLAN_MAX_ROLES];
        let destination = MutSliceRepr::of(&mut rows);
        let written = self.answered(ffi::call_out_unwitnessed(function, u64::MAX, |written| {
            get(device, destination, written)
        }))?;
        let answered = usize::try_from(written)
            .ok()
            .filter(|count| (1..=PRECISION_PLAN_MAX_ROLES).contains(count))
            .and_then(|count| rows.get(..count));
        match answered {
            Some(answered)
                if crate::plugin::repr::admit_precision_capabilities(answered).is_ok() =>
            {
                Ok(answered.to_vec())
            }
            _ => {
                self.fence_post_callback();
                Err(PluginRefusal::MalformedBuffer { function })
            }
        }
    }

    fn plan_working_set(
        &mut self,
        device: DeviceHandle,
        shape: &crate::plugin::repr::ModelShapeRepr,
        manifest: Option<(&[u8], ContentHashRepr)>,
        metadata: Option<(&[u8], ContentHashRepr)>,
        seats: u64,
        positions: u64,
        plan: &[crate::plugin::repr::PrecisionRoleRepr],
    ) -> PluginResult<crate::plugin::repr::WorkingSetRepr> {
        use crate::plugin::repr::WorkingSetRepr;
        let function = GroupFunction::PlanWorkingSetBytes;
        let get = self
            .precision_word(function, device)?
            .plan_working_set_bytes
            .ok_or(PluginRefusal::MissingOutput { function })?;
        shape.admit_placement_shape(function)?;
        admit_working_set_artifacts(manifest, metadata, function)?;
        if seats == 0 || positions == 0 {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        crate::plugin::repr::admit_precision_plan(plan, function)?;
        let artifact = working_set_artifact(manifest);
        let metadata = working_set_artifact(metadata);
        let descriptor = SliceRepr::of(plan);
        let report = self.answered(ffi::call_out(function, WorkingSetRepr::UNWRITTEN, |out| {
            get(
                device, shape, &artifact, &metadata, seats, positions, descriptor, out,
            )
        }))?;
        if let Err(error) = report.admit() {
            self.fence_post_callback();
            return Err(error);
        }
        self.hold_device_weights(device, &report)?;
        Ok(report)
    }

    fn plan_stage_working_set(
        &mut self,
        device: DeviceHandle,
        shape: &crate::plugin::repr::ModelShapeRepr,
        manifest: Option<(&[u8], ContentHashRepr)>,
        metadata: Option<(&[u8], ContentHashRepr)>,
        seats: u64,
        positions: u64,
        plan: &[crate::plugin::repr::PrecisionRoleRepr],
        stages: &[crate::plugin::repr::DeviceStageRepr],
    ) -> PluginResult<Vec<crate::plugin::repr::WorkingSetRepr>> {
        use crate::plugin::repr::WorkingSetRepr;
        let function = GroupFunction::PlanStageWorkingSet;
        self.require(function)?;
        self.validate_cleanup_handle(function, device.0)?;
        if !self.event_registry.contains_device(device) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.refuse_lost_device((device.0.raw, device.0.generation), function)?;
        let get = self
            .device_span_table()?
            .plan_stage_working_set
            .ok_or(PluginRefusal::MissingOutput { function })?;
        shape.admit_placement_shape(function)?;
        admit_working_set_artifacts(manifest, metadata, function)?;
        if seats == 0 || positions == 0 {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        crate::plugin::repr::admit_precision_plan(plan, function)?;
        crate::plugin::repr::admit_stage_working_set_question(
            device,
            shape.layers,
            stages,
            stages.len(),
        )?;
        for stage in stages {
            if !self.event_registry.contains_device(stage.device) {
                return Err(PluginRefusal::MalformedBuffer { function });
            }
        }
        let mut answers = vec![WorkingSetRepr::UNWRITTEN; stages.len()];
        let artifact = working_set_artifact(manifest);
        let metadata = working_set_artifact(metadata);
        let request = SliceRepr::of(plan);
        let spans = SliceRepr::of(stages);
        let destination = MutSliceRepr::of(&mut answers);
        self.answered(ffi::call(function, || {
            get(
                device,
                shape,
                &artifact,
                &metadata,
                seats,
                positions,
                request,
                spans,
                destination,
            )
        }))?;
        if answers.iter().any(|answer| answer.admit().is_err()) {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        for (stage, answer) in stages.iter().zip(&answers) {
            self.hold_device_weights(stage.device, answer)?;
        }
        Ok(answers)
    }

    fn tensor_placement(
        &mut self,
        device: DeviceHandle,
        shape: &crate::plugin::repr::ModelShapeRepr,
        manifest: &[u8],
        manifest_hash: ContentHashRepr,
        metadata: Option<(&[u8], ContentHashRepr)>,
        query: &crate::plugin::repr::TensorPlacementQueryRepr,
        plan: &[crate::plugin::repr::PrecisionRoleRepr],
    ) -> PluginResult<Vec<crate::plugin::repr::TensorPlacementRepr>> {
        use crate::plugin::repr::{TENSOR_SPAN_MAX_RANKS, TensorPlacementRepr};
        let function = GroupFunction::GetTensorPlacement;
        // The placement words' gate: the capability and the phase, the handle, a device this
        // adapter opened, and the table.
        self.require(function)?;
        self.validate_cleanup_handle(function, device.0)?;
        if !self.event_registry.contains_device(device) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.refuse_lost_device((device.0.raw, device.0.generation), function)?;
        let get = self
            .tensor_span_table()?
            .get_tensor_placement
            .ok_or(PluginRefusal::MissingOutput { function })?;
        admit_tensor_placement_question(shape, manifest, manifest_hash, metadata, query, plan)?;
        let artifact = ArtifactRepr::of(manifest_hash, manifest);
        let metadata = working_set_artifact(metadata);
        let request = SliceRepr::of(plan);
        let mut ranks = [TensorPlacementRepr::UNWRITTEN; TENSOR_SPAN_MAX_RANKS];
        let destination = MutSliceRepr::of(&mut ranks);
        let written = self.answered(ffi::call_out_unwitnessed(function, u64::MAX, |written| {
            get(
                device,
                shape,
                &artifact,
                &metadata,
                query,
                request,
                destination,
                written,
            )
        }))?;
        let answered = usize::try_from(written)
            .ok()
            .and_then(|count| ranks.get(..count));
        match answered {
            Some(answered)
                if crate::plugin::repr::admit_tensor_placement(query, shape.kv_heads, answered)
                    .is_ok() =>
            {
                Ok(answered.to_vec())
            }
            _ => {
                self.fence_post_callback();
                Err(PluginRefusal::MalformedBuffer { function })
            }
        }
    }

    fn streaming_window(
        &mut self,
        device: DeviceHandle,
        shape: &crate::plugin::repr::ModelShapeRepr,
        manifest: &[u8],
        manifest_hash: ContentHashRepr,
        slots: u64,
    ) -> PluginResult<crate::plugin::repr::StreamingWindowRepr> {
        use crate::plugin::repr::StreamingWindowRepr;
        let function = GroupFunction::StreamingWindowBytes;
        // The group's gate, in the placement words' order: the capability and the phase, the
        // handle, that the device is one this adapter opened, and the table.
        self.require(function)?;
        self.validate_cleanup_handle(function, device.0)?;
        if !self.event_registry.contains_device(device) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.refuse_lost_device((device.0.raw, device.0.generation), function)?;
        let get = self
            .tables
            .weight_streaming
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::WeightStreaming,
                capability: "weight-streaming",
            })?
            .streaming_window_bytes
            .ok_or(PluginRefusal::MissingOutput { function })?;
        // **Refused before the backend is reached, with no effect**: a window of no slots stages
        // nothing, a shape that is not one sizes nothing, and a manifest the load could not begin
        // with — none, one past the transport's cap, or a content address that is not canonical —
        // describes no arena.
        shape.admit_placement_shape(function)?;
        admit_window_manifest(manifest, manifest_hash)?;
        if slots == 0 {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let artifact = ArtifactRepr::of(manifest_hash, manifest);
        let report = self.answered(ffi::call_out(
            function,
            StreamingWindowRepr::UNWRITTEN,
            |out| get(device, shape, &artifact, slots, out),
        ))?;
        // Admitted here, and an inadmissible report fences: a window smaller than its slots, or an
        // answer for another slot count, is a backend describing a buffer it will not cut.
        if let Err(error) = report.admit(slots, shape.layers) {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(report)
    }

    fn plan_unit_tiers(
        &mut self,
        device: DeviceHandle,
        shape: &crate::plugin::repr::ModelShapeRepr,
        manifest: &[u8],
        manifest_hash: ContentHashRepr,
        profile: &[u32],
    ) -> PluginResult<crate::plugin::repr::UnitTierPlanRepr> {
        use crate::plugin::repr::UnitTierPlanRepr;
        let function = GroupFunction::PlanUnitTiers;
        // The window word's gate: the capability and the phase, the handle, a device this adapter
        // opened, and the table.
        self.require(function)?;
        self.validate_cleanup_handle(function, device.0)?;
        if !self.event_registry.contains_device(device) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.refuse_lost_device((device.0.raw, device.0.generation), function)?;
        let plan = self
            .tables
            .weight_streaming
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::WeightStreaming,
                capability: "weight-streaming",
            })?
            .plan_unit_tiers
            .ok_or(PluginRefusal::CapabilityWithoutFunction {
                group: crate::plugin::groups::FunctionGroup::WeightStreaming,
                function,
                capability: "unit-tiers",
            })?;
        admit_unit_plan_question(shape, manifest, manifest_hash, profile)?;
        let artifact = ArtifactRepr::of(manifest_hash, manifest);
        let report = self.answered(ffi::call_out(
            function,
            UnitTierPlanRepr::UNWRITTEN,
            |out| plan(device, shape, &artifact, SliceRepr::of(profile), out),
        ))?;
        // A plan for another profile, or one that does not add up, fences: the host would cut its
        // homes from figures the backend will not hold.
        if let Err(error) = report.admit(profile.len()) {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(report)
    }

    fn destroy(&mut self, backend: BackendHandle) -> PluginResult<()> {
        self.require(GroupFunction::Destroy)?;
        if self.probe_owner.is_some() {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::Destroy,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        self.event_registry.can_destroy_backend(backend)?;
        let terminal_fence = self.post_callback_fenced;
        let destroy = self
            .tables
            .core
            .destroy
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::Destroy,
            })?;
        ffi::call(GroupFunction::Destroy, || destroy(backend))?;
        // **Only this backend's records go with it.** Its devices are all closed (the registry
        // refused the destroy otherwise), so every device still open belongs to another live
        // backend of this incarnation, and the records naming one are that backend's, not this
        // one's. With a single backend nothing is open and this retires every record, as it did.
        let registry = &self.event_registry;
        self.device_contexts
            .retain(|key, _| registry.holds_device(*key));
        self.closing_devices
            .retain(|key| registry.holds_device(*key));
        self.model_loads
            .retain(|_, owner| registry.holds_device(owner.device));
        self.load_workspaces
            .retain(|load, _| self.model_loads.contains_key(load));
        self.models
            .retain(|_, owner| registry.holds_device(owner.device));
        self.workspaces
            .retain(|_, owner| registry.holds_device(owner.device));
        self.sealed_loads
            .retain(|_, model| self.models.contains_key(&(model.0.raw, model.0.generation)));
        self.released_models
            .retain(|model| self.models.contains_key(model));
        self.verify_call_rows
            .retain(|model, _| self.models.contains_key(model));
        self.speech_patches
            .retain(|model, _| self.models.contains_key(model));
        self.uncertain_begins
            .retain(|key| registry.holds_device(*key));
        self.uncertain_writes
            .retain(|load| self.model_loads.contains_key(load));
        self.tiers_closed
            .retain(|load| self.model_loads.contains_key(load));
        self.directory_closed
            .retain(|load| self.model_loads.contains_key(load));
        self.disk_ceilings
            .retain(|load, _| self.model_loads.contains_key(load));
        self.unit_homes
            .retain(|load, _| self.model_loads.contains_key(load));
        self.seal_reservations
            .retain(|_, reservation| registry.holds_device(reservation.owner.device));
        self.event_registry.remove_backend(backend);
        self.post_callback_fenced = terminal_fence;
        Ok(())
    }

    fn open_device(
        &mut self,
        backend: BackendHandle,
        physical_device: u64,
        security: SecurityEnvelope,
    ) -> PluginResult<DeviceHandle> {
        self.require(GroupFunction::OpenDevice)?;
        self.event_registry.reserve_device(backend)?;
        Self::reserve_record(
            &mut self.device_contexts,
            MAX_HOST_DEVICE_RECORDS,
            GroupFunction::OpenDevice,
        )?;
        let open = self
            .tables
            .core
            .open_device
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::OpenDevice,
            })?;
        let handle = match ffi::call_out(GroupFunction::OpenDevice, DeviceHandle::NULL, |out| {
            open(backend, physical_device, &security, out)
        }) {
            Ok(handle) => handle,
            Err(error) => {
                if uncertain_backend_outcome(&error) {
                    self.fence_post_callback();
                }
                return Err(error);
            }
        };
        if handle.is_null() || handle.generation() != self.generation {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::OpenDevice,
            });
        }
        let key = (handle.0.raw, handle.0.generation);
        if self.device_contexts.contains_key(&key) {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::OpenDevice,
            });
        }
        self.device_contexts.insert(
            key,
            DeviceContext {
                physical_device,
                security,
                predicates: 0,
            },
        );
        if let Err(error) = self
            .event_registry
            .register_device(handle, backend, security)
        {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(handle)
    }

    fn close_device(&mut self, device: DeviceHandle) -> PluginResult<()> {
        self.require(GroupFunction::CloseDevice)?;
        if !self
            .device_contexts
            .contains_key(&(device.0.raw, device.0.generation))
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::CloseDevice,
            });
        }
        let device_key = (device.0.raw, device.0.generation);
        self.refuse_lost_device(device_key, GroupFunction::CloseDevice)?;
        let active_model_load = self.model_loads.iter().any(|(load, owner)| {
            owner.device == device_key
                && self
                    .load_workspaces
                    .get(load)
                    .and_then(|workspace| {
                        self.workspaces
                            .get(&(workspace.0.raw, workspace.0.generation))
                    })
                    .is_some_and(|workspace| !workspace.released && !workspace.aborted)
        });
        let active_model = self.models.iter().any(|(model, owner)| {
            owner.device == device_key && !self.released_models.contains(model)
        });
        let active_workspace = self.workspaces.values().any(|workspace| {
            workspace.device == device_key && !workspace.released && !workspace.aborted
        });
        if active_model_load || active_model || active_workspace {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::CloseDevice,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        self.event_registry.can_close_device(device)?;
        let close = self
            .tables
            .core
            .close_device
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::CloseDevice,
            })?;
        let key = (device.0.raw, device.0.generation);
        Self::reserve_fence(&mut self.closing_devices, key)?;
        self.closing_devices.insert(key);
        ffi::call(GroupFunction::CloseDevice, || close(device))?;
        self.device_contexts.remove(&key);
        self.closing_devices.remove(&key);
        self.event_registry.remove_device(device);
        self.uncertain_begins.remove(&key);
        self.model_loads.retain(|_, owner| owner.device != key);
        self.load_workspaces
            .retain(|load, _| self.model_loads.contains_key(load));
        self.workspaces.retain(|_, owner| owner.device != key);
        self.uncertain_writes
            .retain(|load| self.model_loads.contains_key(load));
        self.tiers_closed
            .retain(|load| self.model_loads.contains_key(load));
        self.directory_closed
            .retain(|load| self.model_loads.contains_key(load));
        self.disk_ceilings
            .retain(|load, _| self.model_loads.contains_key(load));
        self.unit_homes
            .retain(|load, _| self.model_loads.contains_key(load));
        self.seal_reservations
            .retain(|_, reservation| reservation.owner.device != key);
        self.models.retain(|_, owner| owner.device != key);
        self.sealed_loads
            .retain(|_, model| self.models.contains_key(&(model.0.raw, model.0.generation)));
        self.released_models
            .retain(|model| self.models.contains_key(model));
        self.verify_call_rows
            .retain(|model, _| self.models.contains_key(model));
        self.speech_patches
            .retain(|model, _| self.models.contains_key(model));
        // A graph's load-kind records go with the device's other records (TF-P02-080 S3): kept while
        // their family is live, reclaimed with it once fully released when a table is full
        // (`make_room`), and dropped here at the latest, so a device reopened takes new graph loads.
        self.graph_workspaces
            .retain(|workspace, _| self.workspaces.contains_key(workspace));
        self.graph_models
            .retain(|model| self.models.contains_key(model));
        Ok(())
    }

    fn destroy_queue(&mut self, queue: QueueHandle) -> PluginResult<()> {
        self.require_cleanup(GroupFunction::DestroyQueue)?;
        self.validate_cleanup_handle(GroupFunction::DestroyQueue, queue.0)?;
        self.refuse_lost_parent(EventParent::Queue(queue), GroupFunction::DestroyQueue)?;
        self.event_registry.can_destroy_queue(queue)?;
        let table =
            self.tables
                .queues_events
                .as_ref()?
                .ok_or(PluginRefusal::CapabilityWithoutGroup {
                    group: crate::plugin::groups::FunctionGroup::QueuesEvents,
                    capability: "memory-and-copy",
                })?;
        let destroy = table.destroy_queue.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::DestroyQueue,
        })?;
        let result = self.cleanup_result(ffi::call(GroupFunction::DestroyQueue, || destroy(queue)));
        if result.is_ok() {
            self.event_registry.remove_queue(queue);
        }
        result
    }

    fn query_event(&mut self, event: EventHandle) -> PluginResult<u32> {
        self.require_cleanup(GroupFunction::QueryEvent)?;
        self.validate_cleanup_handle(GroupFunction::QueryEvent, event.0)?;
        self.refuse_lost_event(event, GroupFunction::QueryEvent)?;
        if let Some(value) = self
            .event_registry
            .query(event, GroupFunction::QueryEvent)?
        {
            return Ok(value);
        }
        let table =
            self.tables
                .queues_events
                .as_ref()?
                .ok_or(PluginRefusal::CapabilityWithoutGroup {
                    group: crate::plugin::groups::FunctionGroup::QueuesEvents,
                    capability: "memory-and-copy",
                })?;
        let query = table.query_event.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::QueryEvent,
        })?;
        let value =
            self.cleanup_result(ffi::call_out(GroupFunction::QueryEvent, u32::MAX, |out| {
                query(event, out)
            }))?;
        if value > 1 {
            self.event_registry.mark_event_uncertain(event);
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::QueryEvent,
            });
        }
        Ok(value)
    }

    fn wait_event(&mut self, event: EventHandle, timeout_nanoseconds: u64) -> PluginResult<()> {
        self.wait_event_with(event, timeout_nanoseconds, WaitRetention::KeepTerminal)
    }

    fn wait_event_retiring_front(
        &mut self,
        event: EventHandle,
        timeout_nanoseconds: u64,
    ) -> PluginResult<()> {
        self.wait_event_with(event, timeout_nanoseconds, WaitRetention::RetireWithFront)
    }

    fn cancel_event(&mut self, event: EventHandle) -> PluginResult<()> {
        self.require_cleanup(GroupFunction::CancelEvent)?;
        self.validate_cleanup_handle(GroupFunction::CancelEvent, event.0)?;
        self.refuse_lost_event(event, GroupFunction::CancelEvent)?;
        if self
            .event_registry
            .query(event, GroupFunction::CancelEvent)?
            .is_some()
        {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::CancelEvent,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        let table =
            self.tables
                .queues_events
                .as_ref()?
                .ok_or(PluginRefusal::CapabilityWithoutGroup {
                    group: crate::plugin::groups::FunctionGroup::QueuesEvents,
                    capability: "memory-and-copy",
                })?;
        let cancel = table.cancel_event.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::CancelEvent,
        })?;
        let result = self.cleanup_result(ffi::call(GroupFunction::CancelEvent, || cancel(event)));
        if result.is_ok() {
            self.event_registry.mark_cancel_requested(event)?;
        } else if result.as_ref().is_err_and(uncertain_backend_outcome) {
            self.event_registry.mark_event_uncertain(event);
        }
        result
    }

    fn unload_region(&mut self, executable: ExecutableHandle) -> PluginResult<()> {
        self.require_cleanup(GroupFunction::UnloadRegion)?;
        self.validate_cleanup_handle(GroupFunction::UnloadRegion, executable.0)?;
        self.refuse_lost_parent(
            EventParent::Executable(executable),
            GroupFunction::UnloadRegion,
        )?;
        self.event_registry.can_unload(executable)?;
        let table =
            self.tables
                .executable
                .as_ref()?
                .ok_or(PluginRefusal::CapabilityWithoutGroup {
                    group: crate::plugin::groups::FunctionGroup::Executable,
                    capability: "core-inference(any profile)",
                })?;
        let unload = table.unload_region.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::UnloadRegion,
        })?;
        let result = self.cleanup_result(ffi::call(GroupFunction::UnloadRegion, || {
            unload(executable)
        }));
        if result.is_ok() {
            self.event_registry.remove_executable(executable);
        }
        result
    }

    fn release_state(&mut self, state: StateHandle) -> PluginResult<()> {
        self.require_cleanup(GroupFunction::ReleaseState)?;
        self.validate_cleanup_handle(GroupFunction::ReleaseState, state.0)?;
        self.refuse_lost_parent(EventParent::State(state), GroupFunction::ReleaseState)?;
        self.event_registry.can_release_state(state)?;
        let table = self
            .tables
            .state
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::State,
                capability: "state-binding",
            })?;
        let release = table.release_state.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::ReleaseState,
        })?;
        let result = self.cleanup_result(ffi::call(GroupFunction::ReleaseState, || release(state)));
        if result.is_ok() {
            self.event_registry.remove_state(state);
        }
        result
    }

    fn close_store(&mut self, store: StoreHandle) -> PluginResult<()> {
        self.require_cleanup(GroupFunction::CloseStore)?;
        self.validate_cleanup_handle(GroupFunction::CloseStore, store.0)?;
        if let Some(device) = self.event_registry.device_for_store(store) {
            self.refuse_lost_device(
                (device.0.raw, device.0.generation),
                GroupFunction::CloseStore,
            )?;
        }
        self.event_registry.can_close_store(store)?;
        let table = self.tables.persistent_state.as_ref()?.ok_or(
            PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::PersistentState,
                capability: "persistent-tier",
            },
        )?;
        let close = table.close_store.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::CloseStore,
        })?;
        let result = self.cleanup_result(ffi::call(GroupFunction::CloseStore, || close(store)));
        if result.is_ok() {
            self.event_registry.remove_store(store);
        }
        result
    }

    fn capabilities(&mut self, device: DeviceHandle) -> PluginResult<CapabilityBlobRepr> {
        self.require(GroupFunction::GetCapabilities)?;
        self.refuse_lost_device(
            (device.0.raw, device.0.generation),
            GroupFunction::GetCapabilities,
        )?;
        let get = self
            .tables
            .core
            .get_capabilities
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::GetCapabilities,
            })?;
        let witness = CapabilityBlobRepr {
            struct_size: 0,
            predicates: u64::MAX,
            predicates_high: u64::MAX,
            compliance_scopes: u32::MAX,
            reserved: u32::MAX,
        };
        let blob = ffi::call_out(GroupFunction::GetCapabilities, witness, |out| {
            get(device, out)
        })?;
        if let Some(context) = self
            .device_contexts
            .get_mut(&(device.0.raw, device.0.generation))
        {
            context.predicates = blob.predicate_bits();
        }
        Ok(blob)
    }

    fn health(&mut self, device: DeviceHandle) -> PluginResult<HealthRepr> {
        self.require(GroupFunction::Health)?;
        self.refuse_lost_device((device.0.raw, device.0.generation), GroupFunction::Health)?;
        let health = self
            .tables
            .telemetry_health
            .health
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::Health,
            })?;
        let witness = HealthRepr {
            struct_size: 0,
            healthy: u32::MAX,
            incarnation: u64::MAX,
            reset_count: u64::MAX,
        };
        ffi::call_out(GroupFunction::Health, witness, |out| health(device, out))
    }

    fn wrong_answer_declaration(
        &mut self,
        device: DeviceHandle,
    ) -> PluginResult<WrongAnswerDeclaration> {
        self.require(GroupFunction::WrongAnswerProbes)?;
        let declare = self.tables.telemetry_health.wrong_answer_probes.ok_or(
            PluginRefusal::MissingOutput {
                function: GroupFunction::WrongAnswerProbes,
            },
        )?;
        // Lent for the duration of the call and owned here, the way `copy_to_host`'s destination is.
        let mut names = vec![0_u8; WrongAnswerDeclarationRepr::MAX_NAME_BYTES];
        let report = {
            let descriptor = MutSliceRepr::of(&mut names);
            ffi::call_out(
                GroupFunction::WrongAnswerProbes,
                WrongAnswerDeclarationRepr::witness(),
                |out| declare(device, descriptor, out),
            )?
        };
        let written =
            names
                .get(..report.name_bytes)
                .ok_or(PluginRefusal::WrongAnswerNamesTooLong {
                    required: report.name_bytes,
                    limit: WrongAnswerDeclarationRepr::MAX_NAME_BYTES,
                })?;
        WrongAnswerDeclaration::read(&report, written)
    }

    fn alloc(&mut self, device: DeviceHandle, bytes: u64) -> PluginResult<u64> {
        self.require(GroupFunction::Alloc)?;
        self.refuse_lost_device((device.0.raw, device.0.generation), GroupFunction::Alloc)?;
        self.event_registry.reserve_allocation(device)?;
        let alloc = self.memory()?.alloc.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::Alloc,
        })?;
        // Witness zero: an allocation identifier of zero is the null allocation and no plugin may
        // answer with it, so it is a value the plugin cannot plausibly write.
        let value =
            match ffi::call_out(GroupFunction::Alloc, 0_u64, |out| alloc(device, bytes, out)) {
                Ok(value) => value,
                Err(error) => {
                    if uncertain_backend_outcome(&error) {
                        self.fence_post_callback();
                    }
                    return Err(error);
                }
            };
        if value == 0 {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::Alloc,
            });
        }
        if let Err(error) = self.event_registry.register_allocation(device, value) {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(value)
    }

    fn set_lifecycle_phase(
        &mut self,
        backend: BackendHandle,
        phase: LifecyclePhase,
    ) -> PluginResult<()> {
        self.require(GroupFunction::SetLifecyclePhase)?;
        if self.lifecycle.is_none() {
            if self.local_phase.next() != Some(phase) {
                return Err(PluginRefusal::LifecycleOutOfOrder {
                    from: self.local_phase,
                    to: phase,
                });
            }
            if self.probe_owner.is_some()
                && matches!(
                    phase,
                    LifecyclePhase::Quiesced | LifecyclePhase::Released | LifecyclePhase::Detached
                )
            {
                return Err(PluginRefusal::PluginRefused {
                    function: GroupFunction::SetLifecyclePhase,
                    status: crate::plugin::status::Status::BUSY,
                });
            }
        }
        let set = self
            .tables
            .core
            .set_lifecycle_phase
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::SetLifecyclePhase,
            })?;
        let result = ffi::call(GroupFunction::SetLifecyclePhase, || {
            set(backend, phase.as_repr())
        });
        match &result {
            Ok(()) => {
                if self.lifecycle.is_none() {
                    self.local_phase = phase;
                }
            }
            // A panic, an undefined status or a lost device says nothing about whether the plugin
            // applied the phase. Keeping the mirror would leave the backend refusing every later
            // step on a guess, so the adapter is fenced as lost instead. A defined refusal is the
            // plugin's own answer that nothing moved, and the mirror stays where it is.
            Err(error) if uncertain_backend_outcome(error) => self.fence_post_callback(),
            Err(_) => {}
        }
        result
    }

    fn free(&mut self, device: DeviceHandle, allocation: u64) -> PluginResult<()> {
        self.require(GroupFunction::Free)?;
        self.refuse_lost_device((device.0.raw, device.0.generation), GroupFunction::Free)?;
        self.event_registry.can_free(device, allocation)?;
        let free = self.memory()?.free.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::Free,
        })?;
        let result = ffi::call(GroupFunction::Free, || free(device, allocation));
        if result.is_ok() {
            self.event_registry.remove_allocation(device, allocation);
        }
        result
    }

    fn copy_from_host(
        &mut self,
        device: DeviceHandle,
        allocation: u64,
        offset: u64,
        source: &[u8],
    ) -> PluginResult<EventHandle> {
        self.require(GroupFunction::CopyFromHost)?;
        self.refuse_lost_device(
            (device.0.raw, device.0.generation),
            GroupFunction::CopyFromHost,
        )?;
        if allocation == 0 || source.is_empty() {
            return Err(PluginRefusal::ExecutionCopyOutOfRange {
                allocation,
                offset,
                length: source.len() as u64,
                allocation_length: 0,
            });
        }
        let key = EventAllocationKey { device, allocation };
        let copy = self
            .memory()?
            .copy_from_host
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::CopyFromHost,
            })?;
        let reservation = self.event_registry.reserve_event(
            EventParent::Allocation(key),
            self.event_security(device),
            AllocationDependencies::Exact(vec![key]),
            None,
            GroupFunction::CopyFromHost,
        )?;
        let descriptor = SliceRepr::of(source);
        match ffi::call_out(GroupFunction::CopyFromHost, EventHandle::NULL, |out| {
            copy(device, allocation, offset, descriptor, out)
        }) {
            Ok(event) => match self.event_registry.complete_event(
                reservation,
                event,
                None,
                GroupFunction::CopyFromHost,
            ) {
                Ok(EventCompletion::Inserted(event) | EventCompletion::Duplicate(event, _)) => {
                    Ok(event)
                }
                Err(error) => self.event_error(reservation, error, true),
            },
            Err(error) => self.event_error(
                reservation,
                error.clone(),
                uncertain_backend_outcome(&error),
            ),
        }
    }

    fn copy_to_host(
        &mut self,
        device: DeviceHandle,
        allocation: u64,
        offset: u64,
        destination: &mut [u8],
    ) -> PluginResult<EventHandle> {
        self.require(GroupFunction::CopyToHost)?;
        self.refuse_lost_device(
            (device.0.raw, device.0.generation),
            GroupFunction::CopyToHost,
        )?;
        if allocation == 0 || destination.is_empty() {
            return Err(PluginRefusal::ExecutionCopyOutOfRange {
                allocation,
                offset,
                length: destination.len() as u64,
                allocation_length: 0,
            });
        }
        let key = EventAllocationKey { device, allocation };
        let copy = self
            .memory()?
            .copy_to_host
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::CopyToHost,
            })?;
        let reservation = self.event_registry.reserve_event(
            EventParent::Allocation(key),
            self.event_security(device),
            AllocationDependencies::Exact(vec![key]),
            None,
            GroupFunction::CopyToHost,
        )?;
        let descriptor = MutSliceRepr::of(destination);
        match ffi::call_out(GroupFunction::CopyToHost, EventHandle::NULL, |out| {
            copy(device, allocation, offset, descriptor, out)
        }) {
            Ok(event) => match self.event_registry.complete_event(
                reservation,
                event,
                None,
                GroupFunction::CopyToHost,
            ) {
                Ok(EventCompletion::Inserted(event) | EventCompletion::Duplicate(event, _)) => {
                    Ok(event)
                }
                Err(error) => self.event_error(reservation, error, true),
            },
            Err(error) => self.event_error(
                reservation,
                error.clone(),
                uncertain_backend_outcome(&error),
            ),
        }
    }

    fn create_queue(&mut self, device: DeviceHandle, kind: u32) -> PluginResult<QueueHandle> {
        self.require(GroupFunction::CreateQueue)?;
        self.refuse_lost_device(
            (device.0.raw, device.0.generation),
            GroupFunction::CreateQueue,
        )?;
        self.event_registry.reserve_queue(device)?;
        let table =
            self.tables
                .queues_events
                .as_ref()?
                .ok_or(PluginRefusal::CapabilityWithoutGroup {
                    group: crate::plugin::groups::FunctionGroup::QueuesEvents,
                    capability: "memory-and-copy",
                })?;
        let create = table.create_queue.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::CreateQueue,
        })?;
        let queue = match ffi::call_out(GroupFunction::CreateQueue, QueueHandle::NULL, |out| {
            create(device, kind, out)
        }) {
            Ok(queue) => queue,
            Err(error) => {
                if uncertain_backend_outcome(&error) {
                    self.fence_post_callback();
                }
                return Err(error);
            }
        };
        if queue.is_null() || queue.generation() != self.generation {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::CreateQueue,
            });
        }
        if let Err(error) = self.event_registry.register_queue(queue, device) {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(queue)
    }

    fn submit(
        &mut self,
        queue: QueueHandle,
        identity: &BackendSubmitIdentity,
        state_read_leases: &[u64],
    ) -> PluginResult<EventHandle> {
        self.require(GroupFunction::Submit)?;
        let device = self
            .event_registry
            .device_for_parent(EventParent::Queue(queue))
            .ok_or(PluginRefusal::MalformedBuffer {
                function: GroupFunction::Submit,
            })?;
        self.refuse_lost_device((device.0.raw, device.0.generation), GroupFunction::Submit)?;
        let snapshot = IdentitySnapshot::new(identity, state_read_leases, GroupFunction::Submit)?;
        if identity.security != self.event_security(device) {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::Submit,
                status: crate::plugin::status::Status::DENIED,
            });
        }
        let dedupe = DedupeIdentity::Submit(snapshot);
        if self.event_registry.terminal_duplicate(
            EventParent::Queue(queue),
            self.event_security(device),
            &dedupe,
        ) {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::Submit,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        if let Some((event, _)) = self
            .event_registry
            .live_duplicate(EventParent::Queue(queue), &dedupe)
        {
            return Ok(event);
        }
        let reservation = self.event_registry.reserve_event(
            EventParent::Queue(queue),
            self.event_security(device),
            AllocationDependencies::Device(device),
            Some(dedupe),
            GroupFunction::Submit,
        )?;
        let table = match self.tables.queues_events.as_ref().and_then(|table| {
            table.ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::QueuesEvents,
                capability: "memory-and-copy",
            })
        }) {
            Ok(table) => table,
            Err(error) => return self.event_error(reservation, error, false),
        };
        let submit = match table.submit.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::Submit,
        }) {
            Ok(submit) => submit,
            Err(error) => return self.event_error(reservation, error, false),
        };
        let mut identity = *identity;
        identity.state_read_lease_ids = SliceRepr::of(state_read_leases);
        match ffi::call_out(GroupFunction::Submit, EventHandle::NULL, |out| {
            submit(queue, &identity, out)
        }) {
            Ok(event) => match self.event_registry.complete_event(
                reservation,
                event,
                None,
                GroupFunction::Submit,
            ) {
                Ok(EventCompletion::Inserted(event) | EventCompletion::Duplicate(event, _)) => {
                    Ok(event)
                }
                Err(error) => self.event_error(reservation, error, true),
            },
            Err(error) => self.event_error(
                reservation,
                error.clone(),
                uncertain_backend_outcome(&error),
            ),
        }
    }

    fn compile_region(
        &mut self,
        device: DeviceHandle,
        artifact: &ArtifactRepr,
    ) -> PluginResult<ExecutableHandle> {
        self.require(GroupFunction::CompileRegion)?;
        self.refuse_lost_device(
            (device.0.raw, device.0.generation),
            GroupFunction::CompileRegion,
        )?;
        self.event_registry.reserve_executable(device)?;
        let table =
            self.tables
                .executable
                .as_ref()?
                .ok_or(PluginRefusal::CapabilityWithoutGroup {
                    group: crate::plugin::groups::FunctionGroup::Executable,
                    capability: "core-inference(any profile)",
                })?;
        let compile = table.compile_region.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::CompileRegion,
        })?;
        let executable = match ffi::call_out(
            GroupFunction::CompileRegion,
            ExecutableHandle::NULL,
            |out| compile(device, artifact, out),
        ) {
            Ok(executable) => executable,
            Err(error) => {
                if uncertain_backend_outcome(&error) {
                    self.fence_post_callback();
                }
                return Err(error);
            }
        };
        if executable.is_null() || executable.generation() != self.generation {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::CompileRegion,
            });
        }
        if let Err(error) = self.event_registry.register_executable(executable, device) {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(executable)
    }

    fn bind(
        &mut self,
        executable: ExecutableHandle,
        info: &BindInfoRepr,
        allocations: &[ExecutionBufferRepr],
    ) -> PluginResult<()> {
        self.require(GroupFunction::Bind)?;
        self.refuse_lost_parent(EventParent::Executable(executable), GroupFunction::Bind)?;
        let mut info = *info;
        info.allocations = SliceRepr::of(allocations);
        // The check is on this side, before the call: a plugin cannot be relied on to refuse a
        // bind that carries what a bind may not carry.
        let request = crate::plugin::binding::BindRequest::admit(&info)?;
        let table =
            self.tables
                .executable
                .as_ref()?
                .ok_or(PluginRefusal::CapabilityWithoutGroup {
                    group: crate::plugin::groups::FunctionGroup::Executable,
                    capability: "core-inference(any profile)",
                })?;
        let bind = table.bind.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::Bind,
        })?;
        let info = *request.info();
        ffi::call(GroupFunction::Bind, || bind(executable, &info))
    }

    fn execute(
        &mut self,
        executable: ExecutableHandle,
        info: &ExecuteInfoRepr,
        preconditions: &[StateRepresentationRequirementRepr],
        publication_contracts: &[ContentHashRepr],
        state_read_leases: &[u64],
        buffers: ExecutionBuffers<'_>,
    ) -> PluginResult<ExecuteResultRepr> {
        let mut leg = crate::hot_trace::Span::inner();
        self.require(GroupFunction::Execute)?;
        let device = self
            .event_registry
            .device_for_parent(EventParent::Executable(executable))
            .ok_or(PluginRefusal::MalformedBuffer {
                function: GroupFunction::Execute,
            })?;
        self.refuse_lost_device((device.0.raw, device.0.generation), GroupFunction::Execute)?;
        let mut info = *info;
        if info.identity.state_read_lease_ids.len != state_read_leases.len() {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::Execute,
            });
        }
        info.identity.state_read_lease_ids = SliceRepr::of(state_read_leases);
        info.exact_preconditions = SliceRepr::of(preconditions);
        info.publication_contracts = SliceRepr::of(publication_contracts);
        info.inputs = SliceRepr::of(buffers.inputs);
        info.outputs = SliceRepr::of(buffers.outputs);
        let request = crate::plugin::binding::ExecuteRequest::admit(&info)?;
        if info.identity.security != self.event_security(device) {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::Execute,
                status: crate::plugin::status::Status::DENIED,
            });
        }
        let _ = leg.lap(crate::hot_trace::Point::HostingExecutePreamble);
        let dedupe = DedupeIdentity::execute(
            &info,
            state_read_leases,
            preconditions,
            publication_contracts,
            buffers.inputs,
            buffers.outputs,
        )?;
        let parent = EventParent::Executable(executable);
        if let Some((_, Some(result))) = self.event_registry.live_duplicate(parent, &dedupe) {
            return Ok(result);
        }
        if self
            .event_registry
            .terminal_duplicate(parent, self.event_security(device), &dedupe)
        {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::Execute,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        let _ = leg.lap(crate::hot_trace::Point::HostingExecuteDedupe);
        let mut allocations = Vec::with_capacity(buffers.inputs.len() + buffers.outputs.len());
        allocations.extend(buffers.inputs.iter().map(|buffer| EventAllocationKey {
            device,
            allocation: buffer.allocation,
        }));
        allocations.extend(buffers.outputs.iter().map(|buffer| EventAllocationKey {
            device,
            allocation: buffer.allocation,
        }));
        allocations.sort_unstable_by_key(|key| key.allocation);
        allocations.dedup();
        let reservation = self.event_registry.reserve_event(
            parent,
            self.event_security(device),
            AllocationDependencies::Exact(allocations),
            Some(dedupe),
            GroupFunction::Execute,
        )?;
        let _ = leg.lap(crate::hot_trace::Point::HostingExecuteReserve);
        let table = match self.tables.executable.as_ref().and_then(|table| {
            table.ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::Executable,
                capability: "core-inference(any profile)",
            })
        }) {
            Ok(table) => table,
            Err(error) => return self.event_error(reservation, error, false),
        };
        let execute = match table.execute.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::Execute,
        }) {
            Ok(execute) => execute,
            Err(error) => return self.event_error(reservation, error, false),
        };
        let result = match ffi::call_out(
            GroupFunction::Execute,
            ExecuteResultRepr::unwritten(),
            |out| execute(executable, &info, out),
        ) {
            Ok(result) => result,
            Err(error) => {
                return self.event_error(
                    reservation,
                    error.clone(),
                    uncertain_backend_outcome(&error),
                );
            }
        };
        let mut leg = crate::hot_trace::Span::inner();
        if let Err(error) = info.identity.security.unchanged(result.observed_security) {
            return self.event_error(reservation, error, true);
        }
        if let Err(error) = request.confirm_outputs(&result, buffers.offered_output_bytes()) {
            return self.event_error(reservation, error, true);
        }
        let completion = self.event_registry.complete_event(
            reservation,
            result.event,
            Some(result),
            GroupFunction::Execute,
        );
        let _ = leg.lap(crate::hot_trace::Point::HostingExecuteComplete);
        match completion {
            Ok(EventCompletion::Inserted(_)) => Ok(result),
            Ok(EventCompletion::Duplicate(_, Some(original))) => Ok(original),
            Ok(EventCompletion::Duplicate(_, None)) => Ok(result),
            Err(error) => self.event_error(reservation, error, true),
        }
    }

    fn materialize_state(
        &mut self,
        device: DeviceHandle,
        requirement: StateRepresentationRequirementRepr,
    ) -> PluginResult<StateHandle> {
        self.require(GroupFunction::MaterializeState)?;
        self.refuse_lost_device(
            (device.0.raw, device.0.generation),
            GroupFunction::MaterializeState,
        )?;
        self.event_registry.reserve_state(device)?;
        let table = self
            .tables
            .state
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::State,
                capability: "state-binding",
            })?;
        let materialize = table
            .materialize_state
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::MaterializeState,
            })?;
        let state = match ffi::call_out(GroupFunction::MaterializeState, StateHandle::NULL, |out| {
            materialize(device, &requirement, out)
        }) {
            Ok(state) => state,
            Err(error) => {
                if uncertain_backend_outcome(&error) {
                    self.fence_post_callback();
                }
                return Err(error);
            }
        };
        if state.is_null() || state.generation() != self.generation {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::MaterializeState,
            });
        }
        if let Err(error) = self.event_registry.register_state(state, device) {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(state)
    }

    fn maintenance_commit(
        &mut self,
        state: StateHandle,
        info: &MaintenanceCommitInfoRepr,
        transitions: &[StateTransitionRepr],
    ) -> PluginResult<EventHandle> {
        self.require(GroupFunction::MaintenanceCommit)?;
        let device = self
            .event_registry
            .device_for_parent(EventParent::State(state))
            .ok_or(PluginRefusal::MalformedBuffer {
                function: GroupFunction::MaintenanceCommit,
            })?;
        if info.security != self.event_security(device) {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::MaintenanceCommit,
                status: crate::plugin::status::Status::DENIED,
            });
        }
        let reservation = self.event_registry.reserve_event(
            EventParent::State(state),
            self.event_security(device),
            AllocationDependencies::Device(device),
            None,
            GroupFunction::MaintenanceCommit,
        )?;
        let table = match self.tables.state.as_ref() {
            Ok(Some(table)) => table,
            Ok(None) => {
                return self.event_error(
                    reservation,
                    PluginRefusal::CapabilityWithoutGroup {
                        group: crate::plugin::groups::FunctionGroup::State,
                        capability: "state-binding",
                    },
                    false,
                );
            }
            Err(error) => return self.event_error(reservation, error, false),
        };
        let commit = match table
            .maintenance_commit
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::MaintenanceCommit,
            }) {
            Ok(commit) => commit,
            Err(error) => return self.event_error(reservation, error, false),
        };
        let mut info = *info;
        info.transitions = SliceRepr::of(transitions);
        match ffi::call_out(GroupFunction::MaintenanceCommit, EventHandle::NULL, |out| {
            commit(state, &info, out)
        }) {
            Ok(event) => match self.event_registry.complete_event(
                reservation,
                event,
                None,
                GroupFunction::MaintenanceCommit,
            ) {
                Ok(EventCompletion::Inserted(event) | EventCompletion::Duplicate(event, _)) => {
                    Ok(event)
                }
                Err(error) => self.event_error(reservation, error, true),
            },
            Err(error) => self.event_error(
                reservation,
                error.clone(),
                uncertain_backend_outcome(&error),
            ),
        }
    }

    fn prefetch_blocks(
        &mut self,
        state: StateHandle,
        range: BlockRangeRepr,
    ) -> PluginResult<AsyncStateOutcome> {
        self.require(GroupFunction::PrefetchBlocks)?;
        let device = self
            .event_registry
            .device_for_parent(EventParent::State(state))
            .ok_or(PluginRefusal::MalformedBuffer {
                function: GroupFunction::PrefetchBlocks,
            })?;
        let reservation = self.event_registry.reserve_event(
            EventParent::State(state),
            self.event_security(device),
            AllocationDependencies::Device(device),
            None,
            GroupFunction::PrefetchBlocks,
        )?;
        let table = match self.tables.state_tiering.as_ref() {
            Ok(Some(table)) => table,
            Ok(None) => {
                return self.event_error(
                    reservation,
                    PluginRefusal::CapabilityWithoutGroup {
                        group: crate::plugin::groups::FunctionGroup::StateTiering,
                        capability: "state-tiering",
                    },
                    false,
                );
            }
            Err(error) => return self.event_error(reservation, error, false),
        };
        let prefetch = match table.prefetch_blocks.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::PrefetchBlocks,
        }) {
            Ok(prefetch) => prefetch,
            Err(error) => return self.event_error(reservation, error, false),
        };
        let witness = crate::plugin::api::AsyncStateResultRepr {
            struct_size: 0,
            event: EventHandle::NULL,
            block_replica_leases: SliceRepr::empty(),
            representation_generation_lease: 0,
        };
        let result =
            match ffi::call_out_unwitnessed(GroupFunction::PrefetchBlocks, witness, |out| {
                prefetch(state, &range, out)
            }) {
                Ok(result) => result,
                Err(error) => {
                    return self.event_error(
                        reservation,
                        error.clone(),
                        uncertain_backend_outcome(&error),
                    );
                }
            };
        let leases =
            match ffi::read_slice(GroupFunction::PrefetchBlocks, result.block_replica_leases) {
                Ok(leases) => leases,
                Err(error) => return self.event_error(reservation, error, true),
            };
        let outcome = AsyncStateOutcome {
            event: result.event,
            block_replica_leases: leases,
            representation_generation_lease: result.representation_generation_lease,
        };
        let outcome = match outcome.admit() {
            Ok(outcome) => outcome,
            Err(error) => return self.event_error(reservation, error, true),
        };
        match self.event_registry.complete_event(
            reservation,
            outcome.event,
            None,
            GroupFunction::PrefetchBlocks,
        ) {
            Ok(EventCompletion::Inserted(_) | EventCompletion::Duplicate(_, _)) => Ok(outcome),
            Err(error) => self.event_error(reservation, error, true),
        }
    }

    fn open_store(&mut self, device: DeviceHandle, store: u64) -> PluginResult<StoreHandle> {
        self.require(GroupFunction::OpenStore)?;
        self.refuse_lost_device(
            (device.0.raw, device.0.generation),
            GroupFunction::OpenStore,
        )?;
        self.event_registry.reserve_store(device)?;
        let table = self.tables.persistent_state.as_ref()?.ok_or(
            PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::PersistentState,
                capability: "persistent-tier",
            },
        )?;
        let open = table.open_store.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::OpenStore,
        })?;
        let handle = match ffi::call_out(GroupFunction::OpenStore, StoreHandle::NULL, |out| {
            open(device, store, out)
        }) {
            Ok(handle) => handle,
            Err(error) => {
                if uncertain_backend_outcome(&error) {
                    self.fence_post_callback();
                }
                return Err(error);
            }
        };
        if handle.is_null() || handle.generation() != self.generation {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::OpenStore,
            });
        }
        if let Err(error) = self.event_registry.register_store(handle, device) {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(handle)
    }

    fn durability_proof(
        &mut self,
        store: StoreHandle,
        manifest: ContentHashRepr,
    ) -> PluginResult<DurabilityProofRepr> {
        self.require(GroupFunction::DurabilityProof)?;
        let table = self.tables.persistent_state.as_ref()?.ok_or(
            PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::PersistentState,
                capability: "persistent-tier",
            },
        )?;
        let proof = table.durability_proof.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::DurabilityProof,
        })?;
        let witness = DurabilityProofRepr {
            manifest_hash: ContentHashRepr::ZERO,
            proof: ContentHashRepr::ZERO,
            durability_class: u32::MAX,
            is_present: u32::MAX,
        };
        let answer = ffi::call_out(GroupFunction::DurabilityProof, witness, |out| {
            proof(store, &manifest, out)
        })?;
        // A write that succeeded is not a proof. Both halves are checked here rather than at the
        // call site, because "the call returned ok" is exactly the mistake this rule is about.
        if answer.is_present == 0 {
            return Err(PluginRefusal::DurabilityProofMissing);
        }
        if answer.manifest_hash != manifest {
            return Err(PluginRefusal::DurabilityProofForAnotherManifest);
        }
        Ok(answer)
    }

    fn recovery_position(
        &mut self,
        backend: BackendHandle,
    ) -> PluginResult<RecoveryDomainPositionRepr> {
        self.require(GroupFunction::GetRecoveryPosition)?;
        let table = self.tables.attempt_recovery.as_ref()?.ok_or(
            PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::AttemptRecovery,
                capability: "durable-attempt-query",
            },
        )?;
        let position = table
            .get_recovery_position
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::GetRecoveryPosition,
            })?;
        let witness = RecoveryDomainPositionRepr {
            domain: 0,
            sequence: u64::MAX,
            micros_since_domain_epoch: u64::MAX,
            attestation: ContentHashRepr::ZERO,
            is_attested: u32::MAX,
            takeover_semantics: u32::MAX,
        };
        let answer = ffi::call_out(GroupFunction::GetRecoveryPosition, witness, |out| {
            position(backend, out)
        })?;
        // The rule chapter 34 states in one sentence: a process clock reading does not cross as a
        // time. It cannot be detected by looking at the number, so what is required is the
        // attestation, and a position without one is refused rather than used.
        if answer.is_attested == 0 {
            return Err(PluginRefusal::ProcessClockAcrossBoundary);
        }
        // And the takeover semantics the position carries is a declared value, not a field nobody
        // reads: the witness above sets it to `u32::MAX`, so a plugin that never wrote it is
        // refused rather than read as "portable".
        RecoveryDomainPositionRepr::admit_takeover_semantics(answer.takeover_semantics)?;
        Ok(answer)
    }

    fn recoverable_incarnations(&mut self, backend: BackendHandle) -> PluginResult<Vec<u64>> {
        self.require(GroupFunction::GetRecoverableIncarnations)?;
        let table = self.tables.attempt_recovery.as_ref()?.ok_or(
            PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::AttemptRecovery,
                capability: "durable-attempt-query",
            },
        )?;
        let list = table
            .get_recoverable_incarnations
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::GetRecoverableIncarnations,
            })?;
        let free = table
            .free_recoverable_incarnations
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::FreeRecoverableIncarnations,
            })?;
        let slice = ffi::call_out_unwitnessed(
            GroupFunction::GetRecoverableIncarnations,
            SliceRepr::<u64>::empty(),
            |out| list(backend, out),
        )?;
        let values = ffi::read_slice(GroupFunction::GetRecoverableIncarnations, slice)?;
        ffi::call(GroupFunction::FreeRecoverableIncarnations, || {
            free(backend, slice)
        })?;
        Ok(values)
    }

    fn operation_capability(
        &mut self,
        backend: BackendHandle,
        operation_kind: u32,
    ) -> PluginResult<AttemptRecoveryOperationCapabilityRepr> {
        self.require(GroupFunction::GetOperationCapability)?;
        let table = self.tables.attempt_recovery.as_ref()?.ok_or(
            PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::AttemptRecovery,
                capability: "durable-attempt-query",
            },
        )?;
        let capability = table
            .get_operation_capability
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::GetOperationCapability,
            })?;
        let witness = AttemptRecoveryOperationCapabilityRepr {
            operation_kind: u32::MAX,
            level: u32::MAX,
            in_flight_lease_millis: u64::MAX,
            max_resolution_millis: u64::MAX,
            has_in_flight_lease: u32::MAX,
            has_max_resolution: u32::MAX,
        };
        ffi::call_out(GroupFunction::GetOperationCapability, witness, |out| {
            capability(backend, operation_kind, out)
        })
    }

    fn query_attempt_status(
        &mut self,
        backend: BackendHandle,
        key: &OperationAttemptKeyRepr,
    ) -> PluginResult<BackendAttemptStatusRepr> {
        self.require(GroupFunction::QueryAttemptStatus)?;
        let table = self.tables.attempt_recovery.as_ref()?.ok_or(
            PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::AttemptRecovery,
                capability: "durable-attempt-query",
            },
        )?;
        let query = table
            .query_attempt_status
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::QueryAttemptStatus,
            })?;
        let witness = BackendAttemptStatusRepr {
            tag: u32::MAX,
            result_hash: ContentHashRepr::ZERO,
            start_record: ContentHashRepr::ZERO,
            resolution_deadline_micros: u64::MAX,
        };
        let key = *key;
        let answer = ffi::call_out(GroupFunction::QueryAttemptStatus, witness, |out| {
            query(backend, &key, out)
        })?;
        BackendAttemptStatusRepr::admit_tag(answer.tag)?;
        Ok(answer)
    }

    fn dispatch_deduplicated(
        &mut self,
        backend: BackendHandle,
        key: &OperationAttemptKeyRepr,
        identity: &BackendSubmitIdentity,
        state_read_leases: &[u64],
    ) -> PluginResult<EventHandle> {
        self.require(GroupFunction::DispatchDeduplicated)?;
        self.admit_dedupe_kind(backend, key.operation_kind)?;
        let snapshot = IdentitySnapshot::new(
            identity,
            state_read_leases,
            GroupFunction::DispatchDeduplicated,
        )?;
        if identity.security
            != self
                .event_registry
                .security_for_parent(EventParent::Backend(backend))
                .ok_or(PluginRefusal::MalformedBuffer {
                    function: GroupFunction::DispatchDeduplicated,
                })?
        {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::DispatchDeduplicated,
                status: crate::plugin::status::Status::DENIED,
            });
        }
        let dedupe = DedupeIdentity::Dispatch {
            key: *key,
            identity: snapshot,
        };
        if self.event_registry.terminal_duplicate(
            EventParent::Backend(backend),
            identity.security,
            &dedupe,
        ) {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::DispatchDeduplicated,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        if let Some((event, _)) = self
            .event_registry
            .live_duplicate(EventParent::Backend(backend), &dedupe)
        {
            return Ok(event);
        }
        let reservation = self.event_registry.reserve_event(
            EventParent::Backend(backend),
            identity.security,
            AllocationDependencies::Backend(backend),
            Some(dedupe),
            GroupFunction::DispatchDeduplicated,
        )?;
        let table = match self.tables.attempt_recovery.as_ref() {
            Ok(Some(table)) => table,
            Ok(None) => {
                return self.event_error(
                    reservation,
                    PluginRefusal::CapabilityWithoutGroup {
                        group: crate::plugin::groups::FunctionGroup::AttemptRecovery,
                        capability: "durable-attempt-query",
                    },
                    false,
                );
            }
            Err(error) => return self.event_error(reservation, error, false),
        };
        let dispatch = match table
            .dispatch_deduplicated
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::DispatchDeduplicated,
            }) {
            Ok(dispatch) => dispatch,
            Err(error) => return self.event_error(reservation, error, false),
        };
        let mut identity = *identity;
        identity.state_read_lease_ids = SliceRepr::of(state_read_leases);
        match ffi::call_out(
            GroupFunction::DispatchDeduplicated,
            EventHandle::NULL,
            |out| dispatch(backend, key, &identity, out),
        ) {
            Ok(event) => match self.event_registry.complete_event(
                reservation,
                event,
                None,
                GroupFunction::DispatchDeduplicated,
            ) {
                Ok(EventCompletion::Inserted(event) | EventCompletion::Duplicate(event, _)) => {
                    Ok(event)
                }
                Err(error) => self.event_error(reservation, error, true),
            },
            Err(error) => self.event_error(
                reservation,
                error.clone(),
                uncertain_backend_outcome(&error),
            ),
        }
    }
}

/// **Whether `function` names its seats by its entries** (a batched step, prefill, verify, draft or commit), its
/// context's slot naming only the workspace.
const fn names_seats_by_entries(function: GroupFunction) -> bool {
    matches!(
        function,
        GroupFunction::StepRows
            | GroupFunction::VerifyRows
            | GroupFunction::PrefillRows
            | GroupFunction::StepGreedy
            | GroupFunction::PrefillGreedy
            | GroupFunction::VerifyGreedy
            | GroupFunction::StepSampled
            | GroupFunction::VerifySampled
            | GroupFunction::VerifySpeculative
            | GroupFunction::DecodeBatched
            | GroupFunction::EnqueueStepRows
            | GroupFunction::EnqueueStepGreedy
            | GroupFunction::CommitVerified
            | GroupFunction::Draft
            | GroupFunction::DraftSampled
            | GroupFunction::StepSpeechRows
            | GroupFunction::PrefillSpeech
    )
}

/// **A move in flight on the in-process adapter** (ABI 54): what its poll and collect are held to, the seat it holds
/// pending and the handle it holds.
#[derive(Clone, Debug)]
struct TransferTicket {
    kind: u32,
    image_bytes: u64,
    workspace: WorkspaceHandle,
    slot: Option<u32>,
    handle: Option<u64>,
    positions: u64,
    segments: Vec<crate::plugin::repr::TransferSegmentRepr>,
    /// Where the move's window starts in the image (ABI 55; zero for a whole image).
    offset: u64,
    /// A group 43 seat image's move (`enqueue_*_seat`), not a prefix handle's: the windows of one import chain are all of
    /// one word (ABI 60).
    seat_image: bool,
}

impl TransferTicket {
    /// The ticket of a window starting at `offset`.
    fn at(mut self, offset: u64) -> Self {
        self.offset = offset;
        self
    }

    /// The ticket of a seat image's move.
    fn of_seat_image(mut self) -> Self {
        self.seat_image = true;
        self
    }

    /// The move's window: its segments' bytes.
    fn window(&self) -> u64 {
        self.segments.iter().map(|segment| segment.length).sum()
    }

    fn of(
        kind: u32,
        image_bytes: u64,
        workspace: &SeatContextRepr,
        slot: Option<u32>,
        handle: Option<u64>,
        positions: u64,
        segments: &[crate::plugin::repr::TransferSegmentRepr],
    ) -> Self {
        Self {
            kind,
            image_bytes,
            workspace: workspace.workspace,
            slot,
            handle,
            positions,
            segments: segments.to_vec(),
            offset: 0,
            seat_image: false,
        }
    }
}

/// **How a backend's record opens where it holds no move under a ticket** (group 44's contract, see
/// [`BackendAdapter::poll_transfer`]): `transfer-unknown-ticket: ticket=<N>`.
pub const TRANSFER_UNKNOWN_TICKET: &str = "transfer-unknown-ticket:";

/// **Whether a record's detail says the backend holds no move under `ticket`**: it opens with
/// [`TRANSFER_UNKNOWN_TICKET`] and its `ticket=<N>` is this ticket. The number is part of the answer (the review
/// of d77914bca): group 39 is the device's LAST record and a word that answers `OK`, or refuses without writing
/// one, leaves it standing, so the sentence of an earlier ticket can still be there when a LIVE ticket's `INVALID`
/// is read; matched by its opening alone it ended that live move and gave its chunks back under the backend. A
/// sentence with no number, or another ticket's, says nothing about `ticket`.
#[must_use]
pub fn names_unknown_ticket(detail: &str, ticket: u64) -> bool {
    let Some(rest) = detail.strip_prefix(TRANSFER_UNKNOWN_TICKET) else {
        return false;
    };
    let Some(number) = rest.trim_start().strip_prefix("ticket=") else {
        return false;
    };
    let digits = number
        .find(|character: char| !character.is_ascii_digit())
        .map_or(number, |end| &number[..end]);
    digits.parse::<u64>() == Ok(ticket)
}

/// **How a backend's record opens where a chain's window is collected before an earlier one** (the same
/// contract): the ticket is live.
pub const TRANSFER_WINDOW_OUT_OF_ORDER: &str = "transfer-window-out-of-order:";

/// **The adapter's asynchronous transfers** (ABI 54): every registered region with its memory and every move in flight,
/// by (model raw, model generation, id). A region a move in flight names is never freed, whatever drops the adapter: a
/// device may still be writing it.
#[derive(Default)]
struct Transfers {
    regions: HandleMap<(u64, u64, u64), std::sync::Arc<crate::plugin::ffi::TransferRegion>>,
    /// The parts of each region its readers were handed, the ended ones too until the region is shared again.
    parts: HandleMap<(u64, u64, u64), Vec<std::sync::Weak<crate::plugin::ffi::RegionPart>>>,
    tickets: HandleMap<(u64, u64, u64), TransferTicket>,
}

impl Transfers {
    /// Whether a move in flight names the region `key`.
    fn region_in_use(&self, key: (u64, u64, u64)) -> bool {
        self.tickets.iter().any(|(ticket, live)| {
            (ticket.0, ticket.1) == (key.0, key.1)
                && live.segments.iter().any(|segment| segment.region == key.2)
        })
    }

    /// Whether an export in flight writes a byte of `[offset, offset + length)` of the region `key`.
    fn export_into(&self, key: (u64, u64, u64), (offset, length): (u64, u64)) -> bool {
        self.tickets.iter().any(|(ticket, live)| {
            (ticket.0, ticket.1) == (key.0, key.1)
                && live.kind == crate::plugin::repr::TRANSFER_KIND_EXPORT
                && live.segments.iter().any(|segment| {
                    segment.region == key.2
                        && segment.offset < offset.saturating_add(length)
                        && offset < segment.offset + segment.length
                })
        })
    }

    /// **Whether a reader holds a byte of `[offset, offset + length)` of the region `key`**: a part handed out that
    /// overlaps it, or any handle this table does not know (the reader a writer became holds the region whole).
    fn read_in(&self, key: (u64, u64, u64), (offset, length): (u64, u64)) -> bool {
        let Some(region) = self.regions.get(&key) else {
            return false;
        };
        // (held while the handles are counted: each part holds the region once)
        let live: Vec<_> = self
            .parts
            .get(&key)
            .into_iter()
            .flatten()
            .filter_map(std::sync::Weak::upgrade)
            .collect();
        let read = live.iter().any(|part| part.overlaps(offset, length))
            || std::sync::Arc::strong_count(region) > 1 + live.len();
        // what an ended reader read happens before the write this answer allows
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        read
    }

    /// Whether a move in flight holds the seat `slot` of `workspace`.
    fn holds_seat(&self, workspace: WorkspaceHandle, slot: u32) -> bool {
        self.tickets
            .values()
            .any(|live| live.workspace == workspace && live.slot == Some(slot))
    }

    /// Whether a move in flight holds the handle `handle` of `workspace`.
    fn holds_handle(&self, workspace: WorkspaceHandle, handle: u64) -> bool {
        self.tickets
            .values()
            .any(|live| live.workspace == workspace && live.handle == Some(handle))
    }
}

impl Drop for Transfers {
    fn drop(&mut self) {
        let in_use: Vec<(u64, u64, u64)> = self
            .regions
            .keys()
            .copied()
            .filter(|key| self.region_in_use(*key))
            .collect();
        for key in in_use {
            self.parts.remove(&key);
            if let Some(region) = self.regions.remove(&key) {
                std::mem::forget(region);
            }
        }
    }
}

impl TrustedModelTransport for InProcessAdapter {
    fn install_source_parent(
        &mut self,
        device: DeviceHandle,
        endpoint: &crate::plugin::repr::SourceParentEndpoint,
        context: &crate::plugin::repr::SourceOperationContext,
        original_reply: &mut Option<SourceParentInstallReply>,
    ) -> PluginResult<()> {
        let function = GroupFunction::InstallSourceParent;
        if original_reply.is_some() {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        self.require(function)?;
        endpoint.admit_for_installation(context, function)?;
        if !self
            .device_contexts
            .contains_key(&(device.0.raw, device.0.generation))
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let table = self.tables.model_artifact_load.as_ref()?.ok_or(
            PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::ModelArtifactLoad,
                capability: "model-artifact-load",
            },
        )?;
        let install = table
            .install_source_parent
            .ok_or(PluginRefusal::MissingOutput { function })?;
        *original_reply = Some(
            match ffi::call_retained(|| install(device, endpoint, context)) {
                Ok(status) => SourceParentInstallReply::Returned(status),
                Err(panic) => {
                    SourceParentInstallReply::Panic(crate::plugin::RetainedPanic::new(panic))
                }
            },
        );
        if !matches!(original_reply, Some(SourceParentInstallReply::Returned(status)) if status.is_ok())
        {
            self.fence_post_callback();
        }
        Ok(())
    }

    fn get_model_load_capability(
        &mut self,
        device: DeviceHandle,
        profile: ProfileRefRepr,
        source_context: &crate::plugin::repr::SourceOperationContext,
    ) -> PluginResult<crate::plugin::repr::ModelArtifactLoadCapabilityRepr> {
        self.require(GroupFunction::GetModelLoadCapability)?;
        source_context.admit_operation(GroupFunction::GetModelLoadCapability)?;
        profile.admit().map_err(|error| match error {
            PluginRefusal::MalformedBuffer { .. } => PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetModelLoadCapability,
            },
            other => other,
        })?;
        if !self
            .device_contexts
            .contains_key(&(device.0.raw, device.0.generation))
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetModelLoadCapability,
            });
        }
        let table = self.tables.model_artifact_load.as_ref()?.ok_or(
            PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::ModelArtifactLoad,
                capability: "model-artifact-load",
            },
        )?;
        let get = table
            .get_model_load_capability
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::GetModelLoadCapability,
            })?;
        let answer = match ffi::call_out(
            GroupFunction::GetModelLoadCapability,
            crate::plugin::repr::ModelArtifactLoadCapabilityRepr {
                struct_size: 0,
                profile,
                manifest_version: 0,
                supported_encodings: 0,
                supported_schedule_classes: 0,
                max_chunk_bytes: 0,
                supported_registry_encodings: [0; 8],

                max_in_flight: 0,
                max_in_flight_per_seat: 0,
            },
            |out| get(device, &profile, source_context, out),
        ) {
            Ok(answer) => answer,
            Err(error) => {
                if uncertain_backend_outcome(&error) {
                    self.fence_post_callback();
                }
                return Err(error);
            }
        };
        if let Err(error) = answer.validate(&profile) {
            self.fence_post_callback();
            return Err(error);
        }
        // **ABI 36: the row states asynchronous steps exactly when the group is offered**
        // (ADR-0064): figures without the group, or the group without figures, are a plugin
        // contradicting its own declaration.
        if answer.declares_async_step() != (self.tables.async_step.present != 0) {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetModelLoadCapability,
            });
        }
        Ok(answer)
    }
    fn begin_model_load(
        &mut self,
        device: DeviceHandle,
        context: &ModelLoadContextRepr,
        manifest_bytes: &[u8],
        artifact_hash: ContentHashRepr,
        snapshot: &ModelSnapshotRepr,
        policy: &WorkspacePolicyRepr,
        original_reply: &mut Option<SourceModelBeginReply>,
    ) -> PluginResult<ModelLoadWorkspacePairRepr> {
        if original_reply.is_some() {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::BeginModelLoad,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        self.require(GroupFunction::BeginModelLoad)?;
        context.admit(GroupFunction::BeginModelLoad)?;
        snapshot.admit()?;
        policy.admit()?;
        artifact_hash
            .to_hash()
            .map_err(|_| PluginRefusal::MalformedBuffer {
                function: GroupFunction::BeginModelLoad,
            })?;
        self.device_owner(device, context.security, GroupFunction::BeginModelLoad)?;
        let device_key = (device.0.raw, device.0.generation);
        let device_context = self.device_contexts.get(&device_key).copied().ok_or(
            PluginRefusal::MalformedBuffer {
                function: GroupFunction::BeginModelLoad,
            },
        )?;
        if self.closing_devices.contains(&device_key)
            || self.uncertain_begins.contains(&device_key)
            || Self::device_has_seal_reservation(&self.seal_reservations, device_key)
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::BeginModelLoad,
            });
        }
        if context.device_incarnation != device.0.generation {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::BeginModelLoad,
            });
        }
        let table = self.tables.model_artifact_load.as_ref()?.ok_or(
            PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::ModelArtifactLoad,
                capability: "model-artifact-load",
            },
        )?;
        let begin = table.begin_model_load.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::BeginModelLoad,
        })?;
        if manifest_bytes.len() > 64 * 1024 * 1024 {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::BeginModelLoad,
            });
        }
        Self::reserve_set(
            &mut self.uncertain_begins,
            device_key,
            GroupFunction::BeginModelLoad,
        )?;
        Self::reserve_fence(&mut self.closing_devices, device_key)?;
        self.make_room(true);
        Self::reserve_record(
            &mut self.model_loads,
            MAX_HOST_MODEL_RECORDS,
            GroupFunction::BeginModelLoad,
        )?;
        Self::reserve_record(
            &mut self.load_workspaces,
            MAX_HOST_MODEL_RECORDS,
            GroupFunction::BeginModelLoad,
        )?;
        Self::reserve_record(
            &mut self.workspaces,
            MAX_HOST_MODEL_RECORDS,
            GroupFunction::BeginModelLoad,
        )?;
        self.closing_devices.insert(device_key);
        let artifact = ArtifactRepr::of(artifact_hash, manifest_bytes);
        let result = SourceModelBeginReply::capture(original_reply, |output| {
            begin(device, context, &artifact, snapshot, policy, output)
        });
        let reply = original_reply
            .as_ref()
            .ok_or(PluginRefusal::StatePoisoned)?;
        if let Err(error) = result {
            self.closing_devices.remove(&device_key);
            if uncertain_backend_outcome(&error)
                || !reply.output.load.is_null()
                || !reply.output.workspace.is_null()
            {
                self.uncertain_begins.insert(device_key);
                self.fence_post_callback();
            }
            return Err(error);
        }
        let handle = reply.output;
        if handle.admit().is_err()
            || handle.load.0.generation != self.generation
            || handle.workspace.0.generation != self.generation
        {
            self.closing_devices.remove(&device_key);
            self.uncertain_begins.insert(device_key);
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::BeginModelLoad,
            });
        }
        if self
            .model_loads
            .contains_key(&(handle.load.0.raw, handle.load.0.generation))
            || self
                .load_workspaces
                .contains_key(&(handle.load.0.raw, handle.load.0.generation))
            || self
                .workspaces
                .contains_key(&(handle.workspace.0.raw, handle.workspace.0.generation))
            || self.reclaimed.contains_key(&(
                KIND_LOAD,
                handle.load.0.raw,
                handle.load.0.generation,
            ))
            || self.reclaimed.contains_key(&(
                KIND_WORKSPACE,
                handle.workspace.0.raw,
                handle.workspace.0.generation,
            ))
        {
            self.closing_devices.remove(&device_key);
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::BeginModelLoad,
            });
        }
        self.model_loads.insert(
            (handle.load.0.raw, handle.load.0.generation),
            ModelOwner {
                source: RetainedModelSourceAffiliation::of(&context.source_operation),
                device: (device.0.raw, device.0.generation),
                physical_device: device_context.physical_device,
                security: context.security,
            },
        );
        self.load_workspaces.insert(
            (handle.load.0.raw, handle.load.0.generation),
            handle.workspace,
        );
        self.workspaces.insert(
            (handle.workspace.0.raw, handle.workspace.0.generation),
            WorkspaceOwner {
                source: RetainedModelSourceAffiliation::of(&context.source_operation),
                model: (0, 0),
                device: (device.0.raw, device.0.generation),
                security: context.security,
                released: false,
                aborted: false,
            },
        );
        self.closing_devices.remove(&device_key);
        Ok(handle)
    }
    fn write_model_chunk(
        &mut self,
        load: crate::plugin::repr::ModelLoadHandle,
        context: &crate::plugin::repr::ModelLoadContextRepr,
        component: u32,
        offset: u64,
        bytes: &[u8],
        chunk_hash: ContentHashRepr,
    ) -> PluginResult<()> {
        self.require(GroupFunction::WriteModelChunk)?;
        context.admit(GroupFunction::WriteModelChunk)?;
        self.load_owner(load, context, GroupFunction::WriteModelChunk)?;
        let load_key = (load.0.raw, load.0.generation);
        if self
            .load_workspaces
            .get(&load_key)
            .and_then(|workspace| {
                self.workspaces
                    .get(&(workspace.0.raw, workspace.0.generation))
            })
            .is_some_and(|workspace| workspace.released || workspace.aborted)
        {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::WriteModelChunk,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        if self.uncertain_writes.contains(&load_key)
            || self.seal_reservations.contains_key(&load_key)
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::WriteModelChunk,
            });
        }
        chunk_hash
            .to_hash()
            .map_err(|_| PluginRefusal::MalformedBuffer {
                function: GroupFunction::WriteModelChunk,
            })?;
        if bytes.is_empty()
            || bytes.len()
                > crate::plugin::repr::ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES
                    as usize
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::WriteModelChunk,
            });
        }
        Self::reserve_set(
            &mut self.uncertain_writes,
            load_key,
            GroupFunction::WriteModelChunk,
        )?;
        Self::reserve_set(
            &mut self.tiers_closed,
            load_key,
            GroupFunction::WriteModelChunk,
        )?;
        // **The first write closes the load's tiers**, whatever it answers: a write that was
        // refused may still have placed bytes (ADR-0035 places while it hashes), and tiers set
        // after it would describe a placement the backend has already begun.
        self.tiers_closed.insert(load_key);
        // **And its disk directory** (ABI 66), for the same reason.
        Self::reserve_set(
            &mut self.directory_closed,
            load_key,
            GroupFunction::WriteModelChunk,
        )?;
        self.directory_closed.insert(load_key);
        // **And its unit homes** (ABI 47), for the same reason.
        if !self.unit_homes.contains_key(&load_key) {
            Self::reserve_record(
                &mut self.unit_homes,
                MAX_HOST_MODEL_RECORDS,
                GroupFunction::WriteModelChunk,
            )?;
            self.unit_homes.insert(load_key, false);
        }
        let table = self.tables.model_artifact_load.as_ref()?.ok_or(
            PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::ModelArtifactLoad,
                capability: "model-artifact-load",
            },
        )?;
        let write = table
            .write_model_chunk
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::WriteModelChunk,
            })?;
        let descriptor = SliceRepr::of(bytes);
        match ffi::call(GroupFunction::WriteModelChunk, || {
            write(load, context, component, offset, descriptor, chunk_hash)
        }) {
            Ok(()) => Ok(()),
            Err(error) if uncertain_backend_outcome(&error) => {
                self.uncertain_writes.insert(load_key);
                Err(error)
            }
            Err(error) => Err(error),
        }
    }
    fn set_weight_tiers(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        tiers: &crate::plugin::repr::WeightTiersRepr,
    ) -> PluginResult<()> {
        let function = GroupFunction::SetWeightTiers;
        self.require(function)?;
        context.admit(function)?;
        self.load_owner(load, context, function)?;
        let load_key = (load.0.raw, load.0.generation);
        if self
            .load_workspaces
            .get(&load_key)
            .and_then(|workspace| {
                self.workspaces
                    .get(&(workspace.0.raw, workspace.0.generation))
            })
            .is_some_and(|workspace| workspace.released || workspace.aborted)
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        if self.uncertain_writes.contains(&load_key)
            || self.seal_reservations.contains_key(&load_key)
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        // The tiers themselves first, as the worker client admits them before a byte is sent, so
        // both hosting modes refuse a malformed value the same way whatever the load's state.
        tiers.admit()?;
        // **After the first write, or a second time: `INVALID`, before the backend is reached.**
        if self.tiers_closed.contains(&load_key) {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::INVALID,
            });
        }
        let set = self
            .tables
            .weight_streaming
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::WeightStreaming,
                capability: "weight-streaming",
            })?
            .set_weight_tiers
            .ok_or(PluginRefusal::MissingOutput { function })?;
        Self::reserve_set(&mut self.tiers_closed, load_key, function)?;
        Self::reserve_set(&mut self.uncertain_writes, load_key, function)?;
        Self::reserve_record(&mut self.disk_ceilings, MAX_HOST_MODEL_RECORDS, function)?;
        self.tiers_closed.insert(load_key);
        match ffi::call(function, || set(load, context, tiers)) {
            // **The ceiling is recorded only once the backend took the tiers**: a load whose tiers
            // were refused streams nothing, and its model may report nothing on disk.
            Ok(()) => {
                self.disk_ceilings.insert(load_key, tiers.disk_bytes);
                Ok(())
            }
            // **An uncertain answer leaves the load unusable**: the backend may or may not have
            // taken the tiers, so no write may follow on a guess, as after an uncertain write.
            Err(error) if uncertain_backend_outcome(&error) => {
                self.uncertain_writes.insert(load_key);
                Err(error)
            }
            Err(error) => Err(error),
        }
    }

    fn set_disk_directory(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        directory: &crate::plugin::repr::DiskDirectoryRepr,
    ) -> PluginResult<()> {
        let function = GroupFunction::SetDiskDirectory;
        self.require(function)?;
        context.admit(function)?;
        self.load_owner(load, context, function)?;
        let load_key = (load.0.raw, load.0.generation);
        if self
            .load_workspaces
            .get(&load_key)
            .and_then(|workspace| {
                self.workspaces
                    .get(&(workspace.0.raw, workspace.0.generation))
            })
            .is_some_and(|workspace| workspace.released || workspace.aborted)
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        if self.uncertain_writes.contains(&load_key)
            || self.seal_reservations.contains_key(&load_key)
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        // The directory itself first, as the worker client admits it before a byte is sent, so both hosting modes refuse a
        // malformed value the same way whatever the load's state.
        directory.admit()?;
        // **After the first write, or a second time: `INVALID`, before the backend is reached.**
        if self.directory_closed.contains(&load_key) {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::INVALID,
            });
        }
        let set = self
            .tables
            .disk_directory
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::DiskDirectory,
                capability: "model-artifact-load and disk-directory",
            })?
            .set_disk_directory
            .ok_or(PluginRefusal::MissingOutput { function })?;
        Self::reserve_set(&mut self.directory_closed, load_key, function)?;
        Self::reserve_set(&mut self.uncertain_writes, load_key, function)?;
        self.directory_closed.insert(load_key);
        match ffi::call(function, || set(load, context, directory)) {
            Ok(()) => Ok(()),
            // **An uncertain answer leaves the load unusable**: the backend may or may not have taken the directory, so no
            // write may follow on a guess, as after an uncertain write.
            Err(error) if uncertain_backend_outcome(&error) => {
                self.uncertain_writes.insert(load_key);
                Err(error)
            }
            Err(error) => Err(error),
        }
    }

    fn set_unit_homes(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        homes: &crate::plugin::repr::UnitHomesRepr,
    ) -> PluginResult<()> {
        let function = GroupFunction::SetUnitHomes;
        self.require(function)?;
        context.admit(function)?;
        self.load_owner(load, context, function)?;
        let load_key = (load.0.raw, load.0.generation);
        if self
            .load_workspaces
            .get(&load_key)
            .and_then(|workspace| {
                self.workspaces
                    .get(&(workspace.0.raw, workspace.0.generation))
            })
            .is_some_and(|workspace| workspace.released || workspace.aborted)
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        if self.uncertain_writes.contains(&load_key)
            || self.seal_reservations.contains_key(&load_key)
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        // The homes themselves first, as the worker client admits them before a byte is sent.
        homes.admit()?;
        // **After the first write, or a second time: `INVALID`, before the backend is reached.**
        if self.unit_homes.contains_key(&load_key) {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::INVALID,
            });
        }
        let set = self
            .tables
            .weight_streaming
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::WeightStreaming,
                capability: "weight-streaming",
            })?
            .set_unit_homes
            .ok_or(PluginRefusal::CapabilityWithoutFunction {
                group: crate::plugin::groups::FunctionGroup::WeightStreaming,
                function,
                capability: "unit-tiers",
            })?;
        Self::reserve_set(&mut self.uncertain_writes, load_key, function)?;
        Self::reserve_record(&mut self.unit_homes, MAX_HOST_MODEL_RECORDS, function)?;
        match ffi::call(function, || set(load, context, homes)) {
            // **The homes are recorded only once the backend took them**, which closes them: a
            // load whose homes were refused has no effect to show and may be given others.
            Ok(()) => {
                self.unit_homes.insert(load_key, true);
                Ok(())
            }
            // **An uncertain answer leaves the load unusable**: the backend may or may not have
            // taken the homes, so no write and no other homes may follow on a guess.
            Err(error) if uncertain_backend_outcome(&error) => {
                self.uncertain_writes.insert(load_key);
                self.unit_homes.insert(load_key, false);
                Err(error)
            }
            Err(error) => Err(error),
        }
    }
    fn span_model(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        stages: &[crate::plugin::repr::DeviceStageRepr],
    ) -> PluginResult<()> {
        let function = GroupFunction::SpanModel;
        self.require(function)?;
        context.admit(function)?;
        self.load_owner(load, context, function)?;
        let load_key = (load.0.raw, load.0.generation);
        if self
            .load_workspaces
            .get(&load_key)
            .and_then(|workspace| {
                self.workspaces
                    .get(&(workspace.0.raw, workspace.0.generation))
            })
            .is_some_and(|workspace| workspace.released || workspace.aborted)
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        if self.uncertain_writes.contains(&load_key)
            || self.seal_reservations.contains_key(&load_key)
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        // The list itself first, as the worker client admits it before a byte is sent, then every
        // stage's device: one this caller opened under the load's own envelope.
        crate::plugin::repr::admit_device_span(stages)?;
        for stage in stages {
            self.device_owner(stage.device, context.security, function)?;
        }
        let span = self
            .device_span_table()?
            .span_model
            .ok_or(PluginRefusal::MissingOutput { function })?;
        Self::reserve_set(&mut self.uncertain_writes, load_key, function)?;
        // Whatever the backend answers, this load may now run on more than one device (TF-P02-121).
        Self::reserve_set(&mut self.spanning_loads, load_key, function)?;
        self.spanning_loads.insert(load_key);
        let descriptor = SliceRepr::of(stages);
        match ffi::call(function, || span(load, context, descriptor)) {
            Ok(()) => Ok(()),
            // **An uncertain answer leaves the load unusable**, as after an uncertain write: the
            // backend may or may not have planned the stages, so no write may follow on a guess.
            Err(error) if uncertain_backend_outcome(&error) => {
                self.uncertain_writes.insert(load_key);
                Err(error)
            }
            Err(error) => Err(error),
        }
    }
    fn share_graph_weights(
        &mut self,
        load: ModelLoadHandle,
        from: ModelHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<()> {
        let function = GroupFunction::ShareGraphWeights;
        self.require(function)?;
        context.admit(function)?;
        let owner = self.load_owner(load, context, function)?;
        let source = self.model_owner(from, context, function)?;
        let load_key = (load.0.raw, load.0.generation);
        let model_key = (from.0.raw, from.0.generation);
        let workspace_key = self
            .load_workspaces
            .get(&load_key)
            .map(|workspace| (workspace.0.raw, workspace.0.generation))
            .ok_or(PluginRefusal::MalformedBuffer { function })?;
        if self
            .workspaces
            .get(&workspace_key)
            .is_some_and(|workspace| workspace.released || workspace.aborted)
            || self.released_models.contains(&model_key)
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        if self.uncertain_writes.contains(&load_key)
            || self.seal_reservations.contains_key(&load_key)
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        // Both are graph loads of this caller on one device; whether their spans are the same bytes
        // is the plugin's to decide, from the manifest it read.
        if owner.device != source.device
            || !self.graph_workspaces.contains_key(&workspace_key)
            || !self.graph_models.contains(&model_key)
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let share = self
            .shared_graph_weights_table()?
            .share_graph_weights
            .ok_or(PluginRefusal::MissingOutput { function })?;
        Self::reserve_set(&mut self.uncertain_writes, load_key, function)?;
        match ffi::call(function, || share(load, from, context)) {
            Ok(()) => Ok(()),
            // **An uncertain answer leaves the load unusable**, as after an uncertain write: the
            // backend may or may not hold the reference, so no write may follow on a guess.
            Err(error) if uncertain_backend_outcome(&error) => {
                self.uncertain_writes.insert(load_key);
                Err(error)
            }
            Err(error) => Err(error),
        }
    }
    fn span_tensor(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        ranks: &[crate::plugin::repr::TensorRankRepr],
    ) -> PluginResult<()> {
        let function = GroupFunction::SpanTensor;
        self.require(function)?;
        context.admit(function)?;
        self.load_owner(load, context, function)?;
        let load_key = (load.0.raw, load.0.generation);
        if self
            .load_workspaces
            .get(&load_key)
            .and_then(|workspace| {
                self.workspaces
                    .get(&(workspace.0.raw, workspace.0.generation))
            })
            .is_some_and(|workspace| workspace.released || workspace.aborted)
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        if self.uncertain_writes.contains(&load_key)
            || self.seal_reservations.contains_key(&load_key)
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        // The list itself first, as the worker client admits it before a byte is sent, then every
        // rank's device: one this caller opened under the load's own envelope.
        crate::plugin::repr::admit_tensor_span(ranks)?;
        for rank in ranks {
            self.device_owner(rank.device, context.security, function)?;
        }
        let span = self
            .tensor_span_table()?
            .span_tensor
            .ok_or(PluginRefusal::MissingOutput { function })?;
        Self::reserve_set(&mut self.uncertain_writes, load_key, function)?;
        // Whatever the backend answers, this load may now run on more than one device (TF-P02-121).
        Self::reserve_set(&mut self.spanning_loads, load_key, function)?;
        self.spanning_loads.insert(load_key);
        let descriptor = SliceRepr::of(ranks);
        match ffi::call(function, || span(load, context, descriptor)) {
            Ok(()) => Ok(()),
            // **An uncertain answer leaves the load unusable**, as after an uncertain span of
            // stages: the backend may or may not hold the group, so no write may follow on a guess.
            Err(error) if uncertain_backend_outcome(&error) => {
                self.uncertain_writes.insert(load_key);
                Err(error)
            }
            Err(error) => Err(error),
        }
    }
    fn join_tensor_group(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        member: &crate::plugin::repr::TensorMemberRepr,
        ranks: &[crate::plugin::repr::TensorRankRepr],
    ) -> PluginResult<()> {
        let function = GroupFunction::JoinTensorGroup;
        self.require(function)?;
        context.admit(function)?;
        self.load_owner(load, context, function)?;
        let load_key = (load.0.raw, load.0.generation);
        if self
            .load_workspaces
            .get(&load_key)
            .and_then(|workspace| {
                self.workspaces
                    .get(&(workspace.0.raw, workspace.0.generation))
            })
            .is_some_and(|workspace| workspace.released || workspace.aborted)
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        if self.uncertain_writes.contains(&load_key)
            || self.seal_reservations.contains_key(&load_key)
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        // The member and its list first, as the worker client admits them before a byte is sent,
        // then every listed device: one this caller opened under the load's own envelope.
        crate::plugin::repr::admit_tensor_member(member, ranks)?;
        for rank in ranks {
            self.device_owner(rank.device, context.security, function)?;
        }
        let join = self
            .tensor_exchange_table()?
            .join_tensor_group
            .ok_or(PluginRefusal::MissingOutput { function })?;
        Self::reserve_set(&mut self.uncertain_writes, load_key, function)?;
        // Whatever the backend answers, this load may now run on more than one device (TF-P02-121).
        Self::reserve_set(&mut self.spanning_loads, load_key, function)?;
        self.spanning_loads.insert(load_key);
        let descriptor = SliceRepr::of(ranks);
        match ffi::call(function, || join(load, context, member, descriptor)) {
            Ok(()) => Ok(()),
            // **An uncertain answer leaves the load unusable**, as after an uncertain span: the
            // backend may or may not have joined the group, so no write may follow on a guess.
            Err(error) if uncertain_backend_outcome(&error) => {
                self.uncertain_writes.insert(load_key);
                Err(error)
            }
            Err(error) => Err(error),
        }
    }
    fn set_precision_plan(
        &mut self,
        load: ModelLoadHandle,
        context: &ModelLoadContextRepr,
        plan: &[crate::plugin::repr::PrecisionRoleRepr],
        answer: &mut [crate::plugin::repr::PrecisionRoleRepr],
    ) -> PluginResult<u64> {
        let function = GroupFunction::SetPrecisionPlan;
        self.require(function)?;
        context.admit(function)?;
        self.load_owner(load, context, function)?;
        let load_key = (load.0.raw, load.0.generation);
        if self
            .load_workspaces
            .get(&load_key)
            .and_then(|workspace| {
                self.workspaces
                    .get(&(workspace.0.raw, workspace.0.generation))
            })
            .is_some_and(|workspace| workspace.released || workspace.aborted)
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        if self.uncertain_writes.contains(&load_key)
            || self.seal_reservations.contains_key(&load_key)
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        // The plan itself, as the worker client admits it before a byte is sent, and a destination
        // of exactly its length.
        crate::plugin::repr::admit_precision_plan(plan, function)?;
        if answer.len() != plan.len() {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let set = self
            .compute_precision_table()?
            .set_precision_plan
            .ok_or(PluginRefusal::MissingOutput { function })?;
        Self::reserve_set(&mut self.uncertain_writes, load_key, function)?;
        answer.fill(crate::plugin::repr::PrecisionRoleRepr::UNWRITTEN);
        let request = SliceRepr::of(plan);
        let destination = MutSliceRepr::of(answer);
        // a graph load's record, for the arena the answer carries (ABI 69); any other load answers zero
        let graph_seats = self
            .load_workspaces
            .get(&load_key)
            .and_then(|workspace| {
                self.graph_workspaces
                    .get(&(workspace.0.raw, workspace.0.generation))
            })
            .map(|record| record.seats);
        let mut arena = 0_u64;
        let arena_out = std::ptr::addr_of_mut!(arena);
        match ffi::call(function, || {
            set(load, context, request, destination, arena_out)
        }) {
            Ok(()) => {
                if let Err(error) = crate::plugin::repr::admit_precision_answer(
                    plan, answer, function,
                )
                .and_then(|()| {
                    crate::plugin::graph::admit_planned_arena(arena, graph_seats, function)
                }) {
                    self.fence_post_callback();
                    return Err(error);
                }
                Ok(arena)
            }
            // An uncertain answer leaves the load unusable, as after an uncertain span: the backend
            // may or may not hold the plan, so no write may follow on a guess.
            Err(error) if uncertain_backend_outcome(&error) => {
                self.uncertain_writes.insert(load_key);
                Err(error)
            }
            Err(error) => Err(error),
        }
    }
    fn seal_model(
        &mut self,
        load: ModelLoadHandle,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<ModelHandle> {
        self.require(GroupFunction::SealModel)?;
        context.admit(GroupFunction::SealModel)?;
        let owner = self.load_owner(load, context, GroupFunction::SealModel)?;
        let load_key = (load.0.raw, load.0.generation);
        let replay_reservation = self.seal_reservations.contains_key(&load_key);
        if self.load_workspaces.get(&load_key).copied() != Some(workspace) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::SealModel,
            });
        }
        if self
            .workspaces
            .get(&(workspace.0.raw, workspace.0.generation))
            .is_some_and(|workspace_owner| workspace_owner.released)
        {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::SealModel,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        if self
            .workspaces
            .get(&(workspace.0.raw, workspace.0.generation))
            .is_some_and(|workspace_owner| workspace_owner.aborted)
        {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::SealModel,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        if self.uncertain_writes.contains(&load_key)
            || self.closing_devices.contains(&owner.device)
            || self.uncertain_begins.contains(&owner.device)
            || (!replay_reservation
                && Self::device_has_seal_reservation(&self.seal_reservations, owner.device))
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::SealModel,
            });
        }
        let table = self.tables.model_artifact_load.as_ref()?.ok_or(
            PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::ModelArtifactLoad,
                capability: "model-artifact-load",
            },
        )?;
        let seal = table.seal_model.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::SealModel,
        })?;
        if let Some(model) = self.sealed_loads.get(&load_key).copied() {
            if self
                .released_models
                .contains(&(model.0.raw, model.0.generation))
            {
                return Err(PluginRefusal::PluginRefused {
                    function: GroupFunction::SealModel,
                    status: crate::plugin::status::Status::ALREADY_RELEASED,
                });
            }
            Self::reserve_fence(&mut self.closing_devices, owner.device)?;
            self.closing_devices.insert(owner.device);
            let replay = ffi::call_out(
                GroupFunction::SealModel,
                crate::plugin::repr::ModelHandle::NULL,
                |out| seal(load, workspace, context, out),
            );
            let replay = match replay {
                Ok(replay) => replay,
                Err(error) => {
                    self.closing_devices.remove(&owner.device);
                    if uncertain_backend_outcome(&error) {
                        self.fence_post_callback();
                    }
                    return Err(error);
                }
            };
            if replay.is_null() || replay.0.generation != self.generation || replay != model {
                self.closing_devices.remove(&owner.device);
                self.fence_post_callback();
                return Err(PluginRefusal::MalformedBuffer {
                    function: GroupFunction::SealModel,
                });
            }
            self.closing_devices.remove(&owner.device);
            return Ok(model);
        }
        if !replay_reservation {
            Self::reserve_model_slot(
                &mut self.models,
                &mut self.seal_reservations,
                &mut self.sealed_loads,
            )?;
        }
        Self::reserve_fence(&mut self.closing_devices, owner.device)?;
        self.closing_devices.insert(owner.device);
        let model = ffi::call_out(
            GroupFunction::SealModel,
            crate::plugin::repr::ModelHandle::NULL,
            |out| seal(load, workspace, context, out),
        );
        let model = match model {
            Ok(model) => model,
            Err(error) => {
                self.closing_devices.remove(&owner.device);
                if matches!(
                    error,
                    PluginRefusal::PluginRefused {
                        function: GroupFunction::SealModel,
                        status: crate::plugin::status::Status::ALREADY_RELEASED,
                    }
                ) {
                    // **An uncertain reservation outlives this answer.** After an uncertain seal
                    // the backend may hold a sealed model this host never learned of, so it can
                    // never have released it; `ALREADY_RELEASED` from that backend proves nothing
                    // about what it still holds. Only a reservation without uncertainty (none, or
                    // a definite refusal) is dropped here. An uncertain one is reconciled only
                    // by a seal replay; until then abort, workspace release and device close are
                    // refused, as after every other uncertain seal answer. One in-process
                    // exception: a seal that answers a malformed success fences the whole
                    // adapter, so no replay can reconcile it and recovery is a new adapter.
                    if !self
                        .seal_reservations
                        .get(&load_key)
                        .is_some_and(SealReservation::uncertain)
                    {
                        self.seal_reservations.remove(&load_key);
                    }
                } else {
                    self.retain_seal_reservation(
                        load_key,
                        owner,
                        SealReservationOutcome::Refused(error.clone()),
                    );
                }
                return Err(error);
            }
        };
        if model.is_null() || model.0.generation != self.generation {
            self.closing_devices.remove(&owner.device);
            self.retain_seal_reservation(load_key, owner, SealReservationOutcome::MalformedSuccess);
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::SealModel,
            });
        }
        if self.models.contains_key(&(model.0.raw, model.0.generation))
            || self
                .reclaimed
                .contains_key(&(KIND_MODEL, model.0.raw, model.0.generation))
        {
            self.closing_devices.remove(&owner.device);
            self.retain_seal_reservation(load_key, owner, SealReservationOutcome::MalformedSuccess);
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::SealModel,
            });
        }
        self.models.insert((model.0.raw, model.0.generation), owner);
        if let Some(workspace_owner) = self
            .workspaces
            .get_mut(&(workspace.0.raw, workspace.0.generation))
        {
            workspace_owner.model = (model.0.raw, model.0.generation);
        }
        // A model sealed from a graph load is a graph's (ADR-0045): it never attaches a decoder's
        // workspace. The set is bounded by the model records it mirrors.
        if self
            .graph_workspaces
            .contains_key(&(workspace.0.raw, workspace.0.generation))
        {
            self.graph_models.insert((model.0.raw, model.0.generation));
        }
        self.seal_reservations.remove(&load_key);
        self.sealed_loads.insert(load_key, model);
        self.closing_devices.remove(&owner.device);
        Ok(model)
    }
    fn abort_model_load(
        &mut self,
        load: ModelLoadHandle,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<()> {
        self.require(GroupFunction::AbortModelLoad)?;
        context.admit(GroupFunction::AbortModelLoad)?;
        let load_key = (load.0.raw, load.0.generation);
        if !self.model_loads.contains_key(&load_key) {
            // a load whose family was reclaimed, with the workspace it was begun with: an abort that took effect replays `Ok`, any other end of it
            // is released
            let kinded = (KIND_LOAD, load_key.0, load_key.1);
            let workspace_kinded = (KIND_WORKSPACE, workspace.0.raw, workspace.0.generation);
            if !self.reclaimed.contains_key(&workspace_kinded) {
                return Err(PluginRefusal::MalformedBuffer {
                    function: GroupFunction::AbortModelLoad,
                });
            }
            return match self.unknown_handle(kinded, context, GroupFunction::AbortModelLoad) {
                PluginRefusal::PluginRefused { .. }
                    if self.reclaimed.get(&kinded).is_some_and(|held| held.aborted) =>
                {
                    Ok(())
                }
                refusal => Err(refusal),
            };
        }
        self.load_owner(load, context, GroupFunction::AbortModelLoad)?;
        // **a graph call in flight is collected first** (ABI 67): the abort waits, with no effect
        if self.graph_call_in_flight((workspace.0.raw, workspace.0.generation)) {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::AbortModelLoad,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        if self
            .load_workspaces
            .get(&(load.0.raw, load.0.generation))
            .copied()
            != Some(workspace)
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::AbortModelLoad,
            });
        }
        if self
            .workspaces
            .get(&(workspace.0.raw, workspace.0.generation))
            .is_some_and(|workspace_owner| workspace_owner.released)
        {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::AbortModelLoad,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        if self
            .workspaces
            .get(&(workspace.0.raw, workspace.0.generation))
            .is_some_and(|workspace_owner| workspace_owner.aborted)
        {
            return Ok(());
        }
        if self
            .seal_reservations
            .get(&(load.0.raw, load.0.generation))
            .is_some_and(SealReservation::uncertain)
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::AbortModelLoad,
            });
        }
        let table = self.tables.model_artifact_load.as_ref()?.ok_or(
            PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::ModelArtifactLoad,
                capability: "model-artifact-load",
            },
        )?;
        let abort = table.abort_model_load.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::AbortModelLoad,
        })?;
        match ffi::call(GroupFunction::AbortModelLoad, || {
            abort(load, workspace, context)
        }) {
            Ok(()) => {}
            Err(error) => {
                if uncertain_backend_outcome(&error) {
                    self.fence_post_callback();
                }
                return Err(error);
            }
        }
        self.uncertain_writes
            .remove(&(load.0.raw, load.0.generation));
        self.seal_reservations
            .remove(&(load.0.raw, load.0.generation));
        if let Some(workspace_owner) = self
            .workspaces
            .get_mut(&(workspace.0.raw, workspace.0.generation))
        {
            workspace_owner.aborted = true;
        }
        Ok(())
    }
    fn release_model(
        &mut self,
        model: crate::plugin::repr::ModelHandle,
        context: &crate::plugin::repr::ModelLoadContextRepr,
    ) -> PluginResult<()> {
        self.require(GroupFunction::ReleaseModel)?;
        context.admit(GroupFunction::ReleaseModel)?;
        if !self.models.contains_key(&(model.0.raw, model.0.generation)) {
            return Err(self.unknown_handle(
                (KIND_MODEL, model.0.raw, model.0.generation),
                context,
                GroupFunction::ReleaseModel,
            ));
        }
        self.model_owner(model, context, GroupFunction::ReleaseModel)?;
        let model_key = (model.0.raw, model.0.generation);
        if self
            .workspaces
            .values()
            .any(|workspace| workspace.model == model_key && !workspace.released)
        {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::ReleaseModel,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        Self::reserve_released_model(&mut self.released_models, model_key)?;
        if self.released_models.contains(&model_key) {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::ReleaseModel,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        let table = self.tables.model_artifact_load.as_ref()?.ok_or(
            PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::ModelArtifactLoad,
                capability: "model-artifact-load",
            },
        )?;
        let release = table.release_model.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::ReleaseModel,
        })?;
        match ffi::call(GroupFunction::ReleaseModel, || release(model, context)) {
            Ok(()) => {
                self.released_models.insert(model_key);
                // A released model is paired with nothing any more, as text or as tower (ABI 38).
                self.tower_pairings
                    .retain(|text, tower| *text != model_key && *tower != model_key);
                Ok(())
            }
            Err(error) => {
                if uncertain_backend_outcome(&error) {
                    self.fence_post_callback();
                }
                Err(error)
            }
        }
    }
    fn attach_workspace(
        &mut self,
        model: ModelHandle,
        context: &ModelLoadContextRepr,
        policy: &WorkspacePolicyRepr,
    ) -> PluginResult<WorkspaceHandle> {
        self.require(GroupFunction::AttachWorkspace)?;
        context.admit(GroupFunction::AttachWorkspace)?;
        policy.admit_for(GroupFunction::AttachWorkspace)?;
        // A graph has exactly the one workspace its load opened (ADR-0045).
        if self
            .graph_models
            .contains(&(model.0.raw, model.0.generation))
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::AttachWorkspace,
            });
        }
        let owner = self.model_owner(model, context, GroupFunction::AttachWorkspace)?;
        let model_key = (model.0.raw, model.0.generation);
        if self.released_models.contains(&model_key) {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::AttachWorkspace,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        let table = self.tables.model_artifact_load.as_ref()?.ok_or(
            PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::ModelArtifactLoad,
                capability: "model-artifact-load",
            },
        )?;
        let attach = table.attach_workspace.ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::AttachWorkspace,
        })?;
        self.make_room(false);
        Self::reserve_record(
            &mut self.workspaces,
            MAX_HOST_MODEL_RECORDS,
            GroupFunction::AttachWorkspace,
        )?;
        let workspace = match ffi::call_out(
            GroupFunction::AttachWorkspace,
            WorkspaceHandle::NULL,
            |out| attach(model, context, policy, out),
        ) {
            Ok(workspace) => workspace,
            Err(error) => {
                if uncertain_backend_outcome(&error) {
                    self.fence_post_callback();
                }
                return Err(error);
            }
        };
        if workspace.is_null() || workspace.0.generation != self.generation {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::AttachWorkspace,
            });
        }
        let key = (workspace.0.raw, workspace.0.generation);
        if self.workspaces.contains_key(&key) {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::AttachWorkspace,
            });
        }
        self.workspaces.insert(
            key,
            WorkspaceOwner {
                source: owner.source,
                model: (model.0.raw, model.0.generation),
                device: owner.device,
                security: owner.security,
                released: false,
                aborted: false,
            },
        );
        Ok(workspace)
    }
    fn get_workspace_capacity(
        &mut self,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<WorkspaceCapacityRepr> {
        self.require(GroupFunction::GetWorkspaceCapacity)?;
        context.admit(GroupFunction::GetWorkspaceCapacity)?;
        // A graph's workspace has no decoder capacity to report (ADR-0045).
        if self
            .graph_workspaces
            .contains_key(&(workspace.0.raw, workspace.0.generation))
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetWorkspaceCapacity,
            });
        }
        let owner = self
            .workspaces
            .get(&(workspace.0.raw, workspace.0.generation))
            .copied()
            .ok_or(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetWorkspaceCapacity,
            })?;
        self.refuse_lost_device(owner.device, GroupFunction::GetWorkspaceCapacity)?;
        if owner.source != RetainedModelSourceAffiliation::of(&context.source_operation)
            || owner.security != context.security
            || owner.device.1 != context.device_incarnation
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetWorkspaceCapacity,
            });
        }
        if owner.model == (0, 0) {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetWorkspaceCapacity,
            });
        }
        if owner.released {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::GetWorkspaceCapacity,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        let table = self.tables.model_artifact_load.as_ref()?.ok_or(
            PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::ModelArtifactLoad,
                capability: "model-artifact-load",
            },
        )?;
        let capacity = table
            .get_workspace_capacity
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::GetWorkspaceCapacity,
            })?;
        let answer = match ffi::call_out(
            GroupFunction::GetWorkspaceCapacity,
            WorkspaceCapacityRepr {
                struct_size: 0,
                served_window: 0,
                seats: 0,
                seats_reserved: 0,
                admission_padding: 0,
                pool_blocks: 0,
            },
            |out| capacity(workspace, context, out),
        ) {
            Ok(answer) => answer,
            Err(error) => {
                if uncertain_backend_outcome(&error) {
                    self.fence_post_callback();
                }
                return Err(error);
            }
        };
        if let Err(error) = answer.admit() {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(answer)
    }
    fn release_workspace(
        &mut self,
        workspace: WorkspaceHandle,
        context: &ModelLoadContextRepr,
    ) -> PluginResult<()> {
        self.require_cleanup(GroupFunction::ReleaseWorkspace)?;
        context.admit(GroupFunction::ReleaseWorkspace)?;
        let owner = self
            .workspaces
            .get(&(workspace.0.raw, workspace.0.generation))
            .copied()
            .ok_or_else(|| {
                self.unknown_handle(
                    (KIND_WORKSPACE, workspace.0.raw, workspace.0.generation),
                    context,
                    GroupFunction::ReleaseWorkspace,
                )
            })?;
        if owner.source != RetainedModelSourceAffiliation::of(&context.source_operation)
            || owner.security != context.security
            || owner.device.1 != context.device_incarnation
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::ReleaseWorkspace,
            });
        }
        self.refuse_lost_device(owner.device, GroupFunction::ReleaseWorkspace)?;
        if owner.released {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::ReleaseWorkspace,
                status: crate::plugin::status::Status::ALREADY_RELEASED,
            });
        }
        // **A load's seal reservation holds its workspace.** Releasing it first would make the
        // load's abort answer `ALREADY_RELEASED` without reaching the backend, so the reservation
        // would never be retired and the device would refuse every later Begin. The caller aborts
        // a definite refusal (or replays the seal) first; nothing reaches the backend here.
        if self
            .load_workspaces
            .iter()
            .any(|(load, held)| *held == workspace && self.seal_reservations.contains_key(load))
        {
            return Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::ReleaseWorkspace,
            });
        }
        // **a graph call in flight is collected first** (ABI 67): the release waits, with no effect
        if self.graph_call_in_flight((workspace.0.raw, workspace.0.generation)) {
            return Err(PluginRefusal::PluginRefused {
                function: GroupFunction::ReleaseWorkspace,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        // **the backend's memory lent as regions goes back while the workspace can still name it** (ABI 76): at the
        // model's last workspace, once no move of the model is in flight and nothing else holds a lent region
        self.give_back_lent_regions(
            workspace,
            SeatContextRepr {
                struct_size: std::mem::size_of::<SeatContextRepr>(),
                security: owner.security,
                device_incarnation: owner.device.1,
                model: crate::plugin::repr::ModelHandle::new(owner.model.0, owner.model.1),
                workspace,
                slot: 0,
                reserved: 0,
            },
        )?;
        let table = self.tables.model_artifact_load.as_ref()?.ok_or(
            PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::ModelArtifactLoad,
                capability: "model-artifact-load",
            },
        )?;
        let release = table
            .release_workspace
            .ok_or(PluginRefusal::MissingOutput {
                function: GroupFunction::ReleaseWorkspace,
            })?;
        match ffi::call(GroupFunction::ReleaseWorkspace, || {
            release(workspace, context)
        }) {
            Ok(()) => {}
            Err(error) => {
                if uncertain_backend_outcome(&error) {
                    self.fence_post_callback();
                }
                return Err(error);
            }
        }
        if let Some(workspace_owner) = self
            .workspaces
            .get_mut(&(workspace.0.raw, workspace.0.generation))
        {
            workspace_owner.released = true;
        }
        Ok(())
    }

    // ---- model execution state (ADR-0034 Stage 2, group 15) --------------------------------

    fn bind_model(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
    ) -> PluginResult<()> {
        let function = GroupFunction::BindModel;
        self.admit_seat_call(seat, function, false)?;
        let bind = self
            .model_execution_state_table()?
            .bind_model
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let security = seat.security;
        match ffi::call(function, || bind(executable, seat)) {
            Ok(()) => {}
            Err(error) => return Err(self.fenced_if_uncertain(error)),
        }
        security.unchanged(seat.security)
    }

    fn reserve_seat(
        &mut self,
        seat: &SeatContextRepr,
        positions: u64,
    ) -> PluginResult<SeatReservationRepr> {
        let function = GroupFunction::ReserveSeat;
        self.admit_seat_call(seat, function, false)?;
        let reserve = self
            .model_execution_state_table()?
            .reserve_seat
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let witness = SeatReservationRepr {
            struct_size: 0,
            granted: u32::MAX,
            prompt_word: u32::MAX,
            blocks_wanted: 0,
            blocks_available: 0,
        };
        let answer =
            self.model_state_out(function, witness, |out| reserve(seat, positions, out))?;
        if let Err(error) = answer.admit() {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(answer)
    }

    fn truncate_seat(&mut self, seat: &SeatContextRepr, positions: u64) -> PluginResult<u64> {
        let function = GroupFunction::TruncateSeat;
        self.admit_seat_call(seat, function, true)?;
        let truncate = self
            .model_execution_state_table()?
            .truncate_seat
            .ok_or(PluginRefusal::MissingOutput { function })?;
        self.model_state_out(function, 0_u64, |out| truncate(seat, positions, out))
    }

    fn get_seat_capacity(
        &mut self,
        seat: &SeatContextRepr,
    ) -> PluginResult<(SeatCapacityRepr, PlacementReportRepr)> {
        let function = GroupFunction::GetSeatCapacity;
        self.admit_seat_call(seat, function, false)?;
        let capacity = self
            .model_execution_state_table()?
            .get_seat_capacity
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let mut placement = PlacementReportRepr {
            struct_size: 0,
            blocks: 0,
            free: 0,
            cache_bytes: 0,
            asked_kind: u32::MAX,
            asked_reserved: u32::MAX,
            asked_value: 0,
            fitted_present: u32::MAX,
            card_free_present: u32::MAX,
            kfd_available: 0,
            card_free: 0,
            fitted_to_present: u32::MAX,
            reserved: u32::MAX,
            fitted_to: 0,
            store_blocks: 0,
            store_free: 0,
            leaving: 0,
        };
        let witness = SeatCapacityRepr {
            struct_size: 0,
            held_blocks: 0,
            pool_blocks: 0,
            minimum_prefill_chunk: 0,
            prefix_bytes_per_block: 0,
            prefix_block_positions: 0,
            parked_prefix_capacity: 0,
            widest_parked_prefix_bytes: 0,
        };
        let report: *mut PlacementReportRepr = &mut placement;
        let seat_capacity =
            self.model_state_out(function, witness, |out| capacity(seat, out, report))?;
        if let Err(error) = seat_capacity.admit().and_then(|()| placement.admit()) {
            self.fence_post_callback();
            return Err(error);
        }
        Ok((seat_capacity, placement))
    }

    fn park_prefix(&mut self, prefix: &PrefixContextRepr) -> PluginResult<u32> {
        let function = GroupFunction::ParkPrefix;
        self.admit_prefix_call(prefix, function, false)?;
        let park = self
            .model_execution_state_table()?
            .park_prefix
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let landed = self.model_state_out(function, 0_u32, |out| park(prefix, out))?;
        admit_flag(landed, function)
    }

    fn unpark_prefix(&mut self, prefix: &PrefixContextRepr) -> PluginResult<u64> {
        let function = GroupFunction::UnparkPrefix;
        self.admit_prefix_call(prefix, function, false)?;
        let unpark = self
            .model_execution_state_table()?
            .unpark_prefix
            .ok_or(PluginRefusal::MissingOutput { function })?;
        self.model_state_out(function, 0_u64, |out| unpark(prefix, out))
    }

    fn drop_parked_prefix(&mut self, prefix: &PrefixContextRepr) -> PluginResult<u32> {
        let function = GroupFunction::DropParkedPrefix;
        self.admit_prefix_call(prefix, function, true)?;
        let drop_parked = self
            .model_execution_state_table()?
            .drop_parked_prefix
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let held = self.model_state_out(function, 0_u32, |out| drop_parked(prefix, out))?;
        admit_flag(held, function)
    }

    fn read_parked_prefix(
        &mut self,
        prefix: &PrefixContextRepr,
        destination: &mut [u8],
    ) -> PluginResult<u64> {
        let function = GroupFunction::ReadParkedPrefix;
        self.admit_prefix_call(prefix, function, false)?;
        let read = self
            .model_execution_state_table()?
            .read_parked_prefix
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let slice = MutSliceRepr::of(destination);
        self.model_state_out(function, 0_u64, |out| read(prefix, slice, out))
    }

    fn admit_parked_prefix(
        &mut self,
        prefix: &PrefixContextRepr,
        bytes: &[u8],
    ) -> PluginResult<u32> {
        let function = GroupFunction::AdmitParkedPrefix;
        self.admit_prefix_call(prefix, function, false)?;
        let admit = self
            .model_execution_state_table()?
            .admit_parked_prefix
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let slice = SliceRepr::of(bytes);
        let fitted = self.model_state_out(function, 0_u32, |out| admit(prefix, slice, out))?;
        admit_flag(fitted, function)
    }

    fn restore_prefix_bytes(
        &mut self,
        prefix: &PrefixContextRepr,
        bytes: &[u8],
    ) -> PluginResult<u32> {
        let function = GroupFunction::RestorePrefixBytes;
        self.admit_prefix_call(prefix, function, false)?;
        let restore = self
            .model_execution_state_table()?
            .restore_prefix_bytes
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let slice = SliceRepr::of(bytes);
        let written = self.model_state_out(function, 0_u32, |out| restore(prefix, slice, out))?;
        admit_flag(written, function)
    }

    fn graft_prefix_bytes(
        &mut self,
        prefix: &PrefixContextRepr,
        bytes: &[u8],
    ) -> PluginResult<u32> {
        let function = GroupFunction::GraftPrefixBytes;
        self.admit_prefix_call(prefix, function, false)?;
        let graft = self
            .model_execution_state_table()?
            .graft_prefix_bytes
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let slice = SliceRepr::of(bytes);
        let grafted = self.model_state_out(function, 0_u32, |out| graft(prefix, slice, out))?;
        admit_flag(grafted, function)
    }

    fn decode_batched(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        presence: &mut [u8],
    ) -> PluginResult<u64> {
        let function = GroupFunction::DecodeBatched;
        self.admit_seat_call(seat, function, false)?;
        self.refuse_live_slots(seat.workspace, steps.iter().map(|step| step.slot), function)?;
        admit_batched_request(steps, presence, function)?;
        let decode = self
            .model_execution_state_table()?
            .decode_batched
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let steps_slice = SliceRepr::of(steps);
        let presence_slice = MutSliceRepr::of(presence);
        let rows = self.model_state_out(function, 0_u64, |out| {
            decode(executable, seat, steps_slice, presence_slice, out)
        })?;
        match admit_batched_answer(rows, steps.len(), presence, function) {
            Ok(()) => Ok(rows),
            Err(error) => {
                self.fence_post_callback();
                Err(error)
            }
        }
    }

    fn step_rows(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        rows: &mut [&mut [f32]],
        presence: &mut [u8],
    ) -> PluginResult<u64> {
        let crossing = self.prepare_step(crate::plugin::overlap::StepWord::StepRows {
            executable,
            seat,
            steps,
            rows,
            presence,
        })?;
        self.settle_crossed(crossing.cross())
    }

    fn encode(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        inputs: &[EncodeInput<'_>],
        outputs: &mut [&mut [f32]],
    ) -> PluginResult<u64> {
        let function = GroupFunction::Encode;
        self.admit_seat_call(seat, function, false)?;
        admit_encode_request(inputs, outputs, function)?;
        let encode = self
            .model_encode_table()?
            .encode
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let mut representations: Vec<EncodeInputRepr> = Vec::new();
        representations
            .try_reserve_exact(inputs.len())
            .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
        // Every pointer below borrows `inputs`, which outlives the call: the representations are
        // built from storage the caller holds for its whole duration and are dropped with it.
        representations.extend(inputs.iter().map(EncodeInput::repr));
        let mut destinations: Vec<MutSliceRepr<f32>> = Vec::new();
        destinations
            .try_reserve_exact(outputs.len())
            .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
        for output in outputs.iter_mut() {
            destinations.push(MutSliceRepr::of(output));
        }
        let inputs_slice = SliceRepr::of(&representations);
        let outputs_slice = SliceRepr::of(&destinations);
        let written = self.model_state_out(function, 0_u64, |out| {
            encode(executable, seat, inputs_slice, outputs_slice, out)
        })?;
        if let Err(error) = admit_encode_answer(written, inputs.len(), function) {
            self.fence_post_callback();
            return Err(error);
        }
        // **The seat is scratch, and the host checks that it was** (ADR-0043; slice 2 review M4):
        // after every answered encode the seat's held blocks are read back, and a seat the word
        // left holding any is a backend that kept state it was lent for one call. The adapter is
        // fenced, because whatever the word left behind belongs to no request.
        match self.get_seat_capacity(seat) {
            Ok((capacity, _)) if capacity.held_blocks == 0 => Ok(written),
            Ok(_) => {
                self.fence_post_callback();
                Err(PluginRefusal::MalformedBuffer { function })
            }
            Err(error) => Err(error),
        }
    }

    fn verify_rows(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        runs: &[crate::plugin::repr::VerifyRunInput<'_>],
        rows: &mut [&mut [f32]],
    ) -> PluginResult<u64> {
        let crossing = self.prepare_step(crate::plugin::overlap::StepWord::VerifyRows {
            executable,
            seat,
            runs,
            rows,
        })?;
        self.settle_crossed(crossing.cross())
    }

    fn commit_verified(
        &mut self,
        seat: &SeatContextRepr,
        commits: &[crate::plugin::repr::CommitVerifiedRepr],
    ) -> PluginResult<u64> {
        let function = GroupFunction::CommitVerified;
        self.admit_seat_call(seat, function, true)?;
        admit_commit_request(commits, self.verify_rows_of(seat), function)?;
        let commit = self
            .speculative_verify_table()?
            .commit_verified
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let commits_slice = SliceRepr::of(commits);
        let committed =
            self.model_state_out(function, 0_u64, |out| commit(seat, commits_slice, out))?;
        match admit_counted_answer(committed, commits.len(), function) {
            Ok(()) => Ok(committed),
            Err(error) => {
                self.fence_post_callback();
                Err(error)
            }
        }
    }

    fn attach_drafter(
        &mut self,
        target: &SeatContextRepr,
        drafter: &SeatContextRepr,
    ) -> PluginResult<()> {
        let function = GroupFunction::AttachDrafter;
        self.admit_seat_call(target, function, false)?;
        admit_drafter_pair(target, drafter, function)?;
        if !drafter.model.is_null() {
            self.admit_seat_owner(
                drafter.model,
                drafter.workspace,
                drafter.security,
                drafter.device_incarnation,
                function,
            )?;
            // **A drafter on another device, or one that spans, makes the target's step words
            // reach two devices** (TF-P02-121): neither model's `DEVICE_LOST` is ever narrowed to
            // one device again, whatever the backend answers here.
            let device_of = |adapter: &Self, workspace: WorkspaceHandle| {
                adapter
                    .workspaces
                    .get(&(workspace.0.raw, workspace.0.generation))
                    .map(|owner| (owner.device, owner.model))
            };
            if let (Some((target_device, target_model)), Some((drafter_device, drafter_model))) = (
                device_of(self, target.workspace),
                device_of(self, drafter.workspace),
            ) {
                let drafter_spans = self.sealed_loads.iter().any(|(load, sealed)| {
                    (sealed.0.raw, sealed.0.generation) == drafter_model
                        && self.spanning_loads.contains(load)
                });
                if target_device != drafter_device
                    || drafter_spans
                    || self.multi_device_models.contains(&drafter_model)
                {
                    self.multi_device_models
                        .try_reserve(2)
                        .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
                    self.multi_device_models.insert(target_model);
                    self.multi_device_models.insert(drafter_model);
                }
            }
        }
        let attach = self
            .speculative_verify_table()?
            .attach_drafter
            // Null exactly when `speculative-draft` is undeclared: the undeclared-capability
            // refusal, before anything crosses.
            .ok_or(PluginRefusal::CapabilityWithoutFunction {
                group: crate::plugin::groups::FunctionGroup::SpeculativeVerify,
                function,
                capability: "speculative-draft",
            })?;
        match ffi::call(function, || attach(target, drafter)) {
            Ok(()) => Ok(()),
            Err(error) => Err(self.fenced_if_uncertain(error)),
        }
    }

    fn draft(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        last_token: u32,
        out: &mut [u32],
    ) -> PluginResult<u64> {
        let crossing = self.prepare_step(crate::plugin::overlap::StepWord::Draft {
            executable,
            seat,
            last_token,
            out,
        })?;
        self.settle_crossed(crossing.cross())
    }

    fn let_go_drafting(&mut self, seat: &SeatContextRepr) -> PluginResult<()> {
        let function = GroupFunction::LetGoDrafting;
        // a seat word without the live-ticket rule: the word changes no row of a step in flight, whose seat the
        // backend lets go at its next pass boundary (ABI 86); admitted while draining, but a fenced adapter has no seat
        // to let go and answers as the bridge's lost worker does
        self.require(function)?;
        if self.post_callback_fenced {
            return Err(PluginRefusal::WorkerLost {
                incarnation: self.generation,
            });
        }
        seat.admit(function)?;
        self.admit_seat_owner(
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
            function,
        )?;
        let let_go = self
            .speculative_verify_table()?
            .let_go_drafting
            .ok_or(PluginRefusal::MissingOutput { function })?;
        match ffi::call(function, || let_go(seat)) {
            Ok(()) => Ok(()),
            Err(error) => Err(self.fenced_if_uncertain(error)),
        }
    }

    fn hold_drafting(&mut self, seat: &SeatContextRepr, held: bool) -> PluginResult<u64> {
        let function = GroupFunction::HoldDrafting;
        // a seat word without the live-ticket rule, as `let_go_drafting`: the promise changes, no row of a step does
        self.require(function)?;
        if self.post_callback_fenced {
            return Err(PluginRefusal::WorkerLost {
                incarnation: self.generation,
            });
        }
        seat.admit(function)?;
        self.admit_seat_owner(
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
            function,
        )?;
        let hold = self
            .speculative_verify_table()?
            .hold_drafting
            .ok_or(PluginRefusal::MissingOutput { function })?;
        self.model_state_out(function, 0_u64, |out| hold(seat, u32::from(held), out))
    }

    fn verify_call_rows(&mut self, workspace: &SeatContextRepr) -> PluginResult<u64> {
        let function = GroupFunction::VerifyCallRows;
        self.admit_workspace_call(workspace, function)?;
        let get = self
            .speculative_verify_table()?
            .verify_call_rows
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let answer = self.model_state_out(function, u64::MAX, |out| get(workspace, out))?;
        let Some(rows) = crate::plugin::repr::verify_call_rows_of(answer) else {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        };
        self.verify_call_rows
            .try_reserve(1)
            .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
        self.verify_call_rows
            .insert((workspace.model.0.raw, workspace.model.0.generation), rows);
        Ok(rows)
    }

    fn get_speech_patches(
        &mut self,
        model: crate::plugin::repr::ModelHandle,
        context: &crate::plugin::repr::ModelLoadContextRepr,
    ) -> PluginResult<crate::plugin::repr::SpeechPatchesInfoRepr> {
        use crate::plugin::repr::SpeechPatchesInfoRepr;
        let function = GroupFunction::GetSpeechPatches;
        self.require(function)?;
        context.admit(function)?;
        self.model_owner(model, context, function)?;
        let get = self
            .speech_patches_table()?
            .get_speech_patches
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let answer = self.model_state_out(function, SpeechPatchesInfoRepr::UNWRITTEN, |out| {
            get(model, context, out)
        })?;
        // A model that contradicts itself, or left a field unwritten, is one the host cannot size a request for.
        if answer.admit().is_err() {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.speech_patches
            .try_reserve(1)
            .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
        self.speech_patches
            .insert((model.0.raw, model.0.generation), answer);
        Ok(answer)
    }

    fn encode_reference(
        &mut self,
        model: crate::plugin::repr::ModelHandle,
        context: &crate::plugin::repr::ModelLoadContextRepr,
        samples: &[f32],
        latents: &mut [f32],
    ) -> PluginResult<u64> {
        use crate::plugin::repr::{MutSliceRepr, SliceRepr};
        let function = GroupFunction::EncodeReference;
        self.require(function)?;
        context.admit(function)?;
        self.model_owner(model, context, function)?;
        let info = self.get_speech_patches(model, context)?;
        let patches = info.admit_reference(samples.len(), latents.len())?;
        let encode = self
            .speech_patches_table()?
            .encode_reference
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let input = SliceRepr::of(samples);
        let destination = MutSliceRepr::of(latents);
        let answer = self.model_state_out(function, u64::MAX, |out| {
            encode(model, context, input, destination, out)
        })?;
        // A count other than the reference's patches has left latents the host cannot read.
        if answer != patches {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(answer)
    }

    fn prefill_speech(
        &mut self,
        executable: ExecutableHandle,
        workspace: &SeatContextRepr,
        rows: &[crate::plugin::repr::SpeechPrefillRowInput<'_>],
    ) -> PluginResult<Vec<crate::plugin::repr::SpeechPrefillAnswerRepr>> {
        use crate::plugin::repr::{MutSliceRepr, SliceRepr, SpeechPrefillAnswerRepr};
        let function = GroupFunction::PrefillSpeech;
        self.admit_seat_call(workspace, function, false)?;
        let info = self.speech_patches_of(workspace, function)?;
        crate::plugin::repr::admit_speech_prefill_rows(&info, rows)?;
        // the context names the workspace; each row's seat is held to every live ticket
        self.refuse_live_slots(
            workspace.workspace,
            rows.iter().map(|row| row.slot),
            function,
        )?;
        let run = self
            .speech_patches_table()?
            .prefill_speech
            .ok_or(PluginRefusal::MissingOutput { function })?;
        // Every pointer in the representations borrows `rows`, which outlives the call.
        let mut reprs: Vec<crate::plugin::repr::SpeechPrefillRowRepr> = Vec::new();
        try_reserve_exact_vec(&mut reprs, rows.len(), function)?;
        reprs.extend(rows.iter().map(|row| row.repr()));
        let mut answers = vec![SpeechPrefillAnswerRepr::UNWRITTEN; rows.len()];
        let answers_slice = MutSliceRepr::of(&mut answers);
        match ffi::call(function, || {
            run(executable, workspace, SliceRepr::of(&reprs), answers_slice)
        }) {
            Ok(()) => {}
            Err(error) => return Err(self.fenced_if_uncertain(error)),
        }
        // A row left unanswered, or a row tried behind one the pool refused, has left seats the host cannot account for.
        if SpeechPrefillAnswerRepr::admit_all(&answers, rows.len()).is_err() {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(answers)
    }

    fn step_speech_rows(
        &mut self,
        executable: ExecutableHandle,
        workspace: &SeatContextRepr,
        rows: &[crate::plugin::repr::SpeechStepInput<'_>],
        destinations: &mut [&mut [f32]],
    ) -> PluginResult<Vec<crate::plugin::repr::SpeechStepAnswerRepr>> {
        let mut answers = Vec::new();
        try_reserve_exact_vec(&mut answers, rows.len(), GroupFunction::StepSpeechRows)?;
        answers.resize(
            rows.len(),
            crate::plugin::repr::SpeechStepAnswerRepr::UNWRITTEN,
        );
        let crossing = self.prepare_step(crate::plugin::overlap::StepWord::StepSpeechRows {
            executable,
            seat: workspace,
            rows,
            destinations,
            answers: &mut answers,
        })?;
        self.settle_crossed(crossing.cross())?;
        Ok(answers)
    }

    fn begin_graph_load(
        &mut self,
        device: DeviceHandle,
        context: &ModelLoadContextRepr,
        artifact_bytes: &[u8],
        artifact_hash: ContentHashRepr,
        load: &crate::plugin::graph::GraphLoad<'_>,
    ) -> PluginResult<crate::plugin::repr::GraphLoadAnswerRepr> {
        let function = GroupFunction::BeginGraphLoad;
        let malformed = || PluginRefusal::MalformedBuffer { function };
        self.require(function)?;
        context.admit(function)?;
        let record = crate::plugin::graph::admit_graph_load(load, function)?;
        artifact_hash.to_hash().map_err(|_| malformed())?;
        // The worker's frame bound, applied in process too (ADR-0045 "The transport cap"): an
        // artifact that could not cross a worker frame with these ports is refused before any call.
        let bound =
            crate::plugin::graph::graph_artifact_bound(load.inputs.len() + load.outputs.len());
        if artifact_bytes.is_empty() || artifact_bytes.len() > bound {
            return Err(malformed());
        }
        self.device_owner(device, context.security, function)?;
        let device_key = (device.0.raw, device.0.generation);
        let device_context = self
            .device_contexts
            .get(&device_key)
            .copied()
            .ok_or_else(malformed)?;
        if self.closing_devices.contains(&device_key)
            || self.uncertain_begins.contains(&device_key)
            || Self::device_has_seal_reservation(&self.seal_reservations, device_key)
            || context.device_incarnation != device.0.generation
        {
            return Err(malformed());
        }
        let begin = self
            .tensor_graph_table()?
            .begin_graph_load
            .ok_or(PluginRefusal::MissingOutput { function })?;
        self.graph_models.try_reserve(1).map_err(|_| malformed())?;
        Self::reserve_set(&mut self.uncertain_begins, device_key, function)?;
        Self::reserve_fence(&mut self.closing_devices, device_key)?;
        self.make_room(true);
        Self::reserve_record(&mut self.model_loads, MAX_HOST_MODEL_RECORDS, function)?;
        Self::reserve_record(&mut self.load_workspaces, MAX_HOST_MODEL_RECORDS, function)?;
        Self::reserve_record(&mut self.workspaces, MAX_HOST_MODEL_RECORDS, function)?;
        Self::reserve_record(&mut self.graph_workspaces, MAX_HOST_MODEL_RECORDS, function)?;
        self.closing_devices.insert(device_key);
        let artifact = ArtifactRepr::of(artifact_hash, artifact_bytes);
        // Built from the ports this load borrows, which outlive the call.
        let representation = load.repr();
        let answered = ffi::call_out_preserved_by(
            function,
            crate::plugin::repr::GraphLoadAnswerRepr::UNWRITTEN,
            |left, right| left == right,
            |out| begin(device, context, &artifact, &representation, out),
        );
        let answer = match answered.result {
            Ok(answer) => answer,
            Err(error) => {
                self.closing_devices.remove(&device_key);
                if uncertain_backend_outcome(&error)
                    || !answered.output.load.is_null()
                    || !answered.output.workspace.is_null()
                {
                    self.uncertain_begins.insert(device_key);
                    self.fence_post_callback();
                }
                return Err(error);
            }
        };
        let load_key = (answer.load.0.raw, answer.load.0.generation);
        let workspace_key = (answer.workspace.0.raw, answer.workspace.0.generation);
        if crate::plugin::graph::admit_graph_load_answer(&answer, record.seats, function).is_err()
            || answer.load.0.generation != self.generation
            || answer.workspace.0.generation != self.generation
            || self.model_loads.contains_key(&load_key)
            || self.load_workspaces.contains_key(&load_key)
            || self.workspaces.contains_key(&workspace_key)
            || self
                .reclaimed
                .contains_key(&(KIND_LOAD, load_key.0, load_key.1))
            || self
                .reclaimed
                .contains_key(&(KIND_WORKSPACE, workspace_key.0, workspace_key.1))
        {
            self.closing_devices.remove(&device_key);
            self.uncertain_begins.insert(device_key);
            self.fence_post_callback();
            return Err(malformed());
        }
        let source = RetainedModelSourceAffiliation::of(&context.source_operation);
        self.model_loads.insert(
            load_key,
            ModelOwner {
                source,
                device: device_key,
                physical_device: device_context.physical_device,
                security: context.security,
            },
        );
        self.load_workspaces.insert(load_key, answer.workspace);
        self.workspaces.insert(
            workspace_key,
            WorkspaceOwner {
                source,
                model: (0, 0),
                device: device_key,
                security: context.security,
                released: false,
                aborted: false,
            },
        );
        self.graph_workspaces.insert(workspace_key, record);
        self.closing_devices.remove(&device_key);
        Ok(answer)
    }

    fn run_graph(
        &mut self,
        seat: &SeatContextRepr,
        requests: &mut [crate::plugin::graph::GraphRequest<'_, '_>],
    ) -> PluginResult<u64> {
        use crate::plugin::graph::{GraphAnswer, output_repr, tensor_repr};
        use crate::plugin::repr::{GraphOutputRepr, GraphRequestRepr, GraphTensorRepr};
        let function = GroupFunction::RunGraph;
        let malformed = || PluginRefusal::MalformedBuffer { function };
        let record = self.admit_graph_seat(seat, function)?;
        // **a call of the load in flight is collected first** (ABI 67)
        if self.graph_call_in_flight((seat.workspace.0.raw, seat.workspace.0.generation)) {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        crate::plugin::graph::admit_graph_run(&record, requests, function)?;
        crate::plugin::graph::admit_graph_transport(
            &crate::plugin::graph::run_graph_sizes(requests),
            function,
        )?;
        let run = self
            .tensor_graph_table()?
            .run_graph
            .ok_or(PluginRefusal::MissingOutput { function })?;
        // **The host's own copies** (ADR-0045): every descriptor the plugin is lent is built here
        // and every capacity is kept here. After the call only `rank`, `shape` and `written` are
        // read back from the lent array; a pointer or a capacity the plugin rewrote is never used.
        let mut tensors: Vec<Vec<GraphTensorRepr>> = Vec::new();
        let mut outputs: Vec<Vec<GraphOutputRepr>> = Vec::new();
        let mut capacities: Vec<Vec<u64>> = Vec::new();
        capacities
            .try_reserve_exact(requests.len())
            .map_err(|_| malformed())?;
        tensors
            .try_reserve_exact(requests.len())
            .map_err(|_| malformed())?;
        outputs
            .try_reserve_exact(requests.len())
            .map_err(|_| malformed())?;
        for request in requests.iter_mut() {
            tensors.push(request.inputs.iter().map(tensor_repr).collect());
            capacities.push(
                request
                    .outputs
                    .iter()
                    .map(|output| output.bytes.len() as u64)
                    .collect(),
            );
            outputs.push(request.outputs.iter_mut().map(output_repr).collect());
        }
        let mut representations: Vec<GraphRequestRepr> = Vec::new();
        representations
            .try_reserve_exact(requests.len())
            .map_err(|_| malformed())?;
        for (inputs, lent) in tensors.iter().zip(outputs.iter_mut()) {
            representations.push(GraphRequestRepr {
                struct_size: std::mem::size_of::<GraphRequestRepr>(),
                inputs: SliceRepr::of(inputs),
                outputs: MutSliceRepr::of(lent),
            });
        }
        let lent = SliceRepr::of(&representations);
        let answered = self.model_state_out(function, 0_u64, |out| run(seat, lent, out))?;
        let answers: Vec<Vec<GraphAnswer>> = outputs
            .iter()
            .map(|row| {
                row.iter()
                    .map(|output| GraphAnswer {
                        rank: output.rank,
                        shape: output.shape,
                        written: output.written,
                    })
                    .collect()
            })
            .collect();
        let inputs: Vec<&[crate::plugin::graph::GraphTensor<'_>]> =
            requests.iter().map(|request| request.inputs).collect();
        if answered != requests.len() as u64
            || crate::plugin::graph::admit_graph_answer(
                &record,
                &inputs,
                &capacities,
                &answers,
                function,
            )
            .is_err()
        {
            // **A backend fault**: an `Ok` answer that breaks a bound it was given.
            self.fence_post_callback();
            return Err(malformed());
        }
        for (request, row) in requests.iter_mut().zip(&answers) {
            for (output, answer) in request.outputs.iter_mut().zip(row) {
                output.rank = answer.rank;
                output.shape = answer.shape;
                output.written = answer.written;
            }
        }
        Ok(answered)
    }

    fn enqueue_graph(
        &mut self,
        seat: &SeatContextRepr,
        requests: &mut [crate::plugin::graph::GraphRequest<'_, '_>],
        ticket: u64,
    ) -> PluginResult<()> {
        use crate::plugin::graph::{GraphTensor, output_repr, tensor_repr};
        use crate::plugin::repr::{GraphOutputRepr, GraphRequestRepr, GraphTensorRepr};
        let function = GroupFunction::EnqueueGraph;
        let malformed = || PluginRefusal::MalformedBuffer { function };
        let refused = |status| PluginRefusal::PluginRefused { function, status };
        let record = self.admit_graph_seat(seat, function)?;
        crate::plugin::graph::admit_graph_run(&record, requests, function)?;
        crate::plugin::graph::admit_graph_transport(
            &crate::plugin::graph::run_graph_sizes(requests),
            function,
        )?;
        // **the call's own seats**: request `i` in seat `slot + i`, inside the load's seats
        let count = u32::try_from(requests.len()).map_err(|_| malformed())?;
        let end = seat.slot.checked_add(count).ok_or_else(malformed)?;
        if end > record.seats {
            return Err(malformed());
        }
        let workspace = (seat.workspace.0.raw, seat.workspace.0.generation);
        if self
            .graph_tickets
            .contains_key(&(workspace.0, workspace.1, ticket))
        {
            return Err(refused(crate::plugin::status::Status::INVALID));
        }
        if self.graph_tickets.len() >= crate::plugin::graph::GRAPH_MAX_IN_FLIGHT
            || self.graph_tickets.iter().any(|(key, live)| {
                (key.0, key.1) == workspace && live.slots.start < end && seat.slot < live.slots.end
            })
        {
            return Err(refused(crate::plugin::status::Status::BUSY));
        }
        let enqueue = self
            .tensor_graph_async_table()?
            .enqueue_graph
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let mut tensors: Vec<Vec<GraphTensorRepr>> = Vec::new();
        let mut outputs: Vec<Vec<GraphOutputRepr>> = Vec::new();
        tensors
            .try_reserve_exact(requests.len())
            .map_err(|_| malformed())?;
        outputs
            .try_reserve_exact(requests.len())
            .map_err(|_| malformed())?;
        let mut kept = GraphTicket {
            record,
            seat: *seat,
            slots: seat.slot..end,
            inputs: Vec::new(),
            capacities: Vec::new(),
            output_types: Vec::new(),
        };
        for request in requests.iter_mut() {
            tensors.push(request.inputs.iter().map(tensor_repr).collect());
            kept.inputs.push(
                request
                    .inputs
                    .iter()
                    .map(|tensor| GraphTensor {
                        port: tensor.port,
                        dtype: tensor.dtype,
                        rank: tensor.rank,
                        shape: tensor.shape,
                        bytes: &[],
                    })
                    .collect(),
            );
            kept.capacities.push(
                request
                    .outputs
                    .iter()
                    .map(|output| output.bytes.len() as u64)
                    .collect(),
            );
            kept.output_types.push(
                request
                    .outputs
                    .iter()
                    .map(|output| (output.port, output.dtype))
                    .collect(),
            );
            outputs.push(request.outputs.iter_mut().map(output_repr).collect());
        }
        let mut representations: Vec<GraphRequestRepr> = Vec::new();
        representations
            .try_reserve_exact(requests.len())
            .map_err(|_| malformed())?;
        for (inputs, lent) in tensors.iter().zip(outputs.iter_mut()) {
            representations.push(GraphRequestRepr {
                struct_size: std::mem::size_of::<GraphRequestRepr>(),
                inputs: SliceRepr::of(inputs),
                outputs: MutSliceRepr::of(lent),
            });
        }
        let lent = SliceRepr::of(&representations);
        // The inputs are read before this returns and no output pointer is kept (the group's contract).
        ffi::call(function, || enqueue(seat, lent, ticket))
            .map_err(|error| self.fenced_if_uncertain(error))?;
        self.graph_tickets
            .insert((workspace.0, workspace.1, ticket), kept);
        Ok(())
    }

    fn poll_graph(
        &mut self,
        seat: &SeatContextRepr,
        ticket: u64,
    ) -> PluginResult<crate::plugin::repr::StepStateRepr> {
        use crate::plugin::repr::StepStateRepr;
        let function = GroupFunction::PollGraph;
        self.admit_graph_seat(seat, function)?;
        self.live_graph_ticket(seat, ticket, function)?;
        let poll = self
            .tensor_graph_async_table()?
            .poll_graph
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let answer = self.model_state_out(function, StepStateRepr::UNWRITTEN, |out| {
            poll(seat, ticket, out)
        })?;
        if answer.admit().is_err() {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(answer)
    }

    fn collect_graph(
        &mut self,
        seat: &SeatContextRepr,
        ticket: u64,
        requests: &mut [crate::plugin::graph::GraphRequest<'_, '_>],
    ) -> PluginResult<u64> {
        use crate::plugin::graph::{GraphAnswer, output_repr};
        use crate::plugin::repr::{GraphOutputRepr, GraphRequestRepr, GraphTensorRepr};
        let function = GroupFunction::CollectGraph;
        let malformed = || PluginRefusal::MalformedBuffer { function };
        self.require_cleanup(function)?;
        seat.admit(function)?;
        let live = self.live_graph_ticket(seat, ticket, function)?;
        // **the destinations are the ones the ticket was admitted for**, before any write: as many requests, no inputs,
        // and every output its port, type and capacity
        if requests.len() != live.capacities.len()
            || requests
                .iter()
                .zip(&live.capacities)
                .zip(&live.output_types)
                .any(|((request, capacities), types)| {
                    !request.inputs.is_empty()
                        || request.outputs.len() != capacities.len()
                        || request.outputs.iter().zip(capacities).zip(types).any(
                            |((output, capacity), (port, dtype))| {
                                output.bytes.len() as u64 != *capacity
                                    || output.port != *port
                                    || output.dtype != *dtype
                            },
                        )
                })
        {
            return Err(malformed());
        }
        let collect = self
            .tensor_graph_async_table()?
            .collect_graph
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let lost = self.loss_scope(&live.seat);
        let mut outputs: Vec<Vec<GraphOutputRepr>> = Vec::new();
        outputs
            .try_reserve_exact(requests.len())
            .map_err(|_| malformed())?;
        for request in requests.iter_mut() {
            outputs.push(request.outputs.iter_mut().map(output_repr).collect());
        }
        let empty: [GraphTensorRepr; 0] = [];
        let mut representations: Vec<GraphRequestRepr> = Vec::new();
        representations
            .try_reserve_exact(requests.len())
            .map_err(|_| malformed())?;
        for lent in &mut outputs {
            representations.push(GraphRequestRepr {
                struct_size: std::mem::size_of::<GraphRequestRepr>(),
                inputs: SliceRepr::of(&empty),
                outputs: MutSliceRepr::of(lent),
            });
        }
        let lent = SliceRepr::of(&representations);
        let key = (seat.workspace.0.raw, seat.workspace.0.generation, ticket);
        let answer =
            ffi::call_out_unwitnessed(function, 0_u64, |out| collect(seat, ticket, lent, out));
        let answered = match answer {
            Ok(value) => {
                self.graph_tickets.remove(&key);
                value
            }
            Err(error) => {
                self.retire_collected_graph(seat, ticket, &error);
                return Err(self.settle_loss(function, error, lost));
            }
        };
        let answers: Vec<Vec<GraphAnswer>> = outputs
            .iter()
            .map(|row| {
                row.iter()
                    .map(|output| GraphAnswer {
                        rank: output.rank,
                        shape: output.shape,
                        written: output.written,
                    })
                    .collect()
            })
            .collect();
        let inputs: Vec<&[crate::plugin::graph::GraphTensor<'_>]> =
            live.inputs.iter().map(Vec::as_slice).collect();
        if answered != requests.len() as u64
            || crate::plugin::graph::admit_graph_answer(
                &live.record,
                &inputs,
                &live.capacities,
                &answers,
                function,
            )
            .is_err()
        {
            self.fence_post_callback();
            return Err(malformed());
        }
        for (request, row) in requests.iter_mut().zip(&answers) {
            for (output, answer) in request.outputs.iter_mut().zip(row) {
                output.rank = answer.rank;
                output.shape = answer.shape;
                output.written = answer.written;
            }
        }
        Ok(answered)
    }

    fn release_seat(&mut self, seat: &SeatContextRepr) -> PluginResult<()> {
        let function = GroupFunction::ReleaseSeat;
        self.admit_seat_call(seat, function, true)?;
        let release = self
            .model_execution_state_table()?
            .release_seat
            .ok_or(PluginRefusal::MissingOutput { function })?;
        match ffi::call(function, || release(seat)) {
            Ok(()) => Ok(()),
            Err(error) => Err(self.fenced_if_uncertain(error)),
        }
    }

    // ---- serving support (ADR-0037, group 16) ---------------------------------------------------

    fn set_prefix_store_budget(&mut self, seat: &SeatContextRepr, bytes: u64) -> PluginResult<()> {
        let function = GroupFunction::SetPrefixStoreBudget;
        self.admit_seat_call(seat, function, false)?;
        let set = self
            .serving_support_table()?
            .set_prefix_store_budget
            .ok_or(PluginRefusal::MissingOutput { function })?;
        match ffi::call(function, || set(seat, bytes)) {
            Ok(()) => Ok(()),
            Err(error) => Err(self.fenced_if_uncertain(error)),
        }
    }

    fn get_placement_ledger(
        &mut self,
        seat: &SeatContextRepr,
    ) -> PluginResult<PlacementLedgerRepr> {
        let function = GroupFunction::GetPlacementLedger;
        self.admit_seat_call(seat, function, false)?;
        let ledger = self
            .serving_support_table()?
            .get_placement_ledger
            .ok_or(PluginRefusal::MissingOutput { function })?;
        // Every word a value the admission refuses, so a callback that wrote nothing is refused
        // rather than read as a ledger of zeros.
        let witness = unwritten_ledger();
        let answer = self.model_state_out(function, witness, |out| ledger(seat, out))?;
        // **The ledger's one missing figure, from group 19 where it is declared** (ADR-0040 §4):
        // what a disk tier streams, held to the disk ceiling of the model's load. A backend without
        // the group streams nothing, and its ledger is held to the rule it always was.
        let weights_on_disk = if self.tables.weight_streaming.as_ref()?.is_some() {
            self.get_weights_on_disk(seat)
                .map_err(as_ledger_refusal)?
                .weights_on_disk
        } else {
            0
        };
        if let Err(error) = answer.admit(weights_on_disk) {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(answer)
    }

    fn get_weights_on_disk(
        &mut self,
        seat: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::WeightsOnDiskRepr> {
        let function = GroupFunction::GetWeightsOnDisk;
        self.admit_seat_call(seat, function, false)?;
        let get = self
            .tables
            .weight_streaming
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::WeightStreaming,
                capability: "weight-streaming",
            })?
            .get_weights_on_disk
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let answer = self.model_state_out(
            function,
            crate::plugin::repr::WeightsOnDiskRepr::UNWRITTEN,
            |out| get(seat, out),
        )?;
        let ceiling = disk_ceiling_of(
            self.sealed_loads.iter(),
            |load| self.disk_ceilings.get(load).copied(),
            seat.model,
        );
        if let Err(error) = admit_weights_on_disk(&answer, ceiling, function) {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(answer)
    }

    fn get_unit_tiers(
        &mut self,
        seat: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::UnitTierLedgerRepr> {
        let function = GroupFunction::GetUnitTiers;
        self.admit_seat_call(seat, function, false)?;
        let get = self
            .tables
            .weight_streaming
            .as_ref()?
            .ok_or(PluginRefusal::CapabilityWithoutGroup {
                group: crate::plugin::groups::FunctionGroup::WeightStreaming,
                capability: "weight-streaming",
            })?
            .get_unit_tiers
            .ok_or(PluginRefusal::CapabilityWithoutFunction {
                group: crate::plugin::groups::FunctionGroup::WeightStreaming,
                function,
                capability: "unit-tiers",
            })?;
        let answer = self.model_state_out(
            function,
            crate::plugin::repr::UnitTierLedgerRepr::UNWRITTEN,
            |out| get(seat, out),
        )?;
        let ceiling = disk_ceiling_of(
            self.sealed_loads.iter(),
            |load| self.disk_ceilings.get(load).copied(),
            seat.model,
        );
        let homes_set = disk_ceiling_of(
            self.sealed_loads.iter(),
            |load| self.unit_homes.get(load).map(|set| u64::from(*set)),
            seat.model,
        ) != 0;
        if let Err(error) = crate::plugin::repr::admit_unit_tiers(&answer, ceiling, homes_set) {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(answer)
    }

    fn get_stage_ledger(
        &mut self,
        seat: &SeatContextRepr,
        stage: u32,
    ) -> PluginResult<PlacementLedgerRepr> {
        let function = GroupFunction::GetStageLedger;
        self.admit_seat_call(seat, function, false)?;
        admit_stage_index(stage, function)?;
        let get = self
            .device_span_table()?
            .get_stage_ledger
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let answer =
            self.model_state_out(function, unwritten_ledger(), |out| get(seat, stage, out))?;
        let ceiling = disk_ceiling_of(
            self.sealed_loads.iter(),
            |load| self.disk_ceilings.get(load).copied(),
            seat.model,
        );
        if let Err(error) = admit_stage_ledger(&answer, ceiling, function) {
            self.fence_post_callback();
            return Err(error);
        }
        Ok(answer)
    }

    fn get_precision_plan(
        &mut self,
        seat: &SeatContextRepr,
        out: &mut [crate::plugin::repr::PrecisionRoleRepr],
    ) -> PluginResult<u64> {
        let function = GroupFunction::GetPrecisionPlan;
        self.admit_seat_call(seat, function, false)?;
        admit_precision_destination(out.len(), function)?;
        let get = self
            .compute_precision_table()?
            .get_precision_plan
            .ok_or(PluginRefusal::MissingOutput { function })?;
        out.fill(crate::plugin::repr::PrecisionRoleRepr::UNWRITTEN);
        let destination = MutSliceRepr::of(out);
        let written = self.model_state_out(function, u64::MAX, |written| {
            get(seat, destination, written)
        })?;
        let admitted = usize::try_from(written)
            .ok()
            .and_then(|count| out.get(..count))
            .is_some_and(|plan| crate::plugin::repr::admit_effective_plan(plan, function).is_ok());
        if !admitted {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(written)
    }

    fn get_tensor_links(
        &mut self,
        seat: &SeatContextRepr,
        out: &mut [crate::plugin::repr::TensorLinkRepr],
    ) -> PluginResult<u64> {
        let function = GroupFunction::GetTensorLinks;
        self.admit_seat_call(seat, function, false)?;
        admit_links_destination(out.len(), function)?;
        let get = self
            .tensor_span_table()?
            .get_tensor_links
            .ok_or(PluginRefusal::MissingOutput { function })?;
        out.fill(crate::plugin::repr::TensorLinkRepr::UNWRITTEN);
        let destination = MutSliceRepr::of(out);
        let written = self.model_state_out(function, u64::MAX, |written| {
            get(seat, destination, written)
        })?;
        let admitted = usize::try_from(written)
            .ok()
            .and_then(|count| out.get(..count))
            .is_some_and(|links| crate::plugin::repr::admit_tensor_links(links).is_ok());
        if !admitted {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(written)
    }

    fn get_tensor_composition(
        &mut self,
        seat: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::TensorCompositionRepr> {
        use crate::plugin::repr::TensorCompositionRepr;
        let function = GroupFunction::GetTensorComposition;
        self.admit_seat_call(seat, function, false)?;
        let get = self
            .tensor_composition_table()?
            .get_tensor_composition
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let answer = self.model_state_out(function, TensorCompositionRepr::UNWRITTEN, |out| {
            get(seat, out)
        })?;
        if answer.admit().is_err() {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(answer)
    }

    fn publish_prefix(
        &mut self,
        share: &crate::plugin::repr::PrefixShareRepr,
    ) -> PluginResult<u32> {
        let function = GroupFunction::PublishPrefix;
        self.admit_share_call(share, function)?;
        let publish = self
            .cache_sharing_table()?
            .publish_prefix
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let published = self.model_state_out(function, 0_u32, |out| publish(share, out))?;
        if published > 1 {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(published)
    }

    fn attach_prefix(&mut self, share: &crate::plugin::repr::PrefixShareRepr) -> PluginResult<u64> {
        let function = GroupFunction::AttachPrefix;
        self.admit_share_call(share, function)?;
        let attach = self
            .cache_sharing_table()?
            .attach_prefix
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let attached = self.model_state_out(function, 0_u64, |out| attach(share, out))?;
        // All of what was asked or none: a seat standing at another count is a seat whose prefix
        // the host cannot describe.
        if attached != 0 && attached != share.positions {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(attached)
    }

    fn drop_prefix(&mut self, share: &crate::plugin::repr::PrefixShareRepr) -> PluginResult<u32> {
        let function = GroupFunction::DropPrefix;
        self.admit_share_call(share, function)?;
        // a handle being exported stays held until its move is collected (ABI 54)
        if self.transfers.holds_handle(share.workspace, share.handle) {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        let drop_prefix = self
            .cache_sharing_table()?
            .drop_prefix
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let held = self.model_state_out(function, 0_u32, |out| drop_prefix(share, out))?;
        if held > 1 {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(held)
    }

    fn get_prefix_holding(
        &mut self,
        share: &crate::plugin::repr::PrefixShareRepr,
    ) -> PluginResult<crate::plugin::repr::PrefixHoldingRepr> {
        use crate::plugin::repr::PrefixHoldingRepr;
        let function = GroupFunction::GetPrefixHolding;
        self.admit_share_call(share, function)?;
        let get = self
            .cache_sharing_table()?
            .get_prefix_holding
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let answer = self.model_state_out(function, PrefixHoldingRepr::UNWRITTEN, |out| {
            get(share, out)
        })?;
        if answer.admit().is_err() {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(answer)
    }

    fn spill_prefix(
        &mut self,
        share: &crate::plugin::repr::PrefixShareRepr,
        blocks: u64,
    ) -> PluginResult<u64> {
        let function = GroupFunction::SpillPrefix;
        self.admit_share_call(share, function)?;
        if blocks == 0 {
            return Ok(0);
        }
        let spill = self
            .cache_sharing_table()?
            .spill_prefix
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let planned =
            self.model_state_out(function, u64::MAX, |moved| spill(share, blocks, moved))?;
        if planned > blocks {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(planned)
    }

    // ---- recurrent-state snapshots (ADR-0053, ABI 27 group 29) ---------------------------------

    fn set_snapshot_budget(&mut self, seat: &SeatContextRepr, bytes: u64) -> PluginResult<()> {
        let function = GroupFunction::SetSnapshotBudget;
        self.admit_seat_call(seat, function, false)?;
        let set = self
            .recurrent_snapshots_table()?
            .set_snapshot_budget
            .ok_or(PluginRefusal::MissingOutput { function })?;
        match ffi::call(function, || set(seat, bytes)) {
            Ok(()) => Ok(()),
            Err(error) => Err(self.fenced_if_uncertain(error)),
        }
    }

    fn get_snapshot_store(
        &mut self,
        seat: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::SnapshotStoreRepr> {
        use crate::plugin::repr::SnapshotStoreRepr;
        let function = GroupFunction::GetSnapshotStore;
        self.admit_seat_call(seat, function, false)?;
        let get = self
            .recurrent_snapshots_table()?
            .get_snapshot_store
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let answer =
            self.model_state_out(function, SnapshotStoreRepr::UNWRITTEN, |out| get(seat, out))?;
        // A store whose counts contradict each other is a backend the host cannot plan over: the
        // same fence as group 28's holding answer.
        if answer.admit().is_err() {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(answer)
    }

    // ---- seat lifecycle (ADR-0067, ABI 41 group 38) --------------------------------------------

    fn acquire_seat(
        &mut self,
        workspace: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::SeatAcquireRepr> {
        use crate::plugin::repr::SeatAcquireRepr;
        let function = GroupFunction::AcquireSeat;
        self.admit_workspace_call(workspace, function)?;
        let acquire = self
            .seat_lifecycle_table()?
            .acquire_seat
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let answer = self.model_state_out(function, SeatAcquireRepr::UNWRITTEN, |out| {
            acquire(workspace, out)
        })?;
        // An id with no pool refused, or a pool refused beside an id, is a backend that took a seat
        // the host was never told of or told of one it was not given: the same fence as group 29's.
        if answer.admit().is_err() {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(answer)
    }

    fn retire_seat(&mut self, seat: &SeatContextRepr) -> PluginResult<()> {
        let function = GroupFunction::RetireSeat;
        self.admit_seat_call(seat, function, true)?;
        let retire = self
            .seat_lifecycle_table()?
            .retire_seat
            .ok_or(PluginRefusal::MissingOutput { function })?;
        match ffi::call(function, || retire(seat)) {
            Ok(()) => Ok(()),
            Err(error) => Err(self.fenced_if_uncertain(error)),
        }
    }

    fn get_seat_supply(
        &mut self,
        workspace: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::SeatSupplyRepr> {
        use crate::plugin::repr::SeatSupplyRepr;
        let function = GroupFunction::GetSeatSupply;
        self.admit_workspace_call(workspace, function)?;
        let get = self
            .seat_lifecycle_table()?
            .get_seat_supply
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let answer = self.model_state_out(function, SeatSupplyRepr::UNWRITTEN, |out| {
            get(workspace, out)
        })?;
        if answer.admit().is_err() {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(answer)
    }

    fn pin_seat(&mut self, seat: &SeatContextRepr, pinned: u32) -> PluginResult<()> {
        let function = GroupFunction::PinSeat;
        self.admit_seat_call(seat, function, false)?;
        if pinned > 1 {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let pin = self
            .seat_lifecycle_table()?
            .pin_seat
            .ok_or(PluginRefusal::MissingOutput { function })?;
        match ffi::call(function, || pin(seat, pinned)) {
            Ok(()) => Ok(()),
            Err(error) => Err(self.fenced_if_uncertain(error)),
        }
    }

    fn spill_seat(&mut self, seat: &SeatContextRepr, blocks: u64) -> PluginResult<u64> {
        let function = GroupFunction::SpillSeat;
        self.admit_seat_call(seat, function, false)?;
        if blocks == 0 {
            return Ok(0);
        }
        let spill = self
            .seat_lifecycle_table()?
            .spill_seat
            .ok_or(PluginRefusal::MissingOutput { function })?;
        match ffi::call_out(function, u64::MAX, |moved| spill(seat, blocks, moved)) {
            Ok(moved) if moved <= blocks => Ok(moved),
            Ok(_) => {
                self.fence_post_callback();
                Err(PluginRefusal::MalformedBuffer { function })
            }
            Err(error) => Err(self.fenced_if_uncertain(error)),
        }
    }

    // ---- prefix transfer images (ADR-0054, ABI 28 group 30) ------------------------------------

    fn export_prefix(
        &mut self,
        transfer: &crate::plugin::repr::PrefixTransferRepr,
        destination: &mut [u8],
    ) -> PluginResult<u64> {
        let function = GroupFunction::ExportPrefix;
        let window = destination.len();
        self.admit_transfer_call(transfer, window, function)?;
        let export = self
            .prefix_transfer_table()?
            .export_prefix
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let slice = MutSliceRepr::of(destination);
        let answer = self.model_state_out(function, 0_u64, |out| export(transfer, slice, out))?;
        // A read answering another length is a window the host cannot say it holds, and a query
        // past the largest image is one no read could name: the same fence as an attach's count.
        if !transfer.answer_in_bounds(function, window, answer) {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(answer)
    }

    fn import_prefix(
        &mut self,
        transfer: &crate::plugin::repr::PrefixTransferRepr,
        source: &[u8],
    ) -> PluginResult<u64> {
        let function = GroupFunction::ImportPrefix;
        let window = source.len();
        self.admit_transfer_call(transfer, window, function)?;
        let import = self
            .prefix_transfer_table()?
            .import_prefix
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let slice = SliceRepr::of(source);
        let answer = self.model_state_out(function, 0_u64, |out| import(transfer, slice, out))?;
        // A seat standing anywhere but the image's positions, or one a window short of the image,
        // is a seat whose prefix the host cannot describe.
        if !transfer.answer_in_bounds(function, window, answer) {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(answer)
    }

    // ---- seat images (ABI 49 group 43) ---------------------------------------------------------

    fn export_seat(
        &mut self,
        image: &crate::plugin::repr::SeatImageRepr,
        destination: &mut [u8],
    ) -> PluginResult<u64> {
        let function = GroupFunction::ExportSeat;
        let window = destination.len();
        self.admit_seat_image_call(image, window, function)?;
        let export = self
            .seat_image_table()?
            .export_seat
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let slice = MutSliceRepr::of(destination);
        let answer = self.model_state_out(function, 0_u64, |out| export(image, slice, out))?;
        // A read answering another length is a window the host cannot say it holds, and a query
        // past the largest image is one no read could name: group 30's fence.
        if !image.export_answer_in_bounds(answer) {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(answer)
    }

    fn import_seat(
        &mut self,
        image: &crate::plugin::repr::SeatImageRepr,
        source: &[u8],
    ) -> PluginResult<crate::plugin::repr::SeatImageAnswerRepr> {
        use crate::plugin::repr::SeatImageAnswerRepr;
        let function = GroupFunction::ImportSeat;
        let window = source.len();
        self.admit_seat_image_call(image, window, function)?;
        let import = self
            .seat_image_table()?
            .import_seat
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let slice = SliceRepr::of(source);
        let answer = self.model_state_out(function, SeatImageAnswerRepr::UNWRITTEN, |out| {
            import(image, slice, out)
        })?;
        // A seat standing anywhere but the range's end, a pool refused beside positions, or a
        // window short of the image answering a seat: a seat the host cannot describe.
        if !image.import_answer_in_bounds(window, &answer) {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(answer)
    }

    fn get_seat_image_limits(
        &mut self,
        workspace: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::SeatImageLimitsRepr> {
        use crate::plugin::repr::SeatImageLimitsRepr;
        let function = GroupFunction::GetSeatImageLimits;
        self.admit_workspace_call(workspace, function)?;
        let get = self
            .seat_image_table()?
            .get_seat_image_limits
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let answer = self.model_state_out(function, SeatImageLimitsRepr::UNWRITTEN, |out| {
            get(workspace, out)
        })?;
        if answer.admit().is_err() {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(answer)
    }

    // ---- asynchronous prefix transfers (ABI 54 group 44) ----------------------------------------

    fn register_region(
        &mut self,
        workspace: &SeatContextRepr,
        mut region: crate::plugin::ffi::TransferRegion,
    ) -> PluginResult<u64> {
        let function = GroupFunction::RegisterRegion;
        let bytes = region.len();
        self.admit_workspace_call(workspace, function)?;
        let limits = self.get_transfer_async_limits(workspace)?;
        if !region.aligned_to(limits.alignment) {
            // the region's address is a multiple of `TRANSFER_REGION_ALIGN` on every system: a backend that asks more
            // than the region has is named, never rounded
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::UNSUPPORTED,
            });
        }
        let model = (workspace.model.0.raw, workspace.model.0.generation);
        let registered: u64 = self
            .transfers
            .regions
            .iter()
            .filter(|(key, _)| (key.0, key.1) == model)
            .map(|(_, region)| region.len())
            .sum();
        if bytes == 0 || !bytes.is_multiple_of(limits.alignment) {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        if registered.saturating_add(bytes) > limits.max_registered_bytes {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        let register = self
            .prefix_transfer_async_table()?
            .register_region
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let slice = region.repr();
        let id = self.model_state_out(function, u64::MAX, |out| register(workspace, slice, out))?;
        if self.transfers.regions.contains_key(&(model.0, model.1, id)) {
            // an id already naming another region: the host could no longer say which memory is which
            self.fence_post_callback();
            std::mem::forget(region);
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.transfers
            .regions
            .insert((model.0, model.1, id), std::sync::Arc::new(region));
        Ok(id)
    }

    fn unregister_region(&mut self, workspace: &SeatContextRepr, region: u64) -> PluginResult<()> {
        let function = GroupFunction::UnregisterRegion;
        self.require_cleanup(function)?;
        workspace.admit(function)?;
        self.admit_seat_owner(
            workspace.model,
            workspace.workspace,
            workspace.security,
            workspace.device_incarnation,
            function,
        )?;
        let key = (workspace.model.0.raw, workspace.model.0.generation, region);
        if !self.transfers.regions.contains_key(&key) {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::INVALID,
            });
        }
        // a region lent to a writer, or (ABI 76) one of the backend's memory any other handle still reads, stays
        let held_elsewhere = self.transfers.regions.get(&key).is_some_and(|held| {
            held.has_writer() || (held.backend_memory() && std::sync::Arc::strong_count(held) > 1)
        });
        if held_elsewhere || self.transfers.region_in_use(key) {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        let unregister = self
            .prefix_transfer_async_table()?
            .unregister_region
            .ok_or(PluginRefusal::MissingOutput { function })?;
        match ffi::call(function, || unregister(workspace, region)) {
            Ok(()) => {
                self.transfers.regions.remove(&key);
                self.transfers.parts.remove(&key);
                Ok(())
            }
            // an uncertain answer keeps the memory: the device may still hold it
            Err(error) => Err(self.fenced_if_uncertain(error)),
        }
    }

    fn stage_side_rows(
        &mut self,
        workspace: &SeatContextRepr,
        rows: &crate::plugin::repr::StepSideRows,
    ) -> PluginResult<()> {
        let function = GroupFunction::StageSideRows;
        self.admit_workspace_call(workspace, function)?;
        let steps = rows.steps();
        // every pointer borrows `steps` and `rows`, which outlive the call
        let repr = rows.repr(&steps);
        repr.admit()?;
        let stage = self
            .step_side_rows_table()?
            .stage_side_rows
            .ok_or(PluginRefusal::MissingOutput { function })?;
        match ffi::call(function, || stage(workspace, &repr)) {
            Ok(()) => Ok(()),
            Err(error) => Err(self.fenced_if_uncertain(error)),
        }
    }

    fn stage_side_rows_behind(
        &mut self,
        workspace: &SeatContextRepr,
        ticket: u64,
        rows: &crate::plugin::repr::StepSideRows,
    ) -> PluginResult<()> {
        let function = GroupFunction::StageSideRowsBehind;
        self.admit_workspace_call(workspace, function)?;
        let steps = rows.steps();
        // every pointer borrows `steps` and `rows`, which outlive the call
        let repr = rows.repr(&steps);
        repr.admit()?;
        let stage = self.step_side_rows_table()?.stage_side_rows_behind.ok_or(
            PluginRefusal::CapabilityWithoutFunction {
                group: crate::plugin::groups::FunctionGroup::StepSideRows,
                function,
                capability: "side-rows-behind",
            },
        )?;
        match ffi::call(function, || stage(workspace, ticket, &repr)) {
            Ok(()) => Ok(()),
            Err(error) => Err(self.fenced_if_uncertain(error)),
        }
    }

    fn lend_region(&mut self, workspace: &SeatContextRepr, bytes: u64) -> PluginResult<u64> {
        let function = GroupFunction::LendRegion;
        self.admit_workspace_call(workspace, function)?;
        let limits = self.get_transfer_async_limits(workspace)?;
        let page = crate::plugin::ffi::TRANSFER_PAGE_BYTES as u64;
        if bytes == 0
            || limits.alignment == 0
            || !bytes.is_multiple_of(limits.alignment)
            || !bytes.is_multiple_of(page)
            || usize::try_from(bytes).is_err()
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let model = (workspace.model.0.raw, workspace.model.0.generation);
        let registered: u64 = self
            .transfers
            .regions
            .iter()
            .filter(|(key, _)| (key.0, key.1) == model)
            .map(|(_, region)| region.len())
            .sum();
        if registered.saturating_add(bytes) > limits.max_registered_bytes {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        let lend = self
            .region_lending_table()?
            .lend_region
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let answer = self.model_state_out(
            function,
            crate::plugin::repr::LentRegionRepr::UNWRITTEN,
            |out| lend(workspace, bytes, out),
        )?;
        // an answer past the word's bound, an id already naming a region, or memory over another region's: the host
        // could no longer say which memory is which, and the backend's memory is never freed by the host
        let overlaps = self.transfers.regions.values().any(|held| {
            let start = held.address();
            start < answer.address.saturating_add(answer.bytes)
                && answer.address < start.saturating_add(held.len())
        });
        let region = answer
            .admit(bytes, limits.alignment)
            .ok()
            .and_then(|()| crate::plugin::ffi::TransferRegion::backend_lent(&answer));
        let Some(region) = region else {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        };
        if overlaps
            || self
                .transfers
                .regions
                .contains_key(&(model.0, model.1, answer.region))
        {
            // the backend's memory is never the host's to free: the region is forgotten with the fence
            std::mem::forget(region);
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.transfers.regions.insert(
            (model.0, model.1, answer.region),
            std::sync::Arc::new(region),
        );
        Ok(answer.region)
    }

    fn transfer_region(
        &mut self,
        workspace: &SeatContextRepr,
        region: u64,
    ) -> PluginResult<&mut [u8]> {
        let function = GroupFunction::PollTransfer;
        workspace.admit(function)?;
        self.admit_seat_owner(
            workspace.model,
            workspace.workspace,
            workspace.security,
            workspace.device_incarnation,
            function,
        )?;
        let key = (workspace.model.0.raw, workspace.model.0.generation, region);
        if self.transfers.region_in_use(key) {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::BUSY,
            });
        }
        let Some(held) = self.transfers.regions.get_mut(&key) else {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::INVALID,
            });
        };
        // a reader holding the region keeps the host from writing it
        std::sync::Arc::get_mut(held)
            .map(crate::plugin::ffi::TransferRegion::bytes_mut)
            .ok_or(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::BUSY,
            })
    }

    fn share_transfer_region(
        &mut self,
        workspace: &SeatContextRepr,
        region: u64,
        (offset, length): (u64, u64),
    ) -> PluginResult<std::sync::Arc<crate::plugin::ffi::RegionPart>> {
        let function = GroupFunction::PollTransfer;
        workspace.admit(function)?;
        self.admit_seat_owner(
            workspace.model,
            workspace.workspace,
            workspace.security,
            workspace.device_incarnation,
            function,
        )?;
        let key = (workspace.model.0.raw, workspace.model.0.generation, region);
        let refused = |status| PluginRefusal::PluginRefused { function, status };
        let held = self
            .transfers
            .regions
            .get(&key)
            .ok_or(refused(crate::plugin::status::Status::INVALID))?;
        // a region lent to a writer is shared with no reader until the writer ends
        if held.has_writer() || self.transfers.export_into(key, (offset, length)) {
            return Err(refused(crate::plugin::status::Status::BUSY));
        }
        let part = crate::plugin::ffi::RegionPart::of(held, offset, length)
            .map(std::sync::Arc::new)
            .ok_or(refused(crate::plugin::status::Status::INVALID))?;
        let parts = self.transfers.parts.entry(key).or_default();
        parts.retain(|part| part.strong_count() > 0);
        parts.push(std::sync::Arc::downgrade(&part));
        Ok(part)
    }

    fn region_writer(
        &mut self,
        workspace: &SeatContextRepr,
        region: u64,
    ) -> PluginResult<crate::plugin::ffi::RegionWriter> {
        let function = GroupFunction::PollTransfer;
        workspace.admit(function)?;
        self.admit_seat_owner(
            workspace.model,
            workspace.workspace,
            workspace.security,
            workspace.device_incarnation,
            function,
        )?;
        let key = (workspace.model.0.raw, workspace.model.0.generation, region);
        let busy = PluginRefusal::PluginRefused {
            function,
            status: crate::plugin::status::Status::BUSY,
        };
        if self.transfers.region_in_use(key) {
            return Err(busy);
        }
        let held = self
            .transfers
            .regions
            .get_mut(&key)
            .ok_or(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::INVALID,
            })?;
        crate::plugin::ffi::RegionWriter::lend(held).ok_or(busy)
    }

    fn enqueue_export_prefix(
        &mut self,
        transfer: &crate::plugin::repr::PrefixTransferRepr,
        segments: &[crate::plugin::repr::TransferSegmentRepr],
        ticket: u64,
    ) -> PluginResult<()> {
        let function = GroupFunction::EnqueueExportPrefix;
        self.require(function)?;
        transfer.admit(function)?;
        let workspace = Self::transfer_workspace(transfer);
        self.admit_seat_owner(
            workspace.model,
            workspace.workspace,
            workspace.security,
            workspace.device_incarnation,
            function,
        )?;
        self.admit_transfer_enqueue(
            &workspace,
            (transfer.offset, transfer.image_bytes, None),
            segments,
            ticket,
            function,
        )?;
        let enqueue = self
            .prefix_transfer_async_table()?
            .enqueue_export_prefix
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let slice = SliceRepr::of(segments);
        match ffi::call(function, || enqueue(transfer, slice, ticket)) {
            Ok(()) => {
                self.note_transfer(
                    &workspace,
                    ticket,
                    TransferTicket::of(
                        crate::plugin::repr::TRANSFER_KIND_EXPORT,
                        transfer.image_bytes,
                        &workspace,
                        None,
                        Some(transfer.share.handle),
                        0,
                        segments,
                    )
                    .at(transfer.offset),
                );
                Ok(())
            }
            Err(error) => Err(self.fenced_if_uncertain(error)),
        }
    }

    fn enqueue_import_prefix(
        &mut self,
        transfer: &crate::plugin::repr::PrefixTransferRepr,
        segments: &[crate::plugin::repr::TransferSegmentRepr],
        ticket: u64,
    ) -> PluginResult<()> {
        let function = GroupFunction::EnqueueImportPrefix;
        self.require(function)?;
        transfer.admit(function)?;
        let workspace = Self::transfer_workspace(transfer);
        self.admit_seat_owner(
            workspace.model,
            workspace.workspace,
            workspace.security,
            workspace.device_incarnation,
            function,
        )?;
        // a window may ride beside its own chain's windows in flight (ABI 60), asked of the enqueue's admission
        self.refuse_live_steps(transfer.share.workspace, [transfer.share.slot], function)?;
        self.admit_transfer_enqueue(
            &workspace,
            (
                transfer.offset,
                transfer.image_bytes,
                Some(transfer.share.slot),
            ),
            segments,
            ticket,
            function,
        )?;
        let enqueue = self
            .prefix_transfer_async_table()?
            .enqueue_import_prefix
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let slice = SliceRepr::of(segments);
        let completes = transfer
            .offset
            .checked_add(segments.iter().map(|segment| segment.length).sum())
            == Some(transfer.image_bytes);
        match ffi::call(function, || enqueue(transfer, slice, ticket)) {
            Ok(()) => {
                self.note_transfer(
                    &workspace,
                    ticket,
                    TransferTicket::of(
                        crate::plugin::repr::TRANSFER_KIND_IMPORT,
                        transfer.image_bytes,
                        &workspace,
                        Some(transfer.share.slot),
                        None,
                        // the seat stands at the share's positions at the last window's collect, an earlier window none
                        if completes {
                            transfer.share.positions
                        } else {
                            0
                        },
                        segments,
                    )
                    .at(transfer.offset),
                );
                Ok(())
            }
            Err(error) => Err(self.fenced_if_uncertain(error)),
        }
    }

    fn enqueue_export_seat(
        &mut self,
        image: &crate::plugin::repr::SeatImageRepr,
        segments: &[crate::plugin::repr::TransferSegmentRepr],
        ticket: u64,
    ) -> PluginResult<()> {
        self.enqueue_seat_move(image, segments, ticket, GroupFunction::EnqueueExportSeat)
    }

    fn enqueue_import_seat(
        &mut self,
        image: &crate::plugin::repr::SeatImageRepr,
        segments: &[crate::plugin::repr::TransferSegmentRepr],
        ticket: u64,
    ) -> PluginResult<()> {
        self.enqueue_seat_move(image, segments, ticket, GroupFunction::EnqueueImportSeat)
    }

    fn poll_transfer(
        &mut self,
        workspace: &SeatContextRepr,
        ticket: u64,
    ) -> PluginResult<crate::plugin::repr::TransferStateRepr> {
        use crate::plugin::repr::TransferStateRepr;
        let function = GroupFunction::PollTransfer;
        self.admit_workspace_call(workspace, function)?;
        let live = self.live_transfer(workspace, ticket, function)?;
        let poll = self
            .prefix_transfer_async_table()?
            .poll_transfer
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let answer = self.model_state_out(function, TransferStateRepr::UNWRITTEN, |out| {
            poll(workspace, ticket, out)
        });
        let answer =
            self.forgetting_a_ticket_the_backend_does_not_know(workspace, ticket, answer)?;
        if answer.admit(live.window()).is_err() {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(answer)
    }

    fn cancel_transfer(&mut self, workspace: &SeatContextRepr, ticket: u64) -> PluginResult<()> {
        let function = GroupFunction::CancelTransfer;
        self.require_cleanup(function)?;
        workspace.admit(function)?;
        self.admit_seat_owner(
            workspace.model,
            workspace.workspace,
            workspace.security,
            workspace.device_incarnation,
            function,
        )?;
        self.live_transfer(workspace, ticket, function)?;
        let cancel = self
            .prefix_transfer_async_table()?
            .cancel_transfer
            .ok_or(PluginRefusal::MissingOutput { function })?;
        match ffi::call(function, || cancel(workspace, ticket)) {
            Ok(()) => Ok(()),
            Err(error) => Err(self.fenced_if_uncertain(error)),
        }
    }

    fn collect_transfer(
        &mut self,
        workspace: &SeatContextRepr,
        ticket: u64,
    ) -> PluginResult<crate::plugin::repr::TransferAnswerRepr> {
        use crate::plugin::repr::TransferAnswerRepr;
        let function = GroupFunction::CollectTransfer;
        self.require_cleanup(function)?;
        workspace.admit(function)?;
        self.admit_seat_owner(
            workspace.model,
            workspace.workspace,
            workspace.security,
            workspace.device_incarnation,
            function,
        )?;
        let live = self.live_transfer(workspace, ticket, function)?;
        // **a chain's windows are collected in order** (ABI 60): an import window whose seat has an earlier window of its
        // chain in flight is refused before the backend, so the seat lands at the last window's collect only
        let earlier = live.kind == crate::plugin::repr::TRANSFER_KIND_IMPORT
            && self.transfers.tickets.iter().any(|(key, other)| {
                (key.0, key.1) == (workspace.model.0.raw, workspace.model.0.generation)
                    && key.2 != ticket
                    && other.kind == crate::plugin::repr::TRANSFER_KIND_IMPORT
                    && other.workspace == live.workspace
                    && other.slot == live.slot
                    && other.offset < live.offset
            });
        if earlier {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::INVALID,
            });
        }
        let collect = self
            .prefix_transfer_async_table()?
            .collect_transfer
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let answer = self.model_state_out(function, TransferAnswerRepr::UNWRITTEN, |out| {
            collect(workspace, ticket, out)
        });
        let answer =
            self.forgetting_a_ticket_the_backend_does_not_know(workspace, ticket, answer)?;
        // an import that landed stands at the image's end; anything else is a seat the host cannot describe
        let lands_where_named = answer.landed == 0
            || live.kind != crate::plugin::repr::TRANSFER_KIND_IMPORT
            || answer.positions == live.positions;
        if answer
            .admit(live.kind, live.image_bytes, live.offset, live.window())
            .is_err()
            || !lands_where_named
        {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.transfers.tickets.remove(&(
            workspace.model.0.raw,
            workspace.model.0.generation,
            ticket,
        ));
        Ok(answer)
    }

    fn get_transfer_async_limits(
        &mut self,
        workspace: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::TransferAsyncLimitsRepr> {
        use crate::plugin::repr::TransferAsyncLimitsRepr;
        let function = GroupFunction::GetTransferAsyncLimits;
        self.admit_workspace_call(workspace, function)?;
        let get = self
            .prefix_transfer_async_table()?
            .get_transfer_async_limits
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let answer = self.model_state_out(function, TransferAsyncLimitsRepr::UNWRITTEN, |out| {
            get(workspace, out)
        })?;
        if answer.admit().is_err() {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(answer)
    }

    fn prefill_rows(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
        rows: &mut [&mut [f32]],
    ) -> PluginResult<u64> {
        let crossing = self.prepare_step(crate::plugin::overlap::StepWord::PrefillRows {
            executable,
            seat,
            chunks,
            rows,
            cut_ms: 0,
        })?;
        self.settle_crossed(crossing.cross())
    }

    fn prefill_rows_cut(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
        rows: &mut [&mut [f32]],
        cut_ms: u16,
    ) -> PluginResult<u64> {
        let crossing = self.prepare_step(crate::plugin::overlap::StepWord::PrefillRows {
            executable,
            seat,
            chunks,
            rows,
            cut_ms,
        })?;
        self.settle_crossed(crossing.cross())
    }

    fn prefill_chunk_run(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
        rows: &mut [&mut [f32]],
        completed: &mut u64,
    ) -> PluginResult<u64> {
        self.prefill_chunk_run_cut(executable, seat, chunks, rows, completed, 0)
    }

    fn prefill_chunk_run_cut(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
        rows: &mut [&mut [f32]],
        completed: &mut u64,
        cut_ms: u16,
    ) -> PluginResult<u64> {
        *completed = 0;
        let crossing = self.prepare_step(crate::plugin::overlap::StepWord::PrefillChunkRun {
            executable,
            seat,
            chunks,
            rows,
            completed: &mut *completed,
            cut_ms,
        })?;
        let answer = self.settle_crossed(crossing.cross());
        self.settle_chunk_run_count(chunks.len(), completed, answer)
    }

    fn encode_features(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        window: &crate::plugin::repr::FeatureWindowInput<'_>,
    ) -> PluginResult<u64> {
        let function = GroupFunction::EncodeFeatures;
        self.admit_seat_call(seat, function, false)?;
        admit_encode_features_request(window)?;
        let encode = self
            .speech_window_table()?
            .encode_features
            .ok_or(PluginRefusal::MissingOutput { function })?;
        // Every pointer in the representation borrows `window`, which outlives the call.
        let repr = window.repr();
        let written =
            self.model_state_out(function, 0_u64, |out| encode(executable, seat, &repr, out))?;
        // An encoder that reports no positions, or more than the region the model declares, has
        // left a seat the host cannot describe. The region is read after the call: it is a fact of
        // the model, an observation, and not a second authority over what was written.
        let declared = self.get_cross_region(seat)?;
        if written == 0 || written > u64::from(declared.cross_positions) {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(written)
    }

    fn enqueue_step_rows(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        ticket: u64,
    ) -> PluginResult<()> {
        let function = GroupFunction::EnqueueStepRows;
        // A ticket in use is `INVALID` whatever the seat holds (ADR-0064).
        if self
            .async_tickets
            .contains_key(&(executable.0.raw, executable.0.generation, ticket))
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::INVALID,
            });
        }
        self.admit_seat_call(seat, function, false)?;
        self.refuse_live_slots(seat.workspace, steps.iter().map(|step| step.slot), function)?;
        admit_enqueue_step_rows_request(steps, function)?;
        self.admit_new_ticket(executable, ticket, function)?;
        let enqueue = self
            .async_step_table()?
            .enqueue_step_rows
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let steps_slice = SliceRepr::of(steps);
        // The steps are copied by the backend before this returns; nothing is read after it.
        ffi::call(function, || enqueue(executable, seat, steps_slice, ticket))
            .map_err(|error| self.fenced_if_uncertain(error))?;
        self.async_tickets.insert(
            (executable.0.raw, executable.0.generation, ticket),
            AsyncTicket {
                kind: AsyncTicketKind::Steps(steps.len()),
                seat: *seat,
                slots: steps.iter().map(|step| step.slot).collect(),
            },
        );
        Ok(())
    }

    fn enqueue_encode_features(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        window: &crate::plugin::repr::FeatureWindowInput<'_>,
        ticket: u64,
    ) -> PluginResult<()> {
        let function = GroupFunction::EnqueueEncodeFeatures;
        // A ticket in use is `INVALID` whatever the seat holds (ADR-0064).
        if self
            .async_tickets
            .contains_key(&(executable.0.raw, executable.0.generation, ticket))
        {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::INVALID,
            });
        }
        self.admit_seat_call(seat, function, false)?;
        admit_enqueue_encode_features_request(window)?;
        // **A model without group 32 semantics is refused by name** (ADR-0064): the group is not
        // offered, or the model's seats hold no cross region.
        let needs_cross = match self.speech_window_table() {
            Ok(_) => self.get_cross_region(seat)?.needs_cross != 0,
            Err(_) => false,
        };
        if !needs_cross {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::INVALID,
            });
        }
        self.admit_new_ticket(executable, ticket, function)?;
        let enqueue = self
            .async_step_table()?
            .enqueue_encode_features
            .ok_or(PluginRefusal::MissingOutput { function })?;
        // Every pointer in the representation borrows `window`, which outlives the call.
        let repr = window.repr();
        ffi::call(function, || enqueue(executable, seat, &repr, ticket))
            .map_err(|error| self.fenced_if_uncertain(error))?;
        self.async_tickets.insert(
            (executable.0.raw, executable.0.generation, ticket),
            AsyncTicket {
                kind: AsyncTicketKind::Encode,
                seat: *seat,
                slots: vec![seat.slot],
            },
        );
        Ok(())
    }

    fn poll_step(
        &mut self,
        executable: ExecutableHandle,
        ticket: u64,
    ) -> PluginResult<crate::plugin::repr::StepStateRepr> {
        use crate::plugin::repr::StepStateRepr;
        let function = GroupFunction::PollStep;
        self.require(function)?;
        self.live_ticket(executable, ticket, function)?;
        let poll = self
            .async_step_table()?
            .poll_step
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let answer = self.model_state_out(function, StepStateRepr::UNWRITTEN, |out| {
            poll(executable, ticket, out)
        })?;
        if answer.admit().is_err() {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(answer)
    }

    fn collect_step(
        &mut self,
        executable: ExecutableHandle,
        ticket: u64,
        rows: &mut [&mut [f32]],
        presence: &mut [u8],
    ) -> PluginResult<u64> {
        let function = GroupFunction::CollectStep;
        self.require_cleanup(function)?;
        let live = self.live_ticket(executable, ticket, function)?;
        // **The destinations are the ones the ticket was accepted for**, admitted before any write
        // (ADR-0064): one row and one presence byte per step, or neither for an encode.
        match live.kind {
            AsyncTicketKind::Steps(steps) => {
                admit_row_destinations(steps, rows, function)?;
                if presence.len() != steps {
                    return Err(PluginRefusal::MalformedBuffer { function });
                }
            }
            AsyncTicketKind::Encode => {
                if !rows.is_empty() || !presence.is_empty() {
                    return Err(PluginRefusal::MalformedBuffer { function });
                }
            }
            // A chained ticket is collected by its own word (ABI 44, ABI 70).
            AsyncTicketKind::Chained(_) | AsyncTicketKind::Picks(..) => {
                return Err(PluginRefusal::PluginRefused {
                    function,
                    status: crate::plugin::status::Status::INVALID,
                });
            }
        }
        let collect = self
            .async_step_table()?
            .collect_step
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let lost = self.loss_scope(&live.seat);
        let mut destinations: Vec<MutSliceRepr<f32>> = Vec::new();
        destinations
            .try_reserve_exact(rows.len())
            .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
        for row in rows.iter_mut() {
            destinations.push(MutSliceRepr::of(row));
        }
        let destinations_slice = SliceRepr::of(&destinations);
        let presence_slice = MutSliceRepr::of(presence);
        let answer = ffi::call_out_unwitnessed(function, 0_u64, |out| {
            collect(executable, ticket, destinations_slice, presence_slice, out)
        });
        let written = match answer {
            Ok(value) => value,
            Err(error) => {
                self.retire_collected(executable, ticket, &error);
                return Err(self.settle_loss(function, error, lost));
            }
        };
        self.async_tickets
            .remove(&(executable.0.raw, executable.0.generation, ticket));
        match live.kind {
            AsyncTicketKind::Steps(steps) => {
                if let Err(error) = admit_batched_answer(written, steps, presence, function) {
                    self.fence_post_callback();
                    return Err(error);
                }
                Ok(written)
            }
            AsyncTicketKind::Chained(_) | AsyncTicketKind::Picks(..) => {
                Err(PluginRefusal::MalformedBuffer { function })
            }
            AsyncTicketKind::Encode => {
                // As the synchronous word: an encoder that reports no positions, or more than the
                // region the model declares, has left a seat the host cannot describe.
                let declared = self.get_cross_region(&live.seat)?;
                if written == 0 || written > u64::from(declared.cross_positions) {
                    self.fence_post_callback();
                    return Err(PluginRefusal::MalformedBuffer { function });
                }
                Ok(written)
            }
        }
    }

    fn enqueue_step_greedy(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[crate::plugin::repr::ChainedStepRepr],
        ticket: u64,
    ) -> PluginResult<()> {
        let function = GroupFunction::EnqueueStepGreedy;
        let invalid = || PluginRefusal::PluginRefused {
            function,
            status: crate::plugin::status::Status::INVALID,
        };
        let busy = || PluginRefusal::PluginRefused {
            function,
            status: crate::plugin::status::Status::BUSY,
        };
        // A ticket in use is `INVALID` whatever the seat holds (ADR-0064).
        if self
            .async_tickets
            .contains_key(&(executable.0.raw, executable.0.generation, ticket))
        {
            return Err(invalid());
        }
        // **Not `admit_seat_call`**: its live-slot refusal names the context's own slot, which a
        // chained enqueue's anchor seat may hold a ticket on; the per-seat rule below is asked of
        // every step's slot instead.
        self.require(function)?;
        seat.admit(function)?;
        self.admit_seat_owner(
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
            function,
        )?;
        admit_enqueue_step_greedy_request(steps, function)?;
        // **The amended per-seat rule** (ABI 44): a seat holds at most two live tickets, both of
        // this word, the second a `PREVIOUS_PICK` step behind the first.
        for step in steps {
            let (chained, other) = self.live_tickets_of_slot(seat.workspace, step.slot);
            if other != 0 || chained >= 2 {
                return Err(busy());
            }
            if step.token_source == crate::plugin::repr::CHAINED_TOKEN_PREVIOUS_PICK {
                if chained == 0 {
                    return Err(invalid());
                }
            } else if chained != 0 {
                return Err(busy());
            }
        }
        self.admit_new_ticket(executable, ticket, function)?;
        let enqueue = self
            .chained_greedy_table()?
            .enqueue_step_greedy
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let steps_slice = SliceRepr::of(steps);
        // The steps are copied by the backend before this returns; nothing is read after it.
        ffi::call(function, || enqueue(executable, seat, steps_slice, ticket))
            .map_err(|error| self.fenced_if_uncertain(error))?;
        self.async_tickets.insert(
            (executable.0.raw, executable.0.generation, ticket),
            AsyncTicket {
                kind: AsyncTicketKind::Chained(steps.len()),
                seat: *seat,
                slots: steps.iter().map(|step| step.slot).collect(),
            },
        );
        Ok(())
    }

    fn collect_step_greedy(
        &mut self,
        executable: ExecutableHandle,
        ticket: u64,
        answers: &mut [crate::plugin::repr::GreedyPickRepr],
    ) -> PluginResult<u64> {
        let function = GroupFunction::CollectStepGreedy;
        self.require_cleanup(function)?;
        let live = self.live_ticket(executable, ticket, function)?;
        let AsyncTicketKind::Chained(steps) = live.kind else {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::INVALID,
            });
        };
        // **One record a step**, admitted before any write.
        if answers.len() != steps {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let collect = self
            .chained_greedy_table()?
            .collect_step_greedy
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let lost = self.loss_scope(&live.seat);
        let destination = MutSliceRepr::of(answers);
        let answer = ffi::call_out_unwitnessed(function, 0_u64, |out| {
            collect(executable, ticket, destination, out)
        });
        let written = match answer {
            Ok(value) => value,
            Err(error) => {
                self.retire_collected(executable, ticket, &error);
                return Err(self.settle_loss(function, error, lost));
            }
        };
        self.async_tickets
            .remove(&(executable.0.raw, executable.0.generation, ticket));
        // **An `OK` answer holds its rule or fences** (as `step_greedy`'s): one record a step, each
        // admitted against no vocabulary bound (no row is carried).
        if written != steps as u64 || answers.iter().any(|answer| answer.admit(u32::MAX).is_err()) {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(written)
    }

    fn enqueue_step_picks(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[crate::plugin::repr::ChainedStepRepr],
        kinds: &[u8],
        params: &[crate::plugin::repr::SamplingParamsRepr],
        ticket: u64,
    ) -> PluginResult<()> {
        let function = GroupFunction::EnqueueStepPicks;
        let invalid = || PluginRefusal::PluginRefused {
            function,
            status: crate::plugin::status::Status::INVALID,
        };
        let busy = || PluginRefusal::PluginRefused {
            function,
            status: crate::plugin::status::Status::BUSY,
        };
        // A ticket in use is `INVALID` whatever the seat holds (ADR-0064).
        if self
            .async_tickets
            .contains_key(&(executable.0.raw, executable.0.generation, ticket))
        {
            return Err(invalid());
        }
        // not `admit_seat_call`, for `enqueue_step_greedy`'s reason
        self.require(function)?;
        seat.admit(function)?;
        self.admit_seat_owner(
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
            function,
        )?;
        let (greedy, sampled) = admit_enqueue_step_picks_request(
            steps,
            kinds,
            params,
            self.soft_cap_declared(seat.workspace),
            function,
        )?;
        // **The per-seat rule of ABI 44**, the tickets of both chained words counted alike: two live a seat, the second
        // a `PREVIOUS_PICK` step behind the first.
        for step in steps {
            let (chained, other) = self.live_tickets_of_slot(seat.workspace, step.slot);
            if other != 0 || chained >= 2 {
                return Err(busy());
            }
            if step.token_source == crate::plugin::repr::CHAINED_TOKEN_PREVIOUS_PICK {
                if chained == 0 {
                    return Err(invalid());
                }
            } else if chained != 0 {
                return Err(busy());
            }
        }
        self.admit_new_ticket(executable, ticket, function)?;
        let enqueue = self
            .chained_greedy_table()?
            .enqueue_step_picks
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let (steps_slice, kinds_slice, params_slice) = (
            SliceRepr::of(steps),
            SliceRepr::of(kinds),
            SliceRepr::of(params),
        );
        // The steps, kinds and parameters are copied by the backend before this returns.
        ffi::call(function, || {
            enqueue(
                executable,
                seat,
                steps_slice,
                kinds_slice,
                params_slice,
                ticket,
            )
        })
        .map_err(|error| self.fenced_if_uncertain(error))?;
        self.async_tickets.insert(
            (executable.0.raw, executable.0.generation, ticket),
            AsyncTicket {
                kind: AsyncTicketKind::Picks(greedy, sampled),
                seat: *seat,
                slots: steps.iter().map(|step| step.slot).collect(),
            },
        );
        Ok(())
    }

    fn collect_step_picks(
        &mut self,
        executable: ExecutableHandle,
        ticket: u64,
        greedy: &mut [crate::plugin::repr::GreedyPickRepr],
        sampled: &mut [crate::plugin::repr::SampledPickRepr],
    ) -> PluginResult<u64> {
        let function = GroupFunction::CollectStepPicks;
        self.require_cleanup(function)?;
        let live = self.live_ticket(executable, ticket, function)?;
        let AsyncTicketKind::Picks(greedy_steps, sampled_steps) = live.kind else {
            return Err(PluginRefusal::PluginRefused {
                function,
                status: crate::plugin::status::Status::INVALID,
            });
        };
        // **One record a step of each kind**, admitted before any write.
        if greedy.len() != greedy_steps || sampled.len() != sampled_steps {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        let collect = self
            .chained_greedy_table()?
            .collect_step_picks
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let lost = self.loss_scope(&live.seat);
        let (greedy_slice, sampled_slice) = (MutSliceRepr::of(greedy), MutSliceRepr::of(sampled));
        let answer = ffi::call_out_unwitnessed(function, 0_u64, |out| {
            collect(executable, ticket, greedy_slice, sampled_slice, out)
        });
        let written = match answer {
            Ok(value) => value,
            Err(error) => {
                self.retire_collected(executable, ticket, &error);
                return Err(self.settle_loss(function, error, lost));
            }
        };
        self.async_tickets
            .remove(&(executable.0.raw, executable.0.generation, ticket));
        // **An `OK` answer holds its rule or fences**: one record a step, each admitted by its own rule against no
        // vocabulary bound (no row is carried).
        if !admit_step_picks_answer(written, greedy, sampled) {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(written)
    }

    fn attach_tower(
        &mut self,
        text: &SeatContextRepr,
        tower: &SeatContextRepr,
    ) -> PluginResult<()> {
        let function = GroupFunction::AttachTower;
        self.admit_seat_call(text, function, false)?;
        admit_attach_tower_request(text, tower)?;
        if !tower.model.is_null() {
            self.admit_seat_owner(
                tower.model,
                tower.workspace,
                tower.security,
                tower.device_incarnation,
                function,
            )?;
        }
        let attach = self
            .tower_attachment_table()?
            .attach_tower
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let text_key = (text.model.0.raw, text.model.0.generation);
        if !tower.model.is_null() {
            // Room for the record is taken before the backend is reached, so an `OK` is always
            // recorded.
            self.tower_pairings
                .try_reserve(1)
                .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
        }
        match ffi::call(function, || attach(text, tower)) {
            Ok(()) => {}
            Err(error) => return Err(self.fenced_if_uncertain(error)),
        }
        if tower.model.is_null() {
            self.tower_pairings.remove(&text_key);
            return Ok(());
        }
        let tower_key = (tower.model.0.raw, tower.model.0.generation);
        // **An `OK` the backend's own earlier answers contradict fences** (ABI 38 §4): a model it
        // accepted as a tower takes no image rows, and a model it accepted as a text model is no
        // tower.
        let text_is_a_tower = self
            .tower_pairings
            .values()
            .any(|paired| *paired == text_key);
        let tower_is_a_text = self.tower_pairings.contains_key(&tower_key);
        if text_is_a_tower || tower_is_a_text {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        self.tower_pairings.insert(text_key, tower_key);
        Ok(())
    }

    fn get_cross_region(
        &mut self,
        seat: &SeatContextRepr,
    ) -> PluginResult<crate::plugin::repr::CrossRegionRepr> {
        use crate::plugin::repr::CrossRegionRepr;
        let function = GroupFunction::GetCrossRegion;
        self.admit_seat_call(seat, function, false)?;
        let get = self
            .speech_window_table()?
            .get_cross_region
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let answer =
            self.model_state_out(function, CrossRegionRepr::UNWRITTEN, |out| get(seat, out))?;
        // A region that contradicts itself is a model the host cannot place a seat for.
        if answer.admit().is_err() {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(answer)
    }

    fn drop_cross(&mut self, seat: &SeatContextRepr) -> PluginResult<()> {
        let function = GroupFunction::DropCross;
        self.admit_seat_call(seat, function, false)?;
        let drop = self
            .speech_window_table()?
            .drop_cross
            .ok_or(PluginRefusal::MissingOutput { function })?;
        match ffi::call(function, || drop(seat)) {
            Ok(()) => Ok(()),
            Err(error) => Err(self.fenced_if_uncertain(error)),
        }
    }

    fn get_voice(
        &mut self,
        model: crate::plugin::repr::ModelHandle,
        context: &crate::plugin::repr::ModelLoadContextRepr,
    ) -> PluginResult<crate::plugin::repr::VoiceInfoRepr> {
        use crate::plugin::repr::VoiceInfoRepr;
        let function = GroupFunction::GetVoice;
        self.require(function)?;
        context.admit(function)?;
        self.model_owner(model, context, function)?;
        let get = self
            .speech_synthesis_table()?
            .get_voice
            .ok_or(PluginRefusal::MissingOutput { function })?;
        let answer = self.model_state_out(function, VoiceInfoRepr::UNWRITTEN, |out| {
            get(model, context, out)
        })?;
        // A voice that contradicts itself is one the host cannot size a request for.
        if answer.admit().is_err() {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(answer)
    }

    fn synthesize(
        &mut self,
        model: crate::plugin::repr::ModelHandle,
        context: &crate::plugin::repr::ModelLoadContextRepr,
        request: &crate::plugin::repr::SynthesisInput<'_>,
        samples: &mut [f32],
    ) -> PluginResult<u64> {
        let function = GroupFunction::Synthesize;
        self.require(function)?;
        context.admit(function)?;
        self.model_owner(model, context, function)?;
        let info = self.get_voice(model, context)?;
        let bound = admit_synthesize_request(&info, request, samples.len())?;
        let synthesize = self
            .speech_synthesis_table()?
            .synthesize
            .ok_or(PluginRefusal::MissingOutput { function })?;
        // Every pointer in the representation borrows `request`, which outlives the call.
        let repr = request.repr();
        let destination = crate::plugin::repr::MutSliceRepr::of(samples);
        let written = self.model_state_out(function, u64::MAX, |out| {
            synthesize(model, context, &repr, destination, out)
        })?;
        // A backend that wrote nothing, or past the destination or the voice's own bound, has left
        // audio the host cannot trust.
        if written == 0 || written == u64::MAX || written > bound {
            self.fence_post_callback();
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        Ok(written)
    }

    fn synthesize_rows(
        &mut self,
        model: crate::plugin::repr::ModelHandle,
        context: &crate::plugin::repr::ModelLoadContextRepr,
        requests: &[crate::plugin::repr::SynthesisInput<'_>],
        destinations: &mut [&mut [f32]],
    ) -> PluginResult<Vec<crate::plugin::repr::SynthesisAnswerRepr>> {
        use crate::plugin::repr::{MutSliceRepr, SliceRepr, SynthesisAnswerRepr};
        let function = GroupFunction::SynthesizeRows;
        self.require(function)?;
        context.admit(function)?;
        self.model_owner(model, context, function)?;
        let info = self.get_voice(model, context)?;
        let lengths: Vec<usize> = destinations.iter().map(|d| d.len()).collect();
        let bounds = admit_synthesize_rows_request(&info, requests, &lengths)?;
        let rows = self
            .speech_batch_table()?
            .synthesize_rows
            .ok_or(PluginRefusal::MissingOutput { function })?;
        // Every pointer in the representations borrows `requests` and `destinations`, which outlive the call.
        let reprs: Vec<crate::plugin::repr::SynthesisRequestRepr> =
            requests.iter().map(|request| request.repr()).collect();
        let mut dests: Vec<MutSliceRepr<f32>> = Vec::new();
        try_reserve_exact_vec(&mut dests, destinations.len(), function)?;
        for destination in destinations.iter_mut() {
            dests.push(MutSliceRepr::of(destination));
        }
        let mut answers = vec![SynthesisAnswerRepr::UNWRITTEN; requests.len()];
        let answers_slice = MutSliceRepr::of(&mut answers);
        self.model_state_out(function, 0_u8, |_| {
            rows(
                model,
                context,
                SliceRepr::of(&reprs),
                SliceRepr::of(&dests),
                answers_slice,
            )
        })?;
        // A row left unanswered, or answered past its destination or the voice's own bound, has left
        // audio the host cannot trust.
        for ((answer, length), bound) in answers.iter().zip(&lengths).zip(&bounds) {
            if answer.admit(*length, *bound).is_err() {
                self.fence_post_callback();
                return Err(PluginRefusal::MalformedBuffer { function });
            }
        }
        Ok(answers)
    }

    fn step_greedy(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        picks: &[u8],
        rows: &mut [&mut [f32]],
        answers: &mut [crate::plugin::repr::GreedyPickRepr],
        presence: &mut [u8],
    ) -> PluginResult<u64> {
        let crossing = self.prepare_step(crate::plugin::overlap::StepWord::StepGreedy {
            executable,
            seat,
            steps,
            picks,
            rows,
            answers,
            presence,
        })?;
        self.settle_crossed(crossing.cross())
    }

    fn prefill_greedy(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
        picks: &[u8],
        rows: &mut [&mut [f32]],
        answers: &mut [crate::plugin::repr::GreedyPickRepr],
    ) -> PluginResult<u64> {
        let crossing = self.prepare_step(crate::plugin::overlap::StepWord::PrefillGreedy {
            executable,
            seat,
            chunks,
            picks,
            rows,
            answers,
        })?;
        self.settle_crossed(crossing.cross())
    }

    fn verify_greedy(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        runs: &[crate::plugin::repr::VerifyRunInput<'_>],
        picks: &[u8],
        rows: &mut [&mut [f32]],
        answers: &mut [crate::plugin::repr::GreedyPickRepr],
    ) -> PluginResult<u64> {
        let crossing = self.prepare_step(crate::plugin::overlap::StepWord::VerifyGreedy {
            executable,
            seat,
            runs,
            picks,
            rows,
            answers,
        })?;
        self.settle_crossed(crossing.cross())
    }

    fn step_sampled(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        steps: &[BatchedStepRepr],
        kinds: &[u8],
        params: &[crate::plugin::repr::SamplingParamsRepr],
        rows: &mut [&mut [f32]],
        greedy: &mut [crate::plugin::repr::GreedyPickRepr],
        sampled: &mut [crate::plugin::repr::SampledPickRepr],
        presence: &mut [u8],
    ) -> PluginResult<u64> {
        let crossing = self.prepare_step(crate::plugin::overlap::StepWord::StepSampled {
            executable,
            seat,
            steps,
            kinds,
            params,
            rows,
            greedy,
            sampled,
            presence,
        })?;
        self.settle_crossed(crossing.cross())
    }

    fn verify_sampled(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        runs: &[crate::plugin::repr::VerifyRunInput<'_>],
        kinds: &[u8],
        params: &[crate::plugin::repr::SamplingParamsRepr],
        rows: &mut [&mut [f32]],
        greedy: &mut [crate::plugin::repr::GreedyPickRepr],
        sampled: &mut [crate::plugin::repr::SampledPickRepr],
    ) -> PluginResult<u64> {
        let crossing = self.prepare_step(crate::plugin::overlap::StepWord::VerifySampled {
            executable,
            seat,
            runs,
            kinds,
            params,
            rows,
            greedy,
            sampled,
        })?;
        self.settle_crossed(crossing.cross())
    }

    fn verify_speculative(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        runs: &[crate::plugin::repr::VerifyRunInput<'_>],
        kinds: &[u8],
        params: &[crate::plugin::repr::SamplingParamsRepr],
        proposals: &[crate::plugin::repr::DraftProposalRepr],
        rows: &mut [&mut [f32]],
        greedy: &mut [crate::plugin::repr::GreedyPickRepr],
        sampled: &mut [crate::plugin::repr::SampledPickRepr],
        speculative: &mut [crate::plugin::repr::SpeculativePickRepr],
    ) -> PluginResult<u64> {
        let crossing = self.prepare_step(crate::plugin::overlap::StepWord::VerifySpeculative {
            executable,
            seat,
            runs,
            kinds,
            params,
            proposals,
            rows,
            greedy,
            sampled,
            speculative,
        })?;
        self.settle_crossed(crossing.cross())
    }

    fn draft_sampled(
        &mut self,
        executable: ExecutableHandle,
        seat: &SeatContextRepr,
        last_token: u32,
        params: &crate::plugin::repr::SamplingParamsRepr,
        proposals: &mut [crate::plugin::repr::DraftProposalRepr],
    ) -> PluginResult<u64> {
        let crossing = self.prepare_step(crate::plugin::overlap::StepWord::DraftSampled {
            executable,
            seat,
            last_token,
            params,
            proposals,
        })?;
        self.settle_crossed(crossing.cross())
    }

    fn last_step_occupancy(&mut self, seat: &SeatContextRepr) -> PluginResult<u64> {
        let function = GroupFunction::LastStepOccupancy;
        self.admit_seat_call(seat, function, false)?;
        let occupancy = self
            .serving_support_table()?
            .last_step_occupancy
            .ok_or(PluginRefusal::MissingOutput { function })?;
        // Every value is an answer, `u64::MAX` included, so the out-parameter is unwitnessed.
        self.model_state_out(function, u64::MAX, |out| occupancy(seat, out))
    }
}

// ---- model execution state, in process (ADR-0034 Stage 2) ---------------------------------------

impl InProcessAdapter {
    /// **A step word's host half before its C call** (TF-P02-117): every admission the word made
    /// before it reached the plugin — the phase, the seat's owner, the request's own rules, the
    /// table — and its argument descriptors, built over the caller's storage. Nothing of this
    /// adapter is borrowed by what it answers, so the call can be made with the adapter free.
    pub(crate) fn prepare_step<'a>(
        &mut self,
        word: crate::plugin::overlap::StepWord<'a, '_>,
    ) -> PluginResult<crate::plugin::overlap::StepCrossing<'a>> {
        use crate::plugin::overlap::{AnswerCheck, PreparedCall, StepCrossing, StepWord};
        fn destinations_of(
            rows: &mut [&mut [f32]],
            function: GroupFunction,
        ) -> PluginResult<Vec<MutSliceRepr<f32>>> {
            let mut destinations: Vec<MutSliceRepr<f32>> = Vec::new();
            destinations
                .try_reserve_exact(rows.len())
                .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
            for row in rows.iter_mut() {
                destinations.push(MutSliceRepr::of(row));
            }
            Ok(destinations)
        }
        let function = word.function();
        match word {
            StepWord::StepRows {
                executable,
                seat,
                steps,
                rows,
                presence,
            } => {
                self.admit_seat_call(seat, function, false)?;
                self.refuse_live_slots(
                    seat.workspace,
                    steps.iter().map(|step| step.slot),
                    function,
                )?;
                let lost = self.loss_scope(seat);
                admit_batched_request(steps, presence, function)?;
                admit_row_destinations(steps.len(), rows, function)?;
                let call = self
                    .model_step_rows_table()?
                    .step_rows
                    .ok_or(PluginRefusal::MissingOutput { function })?;
                let destinations = destinations_of(rows, function)?;
                Ok(StepCrossing::prepared(
                    PreparedCall::StepRows {
                        call,
                        executable,
                        seat,
                        steps: SliceRepr::of(steps),
                        destinations,
                    },
                    AnswerCheck::Batched {
                        steps: steps.len(),
                        presence,
                    },
                    lost,
                ))
            }
            StepWord::VerifyRows {
                executable,
                seat,
                runs,
                rows,
            } => {
                self.admit_seat_call(seat, function, false)?;
                self.refuse_live_slots(seat.workspace, runs.iter().map(|run| run.slot), function)?;
                let lost = self.loss_scope(seat);
                let total =
                    admit_verify_rows_request(runs, rows, self.verify_rows_of(seat), function)?;
                let call = self
                    .speculative_verify_table()?
                    .verify_rows
                    .ok_or(PluginRefusal::MissingOutput { function })?;
                let mut representations: Vec<crate::plugin::repr::VerifyRunRepr> = Vec::new();
                representations
                    .try_reserve_exact(runs.len())
                    .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
                // Every pointer below borrows `runs`, which outlives the call.
                representations.extend(runs.iter().map(crate::plugin::repr::VerifyRunInput::repr));
                let destinations = destinations_of(rows, function)?;
                Ok(StepCrossing::prepared(
                    PreparedCall::VerifyRows {
                        call,
                        executable,
                        seat,
                        runs: representations,
                        destinations,
                    },
                    AnswerCheck::Counted(total),
                    lost,
                ))
            }
            StepWord::VerifyGreedy {
                executable,
                seat,
                runs,
                picks,
                rows,
                answers,
            } => {
                self.admit_seat_call(seat, function, false)?;
                self.refuse_live_slots(seat.workspace, runs.iter().map(|run| run.slot), function)?;
                let lost = self.loss_scope(seat);
                let (total, vocabulary) = admit_verify_greedy_request(
                    runs,
                    picks,
                    rows,
                    answers,
                    self.verify_rows_of(seat),
                    function,
                )?;
                let call = self
                    .greedy_rows_table()?
                    .verify_greedy
                    .ok_or(PluginRefusal::MissingOutput { function })?;
                let mut representations: Vec<crate::plugin::repr::VerifyRunRepr> = Vec::new();
                representations
                    .try_reserve_exact(runs.len())
                    .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
                // Every pointer below borrows `runs`, which outlives the call.
                representations.extend(runs.iter().map(crate::plugin::repr::VerifyRunInput::repr));
                let destinations = destinations_of(rows, function)?;
                Ok(StepCrossing::prepared(
                    PreparedCall::VerifyGreedy {
                        call,
                        executable,
                        seat,
                        runs: representations,
                        picks: SliceRepr::of(picks),
                        destinations,
                    },
                    AnswerCheck::GreedyCounted {
                        total,
                        answers,
                        vocabulary,
                    },
                    lost,
                ))
            }
            StepWord::VerifySampled {
                executable,
                seat,
                runs,
                kinds,
                params,
                rows,
                greedy,
                sampled,
            } => {
                self.admit_seat_call(seat, function, false)?;
                self.refuse_live_slots(seat.workspace, runs.iter().map(|run| run.slot), function)?;
                let lost = self.loss_scope(seat);
                let (total, vocabulary) = admit_verify_sampled_request(
                    runs,
                    kinds,
                    params,
                    rows,
                    greedy,
                    sampled,
                    self.soft_cap_declared(seat.workspace),
                    self.verify_rows_of(seat),
                    function,
                )?;
                let call = self
                    .sampled_rows_table()?
                    .verify_sampled
                    .ok_or(PluginRefusal::MissingOutput { function })?;
                let mut representations: Vec<crate::plugin::repr::VerifyRunRepr> = Vec::new();
                representations
                    .try_reserve_exact(runs.len())
                    .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
                // Every pointer below borrows `runs`, which outlives the call.
                representations.extend(runs.iter().map(crate::plugin::repr::VerifyRunInput::repr));
                let destinations = destinations_of(rows, function)?;
                Ok(StepCrossing::prepared(
                    PreparedCall::VerifySampled {
                        call,
                        executable,
                        seat,
                        runs: representations,
                        kinds: SliceRepr::of(kinds),
                        params: SliceRepr::of(params),
                        destinations,
                    },
                    AnswerCheck::SampledCounted {
                        total,
                        greedy,
                        sampled,
                        vocabulary,
                    },
                    lost,
                ))
            }
            StepWord::VerifySpeculative {
                executable,
                seat,
                runs,
                kinds,
                params,
                proposals,
                rows,
                greedy,
                sampled,
                speculative,
            } => {
                self.admit_seat_call(seat, function, false)?;
                self.refuse_live_slots(seat.workspace, runs.iter().map(|run| run.slot), function)?;
                let lost = self.loss_scope(seat);
                let (total, vocabulary) = admit_verify_speculative_request(
                    runs,
                    kinds,
                    params,
                    proposals,
                    rows,
                    greedy,
                    sampled,
                    speculative,
                    self.soft_cap_declared(seat.workspace),
                    self.verify_rows_of(seat),
                    function,
                )?;
                let call = self.sampled_rows_table()?.verify_speculative.ok_or(
                    PluginRefusal::CapabilityWithoutFunction {
                        group: crate::plugin::groups::FunctionGroup::SampledRows,
                        function,
                        capability: "speculative-sampling",
                    },
                )?;
                let mut representations: Vec<crate::plugin::repr::VerifyRunRepr> = Vec::new();
                representations
                    .try_reserve_exact(runs.len())
                    .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
                // Every pointer below borrows `runs`, which outlives the call.
                representations.extend(runs.iter().map(crate::plugin::repr::VerifyRunInput::repr));
                let destinations = destinations_of(rows, function)?;
                let tokens: Vec<&[u32]> = runs.iter().map(|run| run.tokens).collect();
                let drafts = crate::plugin::repr::speculative_drafts(kinds, &tokens);
                Ok(StepCrossing::prepared(
                    PreparedCall::VerifySpeculative {
                        call,
                        executable,
                        seat,
                        runs: representations,
                        kinds: SliceRepr::of(kinds),
                        params: SliceRepr::of(params),
                        proposals: SliceRepr::of(proposals),
                        destinations,
                    },
                    AnswerCheck::SpeculativeCounted {
                        total,
                        greedy,
                        sampled,
                        speculative,
                        drafts,
                        vocabulary,
                    },
                    lost,
                ))
            }
            StepWord::StepSpeechRows {
                executable,
                seat,
                rows,
                destinations,
                answers,
            } => {
                self.admit_seat_call(seat, function, false)?;
                let info = self.speech_patches_of(seat, function)?;
                let lengths: Vec<usize> = destinations.iter().map(|d| d.len()).collect();
                crate::plugin::repr::admit_speech_rows(&info, rows, &lengths)?;
                // the context names the workspace; each row's seat is held to every live ticket
                self.refuse_live_slots(seat.workspace, rows.iter().map(|row| row.slot), function)?;
                if answers.len() != rows.len() {
                    return Err(PluginRefusal::MalformedBuffer { function });
                }
                let lost = self.loss_scope(seat);
                let call = self
                    .speech_patches_table()?
                    .step_speech_rows
                    .ok_or(PluginRefusal::MissingOutput { function })?;
                // every pointer in the representations borrows `rows` and `destinations`, which outlive the crossing
                let reprs: Vec<crate::plugin::repr::SpeechStepRowRepr> =
                    rows.iter().map(|row| row.repr()).collect();
                let destinations = destinations_of(destinations, function)?;
                answers.fill(crate::plugin::repr::SpeechStepAnswerRepr::UNWRITTEN);
                Ok(StepCrossing::prepared(
                    PreparedCall::StepSpeechRows {
                        call,
                        executable,
                        seat,
                        rows: reprs,
                        destinations,
                    },
                    AnswerCheck::SpeechRows {
                        info: Box::new(info),
                        lengths,
                        answers,
                    },
                    lost,
                ))
            }
            StepWord::DraftSampled {
                executable,
                seat,
                last_token,
                params,
                proposals,
            } => {
                self.admit_seat_call(seat, function, false)?;
                let lost = self.loss_scope(seat);
                crate::plugin::repr::admit_draft_sampled(params, proposals.len())?;
                let call = self.sampled_rows_table()?.draft_sampled.ok_or(
                    PluginRefusal::CapabilityWithoutFunction {
                        group: crate::plugin::groups::FunctionGroup::SampledRows,
                        function,
                        capability: "speculative-sampling",
                    },
                )?;
                Ok(StepCrossing::prepared(
                    PreparedCall::DraftSampled {
                        call,
                        executable,
                        seat,
                        last_token,
                        params,
                    },
                    AnswerCheck::Drafted {
                        params: *params,
                        proposals,
                    },
                    lost,
                ))
            }
            StepWord::StepSampled {
                executable,
                seat,
                steps,
                kinds,
                params,
                rows,
                greedy,
                sampled,
                presence,
            } => {
                self.admit_seat_call(seat, function, false)?;
                self.refuse_live_slots(
                    seat.workspace,
                    steps.iter().map(|step| step.slot),
                    function,
                )?;
                let lost = self.loss_scope(seat);
                let vocabulary = admit_step_sampled_request(
                    steps,
                    kinds,
                    params,
                    rows,
                    greedy,
                    sampled,
                    presence,
                    self.soft_cap_declared(seat.workspace),
                    function,
                )?;
                let call = self
                    .sampled_rows_table()?
                    .step_sampled
                    .ok_or(PluginRefusal::MissingOutput { function })?;
                let destinations = destinations_of(rows, function)?;
                Ok(StepCrossing::prepared(
                    PreparedCall::StepSampled {
                        call,
                        executable,
                        seat,
                        steps: SliceRepr::of(steps),
                        kinds: SliceRepr::of(kinds),
                        params: SliceRepr::of(params),
                        destinations,
                    },
                    AnswerCheck::SampledSteps {
                        kinds,
                        greedy,
                        sampled,
                        presence,
                        vocabulary,
                    },
                    lost,
                ))
            }
            StepWord::PrefillRows {
                executable,
                seat,
                chunks,
                rows,
                cut_ms,
            } => {
                self.admit_seat_call(seat, function, false)?;
                self.refuse_live_slots(
                    seat.workspace,
                    chunks.iter().map(|chunk| chunk.slot),
                    function,
                )?;
                let lost = self.loss_scope(seat);
                let deciding = admit_prefill_rows_request(chunks, rows, function)?;
                let call = self
                    .batched_prefill_table()?
                    .prefill_rows
                    .ok_or(PluginRefusal::MissingOutput { function })?;
                let mut representations: Vec<crate::plugin::repr::PrefillChunkRepr> = Vec::new();
                representations
                    .try_reserve_exact(chunks.len())
                    .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
                // Every pointer below borrows `chunks`, which outlives the call.
                // (ABI 80) the call's cut budget on its prompt chunks, never on a decode row
                representations.extend(chunks.iter().map(|chunk| {
                    let mut repr = chunk.repr();
                    if !chunk.decode_row {
                        repr.decides =
                            crate::plugin::repr::prefill_chunk_flags(chunk.decides, false, cut_ms);
                    }
                    repr
                }));
                let destinations = destinations_of(rows, function)?;
                Ok(StepCrossing::prepared(
                    PreparedCall::PrefillRows {
                        call,
                        executable,
                        seat,
                        chunks: representations,
                        destinations,
                    },
                    AnswerCheck::Counted(deciding),
                    lost,
                ))
            }
            StepWord::PrefillChunkRun {
                executable,
                seat,
                chunks,
                rows,
                completed,
                cut_ms,
            } => {
                self.admit_seat_call(seat, function, false)?;
                self.refuse_live_slots(
                    seat.workspace,
                    chunks.iter().map(|chunk| chunk.slot),
                    function,
                )?;
                let lost = self.loss_scope(seat);
                admit_prefill_chunk_run_request(chunks, rows)?;
                let call = self
                    .prompt_chunk_run_table()?
                    .prefill_chunk_run
                    .ok_or(PluginRefusal::MissingOutput { function })?;
                let mut representations: Vec<crate::plugin::repr::PrefillChunkRepr> = Vec::new();
                representations
                    .try_reserve_exact(chunks.len())
                    .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
                // Every pointer below borrows `chunks`, which outlives the call.
                // (ABI 93) the run's cut budget, one figure on every chunk
                representations.extend(chunks.iter().map(|chunk| {
                    let mut repr = chunk.repr();
                    repr.decides =
                        crate::plugin::repr::prefill_chunk_flags(chunk.decides, false, cut_ms);
                    repr
                }));
                let destinations = destinations_of(rows, function)?;
                Ok(StepCrossing::prepared(
                    PreparedCall::PrefillChunkRun {
                        call,
                        executable,
                        seat,
                        chunks: representations,
                        destinations,
                    },
                    AnswerCheck::ChunkRun {
                        chunks: chunks.len() as u64,
                        completed,
                    },
                    lost,
                ))
            }
            StepWord::StepGreedy {
                executable,
                seat,
                steps,
                picks,
                rows,
                answers,
                presence,
            } => {
                self.admit_seat_call(seat, function, false)?;
                self.refuse_live_slots(
                    seat.workspace,
                    steps.iter().map(|step| step.slot),
                    function,
                )?;
                let lost = self.loss_scope(seat);
                let vocabulary =
                    admit_step_greedy_request(steps, picks, rows, answers, presence, function)?;
                let call = self
                    .greedy_rows_table()?
                    .step_greedy
                    .ok_or(PluginRefusal::MissingOutput { function })?;
                let destinations = destinations_of(rows, function)?;
                Ok(StepCrossing::prepared(
                    PreparedCall::StepGreedy {
                        call,
                        executable,
                        seat,
                        steps: SliceRepr::of(steps),
                        picks: SliceRepr::of(picks),
                        destinations,
                    },
                    AnswerCheck::GreedySteps {
                        steps: steps.len(),
                        picks,
                        answers,
                        presence,
                        vocabulary,
                    },
                    lost,
                ))
            }
            StepWord::PrefillGreedy {
                executable,
                seat,
                chunks,
                picks,
                rows,
                answers,
            } => {
                self.admit_seat_call(seat, function, false)?;
                self.refuse_live_slots(
                    seat.workspace,
                    chunks.iter().map(|chunk| chunk.slot),
                    function,
                )?;
                let lost = self.loss_scope(seat);
                let (deciding, vocabulary) =
                    admit_prefill_greedy_request(chunks, picks, rows, answers, function)?;
                let call = self
                    .greedy_rows_table()?
                    .prefill_greedy
                    .ok_or(PluginRefusal::MissingOutput { function })?;
                let mut representations: Vec<crate::plugin::repr::PrefillChunkRepr> = Vec::new();
                representations
                    .try_reserve_exact(chunks.len())
                    .map_err(|_| PluginRefusal::MalformedBuffer { function })?;
                // Every pointer below borrows `chunks`, which outlives the call.
                representations.extend(
                    chunks
                        .iter()
                        .map(crate::plugin::repr::PrefillChunkInput::repr),
                );
                let destinations = destinations_of(rows, function)?;
                Ok(StepCrossing::prepared(
                    PreparedCall::PrefillGreedy {
                        call,
                        executable,
                        seat,
                        chunks: representations,
                        picks: SliceRepr::of(picks),
                        destinations,
                    },
                    AnswerCheck::GreedyCounted {
                        total: deciding,
                        answers,
                        vocabulary,
                    },
                    lost,
                ))
            }
            StepWord::Draft {
                executable,
                seat,
                last_token,
                out,
            } => {
                self.admit_seat_call(seat, function, false)?;
                let lost = self.loss_scope(seat);
                admit_draft_request(out.len(), function)?;
                let call = self
                    .speculative_verify_table()?
                    .draft
                    // Null exactly when `speculative-draft` is undeclared: the undeclared-capability
                    // refusal, before anything crosses.
                    .ok_or(PluginRefusal::CapabilityWithoutFunction {
                        group: crate::plugin::groups::FunctionGroup::SpeculativeVerify,
                        function,
                        capability: "speculative-draft",
                    })?;
                let capacity = out.len() as u64;
                Ok(StepCrossing::prepared(
                    PreparedCall::Draft {
                        call,
                        executable,
                        seat,
                        last_token,
                        out: MutSliceRepr::of(out),
                    },
                    AnswerCheck::AtMost(capacity),
                    lost,
                ))
            }
            StepWord::CollectStep {
                executable,
                ticket,
                rows,
                presence,
            } => {
                self.require_cleanup(function)?;
                let live = self.live_ticket(executable, ticket, function)?;
                let AsyncTicketKind::Steps(steps) = live.kind else {
                    // An encode ticket's collect reads the cross region after its call: it is
                    // answered here, through the ordinary word, and does not cross.
                    return Ok(StepCrossing::answered(TrustedModelTransport::collect_step(
                        self, executable, ticket, rows, presence,
                    )));
                };
                admit_row_destinations(steps, rows, function)?;
                if presence.len() != steps {
                    return Err(PluginRefusal::MalformedBuffer { function });
                }
                let call = self
                    .async_step_table()?
                    .collect_step
                    .ok_or(PluginRefusal::MissingOutput { function })?;
                let lost = self.loss_scope(&live.seat);
                let destinations = destinations_of(rows, function)?;
                Ok(StepCrossing::prepared(
                    PreparedCall::CollectStep {
                        call,
                        executable,
                        ticket,
                        destinations,
                    },
                    AnswerCheck::Collected {
                        executable,
                        ticket,
                        steps,
                        presence,
                    },
                    lost,
                ))
            }
        }
    }

    /// **A step word's host half after its C call**: an uncertain outcome fences this adapter, and
    /// an answer that breaks its word's rule is a refusal that fences it too — what each word's
    /// ordinary method did after its call.
    ///
    /// **One exception, and only one** (TF-P02-121): the plugin's own `DEVICE_LOST` for a word
    /// whose [`crate::plugin::overlap::LossScope`] proved one device fences that device alone,
    /// answered [`PluginRefusal::DeviceFenced`], while another device still serves. Every other
    /// uncertain outcome — a panic, an unknown status, a missing output, an answer that breaks its
    /// rule, a `DEVICE_LOST` of a word with no proven device, the loss of the last device — fences
    /// the adapter exactly as before.
    pub(crate) fn settle_crossed(
        &mut self,
        crossed: crate::plugin::overlap::CrossedStep<'_>,
    ) -> PluginResult<u64> {
        match crossed.0 {
            crate::plugin::overlap::Crossed::Answered(answer) => answer,
            crate::plugin::overlap::Crossed::Crossed {
                function,
                answer,
                check,
                lost,
            } => {
                // A collected ticket is retired as the ordinary `collect_step` retires it: by a
                // refusal that reports it (unless the backend still holds it), or by its answer.
                if let Some((executable, ticket)) = check.collected_ticket() {
                    match &answer {
                        Err(error) => self.retire_collected(executable, ticket, error),
                        Ok(_) => {
                            self.async_tickets.remove(&(
                                executable.0.raw,
                                executable.0.generation,
                                ticket,
                            ));
                        }
                    }
                }
                let answer = answer.map_err(|error| self.settle_loss(function, error, lost))?;
                check.admit(function, answer).inspect_err(|_| {
                    self.fence_post_callback();
                })
            }
        }
    }

    /// [`Self::settle_crossed`]'s refusal: the one-device fence where `lost` proved the device and
    /// the plugin's own answer is `DEVICE_LOST`, [`Self::fenced_if_uncertain`] otherwise.
    fn settle_loss(
        &mut self,
        function: GroupFunction,
        error: PluginRefusal,
        lost: crate::plugin::overlap::LossScope,
    ) -> PluginRefusal {
        let crate::plugin::overlap::LossScope::Device(device) = lost else {
            return self.fenced_if_uncertain(error);
        };
        let plugin_lost = matches!(
            error,
            PluginRefusal::PluginRefused {
                status: crate::plugin::status::Status::DEVICE_LOST,
                ..
            }
        );
        // Asked again now: another word may have lost the other devices while this one crossed.
        let another_serves = self.another_device_serves(device);
        if !plugin_lost || !another_serves || self.post_callback_fenced {
            return self.fenced_if_uncertain(error);
        }
        // The room was taken when the scope was decided; this insert does not allocate.
        self.lost_devices.insert(device);
        PluginRefusal::DeviceFenced { function }
    }

    /// One group-15 call with a single out-parameter whose every value is a legal answer.
    ///
    /// The miss/refusal split means zero is an answer and not an omission, so the witnessed
    /// `call_out` would refuse exactly the miss the serving core acts on. That is why this goes
    /// through `call_out_unwitnessed`, and why the choice is stated here rather than repeated at
    /// every call site.
    fn model_state_out<T: Copy>(
        &mut self,
        function: GroupFunction,
        initial: T,
        call: impl FnOnce(*mut T) -> crate::plugin::status::Status,
    ) -> PluginResult<T> {
        match ffi::call_out_unwitnessed(function, initial, call) {
            Ok(value) => Ok(value),
            Err(error) => Err(self.fenced_if_uncertain(error)),
        }
    }
}

/// Refuses an out-parameter that is a flag and answered something that is not one.
///
/// A miss is `0` and a hit is `1`; anything else is a backend answering a number where the contract
/// has two values, and reading it as "true because non-zero" would make a corrupt answer a hit.
pub(crate) fn admit_flag(value: u32, function: GroupFunction) -> PluginResult<u32> {
    if value > 1 {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    Ok(value)
}

/// **The manifest a window is asked about, refused before any backend is reached** (ADR-0040):
/// none, one past the 64 MiB a load's manifest may be, or a content address that is not canonical.
/// Both hosting modes hold it to this one rule.
pub(crate) fn admit_window_manifest(
    manifest: &[u8],
    manifest_hash: ContentHashRepr,
) -> PluginResult<()> {
    admit_manifest_for(manifest, manifest_hash, GroupFunction::StreamingWindowBytes)
}

/// **A `plan_unit_tiers` question, refused before any backend is reached** (ABI 47), by this one
/// function in both hosting modes: a shape that is not one, a manifest [`admit_window_manifest`]'s
/// rule refuses, or a routing profile past [`crate::plugin::repr::UNIT_PROFILE_MAX_COUNTS`].
pub(crate) fn admit_unit_plan_question(
    shape: &crate::plugin::repr::ModelShapeRepr,
    manifest: &[u8],
    manifest_hash: ContentHashRepr,
    profile: &[u32],
) -> PluginResult<()> {
    let function = GroupFunction::PlanUnitTiers;
    shape.admit_for(function)?;
    admit_manifest_for(manifest, manifest_hash, function)?;
    if profile.len() > crate::plugin::repr::UNIT_PROFILE_MAX_COUNTS {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    Ok(())
}

/// **A `get_tensor_placement` question, refused before any backend is reached** (ABI 23), by this
/// one function in both hosting modes: a shape that is not one, a manifest
/// [`admit_window_manifest`]'s rule refuses, metadata [`admit_metadata_for`] refuses (ABI 83), a query
/// [`crate::plugin::repr::TensorPlacementQueryRepr::admit`] refuses beside the plan's presence,
/// or a nonempty plan [`crate::plugin::repr::admit_precision_plan`] refuses.
pub(crate) fn admit_tensor_placement_question(
    shape: &crate::plugin::repr::ModelShapeRepr,
    manifest: &[u8],
    manifest_hash: ContentHashRepr,
    metadata: Option<(&[u8], ContentHashRepr)>,
    query: &crate::plugin::repr::TensorPlacementQueryRepr,
    plan: &[crate::plugin::repr::PrecisionRoleRepr],
) -> PluginResult<()> {
    let function = GroupFunction::GetTensorPlacement;
    shape.admit_placement_shape(function)?;
    admit_manifest_for(manifest, manifest_hash, function)?;
    if let Some((bytes, hash)) = metadata {
        admit_metadata_for(bytes, hash, function)?;
    }
    query.admit(!plan.is_empty())?;
    if !plan.is_empty() {
        crate::plugin::repr::admit_precision_plan(plan, function)?;
    }
    Ok(())
}

/// [`admit_window_manifest`]'s rule, refused as `function`'s.
pub(crate) fn admit_manifest_for(
    manifest: &[u8],
    manifest_hash: ContentHashRepr,
    function: GroupFunction,
) -> PluginResult<()> {
    if manifest.is_empty() || manifest.len() > 64 * 1024 * 1024 {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    manifest_hash
        .to_hash()
        .map(|_| ())
        .map_err(|_| PluginRefusal::MalformedBuffer { function })
}

/// **The most bytes the resident metadata a working-set word carries may be** (ABI 58): the codec's
/// `MAX_RESIDENT_PROFILE_METADATA_BYTES`, 4 MiB, written here because the shipped library does not depend on the codec
/// (a device test holds the two equal).
pub(crate) const WORKING_SET_METADATA_BYTES: usize = 4 * 1024 * 1024;

/// **Resident metadata as a working-set word may carry it** (ABI 58): nonempty, at most [`WORKING_SET_METADATA_BYTES`],
/// under a canonical content address; refused as `function`'s. Whether the manifest names that address is each
/// callee's check through the codec (`tenta_execution_artifact::metadata_named_by`).
pub(crate) fn admit_metadata_for(
    metadata: &[u8],
    metadata_hash: ContentHashRepr,
    function: GroupFunction,
) -> PluginResult<()> {
    if metadata.is_empty() || metadata.len() > WORKING_SET_METADATA_BYTES {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    metadata_hash
        .to_hash()
        .map(|_| ())
        .map_err(|_| PluginRefusal::MalformedBuffer { function })
}

/// **The manifest and the resident metadata a working-set word is asked beside, refused before any backend is
/// reached** (ABI 57 and 58, `plan_working_set_bytes` and `plan_stage_working_set`), by this one function in both
/// hosting modes: none (the word prices from the shape), a manifest [`admit_window_manifest`]'s rule takes, or such a
/// manifest beside metadata [`admit_metadata_for`] takes. Metadata beside no manifest is refused.
pub(crate) fn admit_working_set_artifacts(
    manifest: Option<(&[u8], ContentHashRepr)>,
    metadata: Option<(&[u8], ContentHashRepr)>,
    function: GroupFunction,
) -> PluginResult<()> {
    match (manifest, metadata) {
        (None, None) => Ok(()),
        (None, Some(_)) => Err(PluginRefusal::MalformedBuffer { function }),
        (Some((bytes, hash)), metadata) => {
            admit_manifest_for(bytes, hash, function)?;
            metadata.map_or(Ok(()), |(bytes, hash)| {
                admit_metadata_for(bytes, hash, function)
            })
        }
    }
}

/// **The artifact descriptor a working-set word crosses with** (ABI 57 and 58, the manifest and the resident metadata
/// alike): [`ArtifactRepr::NULL`] for none, else the address and its bytes, borrowed for the call.
pub(crate) fn working_set_artifact(artifact: Option<(&[u8], ContentHashRepr)>) -> ArtifactRepr {
    match artifact {
        None => ArtifactRepr::NULL,
        Some((bytes, hash)) => ArtifactRepr::of(hash, bytes),
    }
}

/// **The disk ceiling a model may report streaming** (ADR-0040 §4): the one its load's accepted
/// tiers set, found through the load the model was sealed from; zero for a model whose load was
/// set no disk tier, or that this host did not seal.
pub(crate) fn disk_ceiling_of<'a>(
    sealed_loads: impl IntoIterator<Item = (&'a (u64, u64), &'a ModelHandle)>,
    ceiling_of_load: impl Fn(&(u64, u64)) -> Option<u64>,
    model: ModelHandle,
) -> u64 {
    sealed_loads
        .into_iter()
        .find(|(_, sealed)| **sealed == model)
        .and_then(|(load, _)| ceiling_of_load(load))
        .unwrap_or(0)
}

/// **A ledger every word of which the admission refuses**, the out-parameter a ledger word starts
/// from: a callback that wrote nothing is refused rather than read as a ledger of zeros.
fn unwritten_ledger() -> PlacementLedgerRepr {
    PlacementLedgerRepr {
        struct_size: 0,
        card_before: 0,
        card_now: 0,
        weights: 0,
        weights_on_card: 0,
        weights_in_host: 0,
        cache: 0,
        cache_on_card: 0,
        cache_in_host: 0,
        working: 0,
        host: 0,
        on_card_total: 0,
        card_says: 0,
        unaccounted: 0,
        consistent: u32::MAX,
        reserved: u32::MAX,
        live_card: 0,
        live_host: 0,
        parked_card: 0,
        parked_host: 0,
        parked_units: 0,
        quarantined_card: 0,
        quarantined_host: 0,
        quarantined_units: 0,
        kernel_owned_card: 0,
        kernel_owned_host: 0,
        retired_units: 0,
        blocking_queues: 0,
        queue_create_failures: 0,
        unrung_destroy_failures: 0,
        frozen_queues: 0,
        queue_quarantine_kind: u32::MAX,
        queue_quarantine_errno: 0,
        freeze_kind: u32::MAX,
        freeze_errno: 0,
        freeze_phase: u32::MAX,
        freeze_reserved: u32::MAX,
    }
}

/// **The destination of a `get_precision_plan`, checked before the call (ABI 22)**: one to
/// [`crate::plugin::repr::PRECISION_PLAN_MAX_ROLES`] entries, so every worker frame of it is
/// bounded and an answer always fits one of the bound's size.
pub(crate) fn admit_precision_destination(
    capacity: usize,
    function: GroupFunction,
) -> PluginResult<()> {
    if !(1..=crate::plugin::repr::PRECISION_PLAN_MAX_ROLES).contains(&capacity) {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    Ok(())
}

/// **The destination of a `get_tensor_links`, checked before the call (ABI 23)**: one to
/// [`crate::plugin::repr::TENSOR_LINKS_MAX`] entries, so every worker frame of it is bounded and the
/// widest group's answer fits one of the bound's size.
pub(crate) fn admit_links_destination(
    capacity: usize,
    function: GroupFunction,
) -> PluginResult<()> {
    if !(1..=crate::plugin::repr::TENSOR_LINKS_MAX).contains(&capacity) {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    Ok(())
}

/// **A stage a `get_stage_ledger` may name, checked before the call (ABI 21)**: below
/// [`crate::plugin::repr::DEVICE_SPAN_MAX_STAGES`], since no model has more stages. The model's
/// own stage count is the backend's to check.
pub(crate) fn admit_stage_index(stage: u32, function: GroupFunction) -> PluginResult<()> {
    if stage as usize >= crate::plugin::repr::DEVICE_SPAN_MAX_STAGES {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    Ok(())
}

/// **A stage's ledger, admitted (ABI 21)**, by this one function in both hosting modes: every rule
/// [`PlacementLedgerRepr::admit`] holds a ledger to, its disk share being what its weights leave
/// out of the card and the host — never negative, and no more than `disk_ceiling`, the ceiling set
/// on the model's load (zero for a load given no disk tier). A stage's disk share is not reported
/// on its own, so the ledger's own figures carry it, bounded rather than matched.
pub(crate) fn admit_stage_ledger(
    ledger: &PlacementLedgerRepr,
    disk_ceiling: u64,
    function: GroupFunction,
) -> PluginResult<()> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    let on_disk = ledger
        .weights
        .checked_sub(ledger.weights_on_card)
        .and_then(|rest| rest.checked_sub(ledger.weights_in_host))
        .ok_or_else(malformed)?;
    if on_disk > disk_ceiling {
        return Err(malformed());
    }
    ledger.admit(on_disk).map_err(|_| malformed())
}

/// **A disk-share refusal met while reading a ledger, as the ledger's own** (ADR-0040 §4): the
/// ledger read is one question to its caller, and a worker's refusal crosses as a code the client
/// names by the opcode it asked — the ledger's — so the in-process adapter names it the same way.
pub(crate) fn as_ledger_refusal(refusal: PluginRefusal) -> PluginRefusal {
    let function = GroupFunction::GetPlacementLedger;
    match refusal {
        PluginRefusal::MalformedBuffer { .. } => PluginRefusal::MalformedBuffer { function },
        PluginRefusal::MissingOutput { .. } => PluginRefusal::MissingOutput { function },
        PluginRefusal::PluginRefused { status, .. } => {
            PluginRefusal::PluginRefused { function, status }
        }
        PluginRefusal::PluginPanicked { .. } => PluginRefusal::PluginPanicked { function },
        other => other,
    }
}

/// **A seat's disk share, admitted** (ADR-0040 §4): a report that is one, no more than the disk
/// ceiling set on the model's load. Both hosting modes hold it to this one rule.
pub(crate) fn admit_weights_on_disk(
    answer: &crate::plugin::repr::WeightsOnDiskRepr,
    ceiling: u64,
    function: GroupFunction,
) -> PluginResult<()> {
    answer.admit()?;
    if answer.weights_on_disk > ceiling {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    Ok(())
}

/// **The destinations a step word is given must be exactly the steps it is given, at one width.**
///
/// One destination per step, none empty, and all of one width — the vocabulary the backend then
/// writes at. Anything else is refused before any step runs, because the alternative is a backend
/// writing one row into another row's words or past the end of the caller's storage.
///
/// Zero steps is refused by [`admit_batched_request`] before this is reached, and refused again
/// here without a clause of its own: no steps admits no destinations, no destinations is no width,
/// and a width of zero is refused below. A clause no witness can tell from its neighbour is a
/// clause that can be deleted unnoticed, which is what this one was.
pub(crate) fn admit_row_destinations(
    steps: usize,
    rows: &[&mut [f32]],
    function: GroupFunction,
) -> PluginResult<()> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    if rows.len() != steps {
        return Err(malformed());
    }
    let width = rows.first().map_or(0, |row| row.len());
    if width == 0 || rows.iter().any(|row| row.len() != width) {
        return Err(malformed());
    }
    Ok(())
}

/// **What a caller may ask a `verify_rows` for, checked before the call (ABI 20)**, in both
/// hosting modes by this one function, and answering the rows it asks for: at least one run, each
/// of one to [`crate::plugin::repr::SPECULATIVE_VERIFY_MAX_TOKENS`] tokens at positions that do not
/// overflow, no slot named twice, at most `most_rows` rows in all (the model's verify-call rows, ABI 84), and one destination per row at one non-zero width — the rule
/// [`admit_row_destinations`] holds a step word's rows to. The width against the vocabulary, the
/// seats' positions, a pending verify and the reservations are the backend's to check.
pub fn admit_verify_rows_request(
    runs: &[crate::plugin::repr::VerifyRunInput<'_>],
    rows: &[&mut [f32]],
    most_rows: u64,
    function: GroupFunction,
) -> PluginResult<usize> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    let mut total: usize = 0;
    for (index, run) in runs.iter().enumerate() {
        if run.tokens.is_empty()
            || run.tokens.len() as u64 > crate::plugin::repr::SPECULATIVE_VERIFY_MAX_TOKENS
            || run
                .first_position
                .checked_add(run.tokens.len() as u64)
                .is_none()
            || runs
                .get(..index)
                .is_some_and(|earlier| earlier.iter().any(|seen| seen.slot == run.slot))
        {
            return Err(malformed());
        }
        total = total.saturating_add(run.tokens.len());
    }
    if total == 0 || total as u64 > most_rows {
        return Err(malformed());
    }
    admit_row_destinations(total, rows, function)?;
    Ok(total)
}

/// **What a caller may ask a `prefill_rows` for, checked before the call (ABI 30)**, in both
/// hosting modes by this one function, and answering the rows it owes: one to
/// [`crate::plugin::repr::BATCHED_PREFILL_MAX_CHUNKS`] chunks, each of one to
/// [`crate::plugin::repr::BATCHED_PREFILL_MAX_CHUNK_TOKENS`] tokens at positions that do not
/// overflow, no slot named twice, at most [`crate::plugin::repr::BATCHED_PREFILL_MAX_TOKENS`]
/// tokens in all, and one destination per deciding chunk at one non-zero width — the rule
/// [`admit_row_destinations`] holds a step word's rows to. A call none of whose chunks decides
/// carries no destination. The width against the vocabulary, the seats' positions, a pending
/// verify and the reservations are the backend's to check.
/// **What both hosting modes hold a `prefill_chunk_run` call to before it crosses** (ABI 72, group 48):
/// [`crate::plugin::repr::admit_prefill_chunk_run`]'s rules over the borrowed chunks and the destinations' widths (all
/// of one non-zero width, the plugin knowing the vocabulary). Answers the rows the run owes, zero or one.
///
/// # Errors
///
/// `MalformedBuffer` naming the word, before any work.
pub fn admit_prefill_chunk_run_request(
    chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
    rows: &[&mut [f32]],
) -> PluginResult<usize> {
    let representations: Vec<crate::plugin::repr::PrefillChunkRepr> = chunks
        .iter()
        .map(crate::plugin::repr::PrefillChunkInput::repr)
        .collect();
    let widths: Vec<usize> = rows.iter().map(|row| row.len()).collect();
    let owed = crate::plugin::repr::admit_prefill_chunk_run(&representations, &widths, None)?;
    Ok(usize::from(owed == 1))
}

pub fn admit_prefill_rows_request(
    chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
    rows: &[&mut [f32]],
    function: GroupFunction,
) -> PluginResult<usize> {
    let deciding = admit_prefill_chunks(chunks, function)?;
    if deciding == 0 {
        if !rows.is_empty() {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
        return Ok(0);
    }
    admit_row_destinations(deciding, rows, function)?;
    Ok(deciding)
}

/// [`admit_prefill_rows_request`]'s rules for the chunks alone, answering how many decide: one to
/// [`crate::plugin::repr::BATCHED_PREFILL_MAX_CHUNKS`] chunks, each of one to
/// [`crate::plugin::repr::BATCHED_PREFILL_MAX_CHUNK_TOKENS`] tokens at positions that do not
/// overflow, a `prompt_end` at or past the chunk's end and equal to it for a deciding chunk
/// (ABI 48, [`crate::plugin::repr::admit_prompt_end`]), no slot named twice and at most [`crate::plugin::repr::BATCHED_PREFILL_MAX_TOKENS`]
/// tokens in all.
fn admit_prefill_chunks(
    chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
    function: GroupFunction,
) -> PluginResult<usize> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    if chunks.is_empty() || chunks.len() as u64 > crate::plugin::repr::BATCHED_PREFILL_MAX_CHUNKS {
        return Err(malformed());
    }
    let mut total: u64 = 0;
    let mut deciding: usize = 0;
    for (index, chunk) in chunks.iter().enumerate() {
        if chunk.tokens.is_empty()
            || chunk.tokens.len() as u64 > crate::plugin::repr::BATCHED_PREFILL_MAX_CHUNK_TOKENS
            || crate::plugin::repr::admit_prompt_end(
                chunk.first_position,
                chunk.tokens.len() as u64,
                chunk.decides,
                chunk.prompt_end,
            )
            .is_none()
            || crate::plugin::repr::admit_decode_row(
                chunk.decides,
                chunk.decode_row,
                chunk.tokens.len() as u64,
            )
            .is_none()
            || chunks
                .get(..index)
                .is_some_and(|earlier| earlier.iter().any(|seen| seen.slot == chunk.slot))
        {
            return Err(malformed());
        }
        total = total.saturating_add(chunk.tokens.len() as u64);
        deciding += usize::from(chunk.decides);
    }
    if total > crate::plugin::repr::BATCHED_PREFILL_MAX_TOKENS {
        return Err(malformed());
    }
    Ok(deciding)
}

/// **The row destinations and pick records a greedy word is given, for `entries` answered
/// entries flagged by `picks`** (ABI 32): every flag `0` or `1`, one record a flagged entry, one
/// destination an unflagged one at one non-zero width that a token id can index. Answers the
/// vocabulary the records are admitted against: the rows' width, or — for a call that carries no
/// row, all of its entries flagged — `u32::MAX`, since the host keeps no model's vocabulary beside
/// its executable and the record's own rules then bound it alone.
fn admit_greedy_destinations(
    flags: impl Iterator<Item = u8>,
    rows: &[&mut [f32]],
    answers: &[crate::plugin::repr::GreedyPickRepr],
    function: GroupFunction,
) -> PluginResult<u32> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    let mut flagged: usize = 0;
    let mut unflagged: usize = 0;
    for flag in flags {
        match flag {
            0 => unflagged += 1,
            1 => flagged += 1,
            _ => return Err(malformed()),
        }
    }
    if answers.len() != flagged {
        return Err(malformed());
    }
    if unflagged == 0 {
        if !rows.is_empty() {
            return Err(malformed());
        }
        return Ok(u32::MAX);
    }
    admit_row_destinations(unflagged, rows, function)?;
    u32::try_from(rows.first().map_or(0, |row| row.len())).map_err(|_| malformed())
}

/// **What a caller may ask a `step_greedy` for, checked before the call (ABI 32)**, in both hosting
/// modes by this one function: everything [`admit_batched_request`] refuses of the steps and the
/// presence bytes, then one flag a step, each `0` or `1`, one destination a step flagged `0` at
/// one non-zero width (the rule [`admit_row_destinations`] holds a step word's rows to) and one
/// record a step flagged `1`. Answers the vocabulary bound the answered records are admitted
/// against: the rows' width, or `u32::MAX` when every step is flagged and no row is carried. The
/// width against the vocabulary, the seats and the reservations are the backend's to check.
pub fn admit_step_greedy_request(
    steps: &[BatchedStepRepr],
    picks: &[u8],
    rows: &[&mut [f32]],
    answers: &[crate::plugin::repr::GreedyPickRepr],
    presence: &[u8],
    function: GroupFunction,
) -> PluginResult<u32> {
    admit_batched_request(steps, presence, function)?;
    if picks.len() != steps.len() {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    admit_greedy_destinations(picks.iter().copied(), rows, answers, function)
}

/// **What a caller may ask a `prefill_greedy` for, checked before the call (ABI 32)**, in both
/// hosting modes by this one function: everything [`admit_prefill_rows_request`] refuses of the
/// chunks, then one flag a chunk, each `0` or `1` and `1` only on a deciding chunk, one destination
/// a deciding chunk flagged `0` at one non-zero width and one record a deciding chunk flagged `1`.
/// Answers the number of deciding chunks and the vocabulary bound the records are admitted against
/// (the rows' width, or `u32::MAX` when no row is carried).
pub fn admit_prefill_greedy_request(
    chunks: &[crate::plugin::repr::PrefillChunkInput<'_>],
    picks: &[u8],
    rows: &[&mut [f32]],
    answers: &[crate::plugin::repr::GreedyPickRepr],
    function: GroupFunction,
) -> PluginResult<(usize, u32)> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    let deciding = admit_prefill_chunks(chunks, function)?;
    if picks.len() != chunks.len()
        || chunks
            .iter()
            .zip(picks)
            .any(|(chunk, flag)| !chunk.decides && *flag != 0)
    {
        return Err(malformed());
    }
    let flags = chunks
        .iter()
        .zip(picks)
        .filter(|(chunk, _)| chunk.decides)
        .map(|(_, flag)| *flag);
    let vocabulary = admit_greedy_destinations(flags, rows, answers, function)?;
    Ok((deciding, vocabulary))
}

/// **What a caller may ask a `verify_greedy` for, checked before the call (ABI 33)**, in both
/// hosting modes by this one function: everything [`admit_verify_rows_request`] refuses of the
/// runs (the rows' destinations aside), then one flag a run, each `0` or `1`, one destination per
/// row of the runs flagged `0` at one non-zero width (the rule [`admit_row_destinations`] holds a
/// step word's rows to) and one record per row of the runs flagged `1`: the records are exactly
/// the sum of the flagged runs' lengths and the destinations the sum of the others'. Answers the
/// rows the call owes (flagged or not) and the vocabulary bound the answered records are
/// admitted against: the rows' width, or `u32::MAX` when every run is flagged and no row is
/// carried. The width against the vocabulary, the seats' positions, a pending verify and the
/// reservations are the backend's to check.
pub fn admit_verify_greedy_request(
    runs: &[crate::plugin::repr::VerifyRunInput<'_>],
    picks: &[u8],
    rows: &[&mut [f32]],
    answers: &[crate::plugin::repr::GreedyPickRepr],
    most_rows: u64,
    function: GroupFunction,
) -> PluginResult<(usize, u32)> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    if picks.len() != runs.len() {
        return Err(malformed());
    }
    // The runs' own rules, exactly `verify_rows`': asked with the destinations they would carry
    // were no run flagged, so one function holds both words to one rule.
    let mut total: usize = 0;
    for (index, run) in runs.iter().enumerate() {
        if run.tokens.is_empty()
            || run.tokens.len() as u64 > crate::plugin::repr::SPECULATIVE_VERIFY_MAX_TOKENS
            || run
                .first_position
                .checked_add(run.tokens.len() as u64)
                .is_none()
            || runs
                .get(..index)
                .is_some_and(|earlier| earlier.iter().any(|seen| seen.slot == run.slot))
        {
            return Err(malformed());
        }
        total = total.saturating_add(run.tokens.len());
    }
    if total == 0 || total as u64 > most_rows {
        return Err(malformed());
    }
    let flags = runs
        .iter()
        .zip(picks)
        .flat_map(|(run, flag)| std::iter::repeat_n(*flag, run.tokens.len()));
    let vocabulary = admit_greedy_destinations(flags, rows, answers, function)?;
    Ok((total, vocabulary))
}

/// **What a `step_greedy` may answer, checked after the call (ABI 32)**: everything
/// [`admit_batched_answer`] holds a batched step to, and every record of an answered flagged step
/// admitted against `vocabulary`. A record of a flagged step the backend did not answer is not
/// read.
pub(crate) fn admit_step_greedy_answer(
    answered: u64,
    picks: &[u8],
    presence: &[u8],
    answers: &[crate::plugin::repr::GreedyPickRepr],
    vocabulary: u32,
    function: GroupFunction,
) -> PluginResult<()> {
    admit_batched_answer(answered, picks.len(), presence, function)?;
    let mut records = answers.iter();
    for (flag, mark) in picks.iter().zip(presence) {
        if *flag != 1 {
            continue;
        }
        let record = records
            .next()
            .ok_or(PluginRefusal::MalformedBuffer { function })?;
        if *mark == 1 && record.admit(vocabulary).is_err() {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
    }
    Ok(())
}

/// **What a `verify_greedy` may answer, checked after the call (ABI 33)**: every row of the call
/// ([`admit_counted_answer`], flagged or not), and every record admitted against `vocabulary`.
/// The same rule as a `prefill_greedy`'s, over rows instead of deciding chunks.
pub(crate) fn admit_verify_greedy_answer(
    answered: u64,
    total: usize,
    answers: &[crate::plugin::repr::GreedyPickRepr],
    vocabulary: u32,
    function: GroupFunction,
) -> PluginResult<()> {
    admit_prefill_greedy_answer(answered, total, answers, vocabulary, function)
}

/// **What a `prefill_greedy` may answer, checked after the call (ABI 32)**: every deciding chunk
/// ([`admit_counted_answer`]), and every record admitted against `vocabulary`.
pub(crate) fn admit_prefill_greedy_answer(
    answered: u64,
    deciding: usize,
    answers: &[crate::plugin::repr::GreedyPickRepr],
    vocabulary: u32,
    function: GroupFunction,
) -> PluginResult<()> {
    admit_counted_answer(answered, deciding, function)?;
    if answers
        .iter()
        .any(|record| record.admit(vocabulary).is_err())
    {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    Ok(())
}

/// **The row destinations and pick records a sampled word is given** (ABI 45): one kind and one
/// parameter record an entry, every kind `0`, `1` or `2`, the parameters of a kind `0` or `1`
/// entry all zero ([`crate::plugin::repr::SamplingParamsRepr::is_zero`]) and those of a kind `2`
/// entry admitted against the vocabulary, one destination a row of kind `0` at one non-zero width
/// that a token id can index, one greedy record a row of kind `1` and one sampled record a row of
/// kind `2`; `lengths` is the rows each entry stands for. Answers the vocabulary the parameters
/// and the records are admitted against: the rows' width, or `u32::MAX` for a call that carries no
/// row, as [`admit_greedy_destinations`] answers it.
#[allow(
    clippy::too_many_arguments,
    reason = "the word's own buffers, as the C table spells them"
)]
/// **A capped draw goes only to a device whose picks apply the cap** (ABI 71): where `declared` (the device's
/// `sampled-soft-cap`) is false, a sampled record with a soft-cap is refused before the call, so a backend that never
/// declared the cap is never handed one it would draw from the raw row.
pub fn admit_soft_cap_declared(
    kinds: &[u8],
    params: &[crate::plugin::repr::SamplingParamsRepr],
    declared: bool,
    function: GroupFunction,
) -> PluginResult<()> {
    let capped = kinds.iter().zip(params).any(|(kind, entry)| {
        *kind == crate::plugin::repr::SAMPLED_KIND_SAMPLED && entry.soft_cap.to_bits() != 0
    });
    if capped && !declared {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "the word's own arguments, as the C table spells them, and the device's declaration"
)]
fn admit_sampled_destinations(
    kinds: &[u8],
    params: &[crate::plugin::repr::SamplingParamsRepr],
    lengths: impl Iterator<Item = usize>,
    rows: &[&mut [f32]],
    greedy: &[crate::plugin::repr::GreedyPickRepr],
    sampled: &[crate::plugin::repr::SampledPickRepr],
    soft_cap_declared: bool,
    function: GroupFunction,
) -> PluginResult<u32> {
    use crate::plugin::repr::{SAMPLED_KIND_GREEDY, SAMPLED_KIND_ROW, SAMPLED_KIND_SAMPLED};
    let malformed = || PluginRefusal::MalformedBuffer { function };
    if params.len() != kinds.len() {
        return Err(malformed());
    }
    let (mut answered_rows, mut greedy_records, mut sampled_records) = (0_usize, 0_usize, 0_usize);
    for ((kind, entry), length) in kinds.iter().zip(params).zip(lengths) {
        match *kind {
            SAMPLED_KIND_ROW | SAMPLED_KIND_GREEDY if !entry.is_zero() => return Err(malformed()),
            SAMPLED_KIND_ROW => answered_rows += length,
            SAMPLED_KIND_GREEDY => greedy_records += length,
            SAMPLED_KIND_SAMPLED => sampled_records += length,
            _ => return Err(malformed()),
        }
    }
    if greedy.len() != greedy_records || sampled.len() != sampled_records {
        return Err(malformed());
    }
    let vocabulary = if answered_rows == 0 {
        if !rows.is_empty() {
            return Err(malformed());
        }
        u32::MAX
    } else {
        admit_row_destinations(answered_rows, rows, function)?;
        u32::try_from(rows.first().map_or(0, |row| row.len())).map_err(|_| malformed())?
    };
    for (kind, entry) in kinds.iter().zip(params) {
        if *kind == SAMPLED_KIND_SAMPLED && entry.admit(vocabulary).is_err() {
            return Err(malformed());
        }
    }
    admit_soft_cap_declared(kinds, params, soft_cap_declared, function)?;
    Ok(vocabulary)
}

/// **What a caller may ask a `step_sampled` for, checked before the call (ABI 45)**, in both
/// hosting modes by this one function: everything [`admit_batched_request`] refuses of the steps
/// and the presence bytes, then one kind and one parameter record a step under the rules of the
/// kinds, one destination a step of kind `0` at one non-zero width (the rule
/// [`admit_row_destinations`] holds a step word's rows to), one greedy record a step of kind `1`
/// and one sampled record a step of kind `2`. Answers the vocabulary bound the answered records are
/// admitted against: the rows' width, or `u32::MAX` when no row is carried. The width against the
/// vocabulary, the seats and the reservations are the backend's to check.
#[allow(
    clippy::too_many_arguments,
    reason = "the word's own arguments, as the C table spells them"
)]
pub fn admit_step_sampled_request(
    steps: &[BatchedStepRepr],
    kinds: &[u8],
    params: &[crate::plugin::repr::SamplingParamsRepr],
    rows: &[&mut [f32]],
    greedy: &[crate::plugin::repr::GreedyPickRepr],
    sampled: &[crate::plugin::repr::SampledPickRepr],
    presence: &[u8],
    soft_cap_declared: bool,
    function: GroupFunction,
) -> PluginResult<u32> {
    admit_batched_request(steps, presence, function)?;
    if kinds.len() != steps.len() {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    admit_sampled_destinations(
        kinds,
        params,
        std::iter::repeat_n(1, steps.len()),
        rows,
        greedy,
        sampled,
        soft_cap_declared,
        function,
    )
}

/// **What a caller may ask a `verify_sampled` for, checked before the call (ABI 45)**, in both
/// hosting modes by this one function: everything [`admit_verify_greedy_request`] refuses of the
/// runs, then one kind and one parameter record a run under the rules of the kinds, one
/// destination per row of the runs of kind `0`, one greedy record per row of the runs of kind `1`
/// and one sampled record per row of the runs of kind `2`. Answers the rows the call owes (of every
/// kind) and the vocabulary bound the answered records are admitted against.
#[allow(
    clippy::too_many_arguments,
    reason = "the word's own arguments, as the C table spells them"
)]
pub fn admit_verify_sampled_request(
    runs: &[crate::plugin::repr::VerifyRunInput<'_>],
    kinds: &[u8],
    params: &[crate::plugin::repr::SamplingParamsRepr],
    rows: &[&mut [f32]],
    greedy: &[crate::plugin::repr::GreedyPickRepr],
    sampled: &[crate::plugin::repr::SampledPickRepr],
    soft_cap_declared: bool,
    most_rows: u64,
    function: GroupFunction,
) -> PluginResult<(usize, u32)> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    if kinds.len() != runs.len() {
        return Err(malformed());
    }
    let mut total: usize = 0;
    for (index, run) in runs.iter().enumerate() {
        if run.tokens.is_empty()
            || run.tokens.len() as u64 > crate::plugin::repr::SPECULATIVE_VERIFY_MAX_TOKENS
            || run
                .first_position
                .checked_add(run.tokens.len() as u64)
                .is_none()
            || runs
                .get(..index)
                .is_some_and(|earlier| earlier.iter().any(|seen| seen.slot == run.slot))
        {
            return Err(malformed());
        }
        total = total.saturating_add(run.tokens.len());
    }
    if total == 0 || total as u64 > most_rows {
        return Err(malformed());
    }
    let vocabulary = admit_sampled_destinations(
        kinds,
        params,
        runs.iter().map(|run| run.tokens.len()),
        rows,
        greedy,
        sampled,
        soft_cap_declared,
        function,
    )?;
    Ok((total, vocabulary))
}

/// **What a `step_sampled` may answer, checked after the call (ABI 45)**: everything
/// [`admit_batched_answer`] holds a batched step to, and every record of an answered step of kind
/// `1` or `2` admitted against `vocabulary` by its own rule. A record of a step the backend did not
/// answer is not read.
pub(crate) fn admit_step_sampled_answer(
    answered: u64,
    kinds: &[u8],
    presence: &[u8],
    greedy: &[crate::plugin::repr::GreedyPickRepr],
    sampled: &[crate::plugin::repr::SampledPickRepr],
    vocabulary: u32,
    function: GroupFunction,
) -> PluginResult<()> {
    use crate::plugin::repr::{SAMPLED_KIND_GREEDY, SAMPLED_KIND_SAMPLED};
    let malformed = || PluginRefusal::MalformedBuffer { function };
    admit_batched_answer(answered, kinds.len(), presence, function)?;
    let mut greedy = greedy.iter();
    let mut sampled = sampled.iter();
    for (kind, mark) in kinds.iter().zip(presence) {
        let holds = match *kind {
            SAMPLED_KIND_GREEDY => greedy
                .next()
                .ok_or_else(malformed)?
                .admit(vocabulary)
                .is_ok(),
            SAMPLED_KIND_SAMPLED => sampled
                .next()
                .ok_or_else(malformed)?
                .admit(vocabulary)
                .is_ok(),
            _ => true,
        };
        if *mark == 1 && !holds {
            return Err(malformed());
        }
    }
    Ok(())
}

/// **What a `verify_sampled` may answer, checked after the call (ABI 45)**: every row of the call
/// ([`admit_counted_answer`], of every kind), and every record admitted against `vocabulary` by its
/// own rule.
pub(crate) fn admit_verify_sampled_answer(
    answered: u64,
    total: usize,
    greedy: &[crate::plugin::repr::GreedyPickRepr],
    sampled: &[crate::plugin::repr::SampledPickRepr],
    vocabulary: u32,
    function: GroupFunction,
) -> PluginResult<()> {
    admit_counted_answer(answered, total, function)?;
    if greedy
        .iter()
        .any(|record| record.admit(vocabulary).is_err())
        || sampled
            .iter()
            .any(|record| record.admit(vocabulary).is_err())
    {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    Ok(())
}

/// **What a caller may ask a `verify_speculative` for, checked before the call (ABI 46)**, in both
/// hosting modes by this one function: everything [`admit_verify_sampled_request`] refuses of the
/// runs, then [`crate::plugin::repr::admit_speculative_kinds`] over the kinds, parameters,
/// proposals and destinations. Answers the rows the call owes (of every kind) and the vocabulary
/// bound the answered records are admitted against.
#[allow(
    clippy::too_many_arguments,
    reason = "the word's own arguments, as the C table spells them"
)]
pub fn admit_verify_speculative_request(
    runs: &[crate::plugin::repr::VerifyRunInput<'_>],
    kinds: &[u8],
    params: &[crate::plugin::repr::SamplingParamsRepr],
    proposals: &[crate::plugin::repr::DraftProposalRepr],
    rows: &[&mut [f32]],
    greedy: &[crate::plugin::repr::GreedyPickRepr],
    sampled: &[crate::plugin::repr::SampledPickRepr],
    speculative: &[crate::plugin::repr::SpeculativePickRepr],
    soft_cap_declared: bool,
    most_rows: u64,
    function: GroupFunction,
) -> PluginResult<(usize, u32)> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    if kinds.len() != runs.len() {
        return Err(malformed());
    }
    admit_soft_cap_declared(kinds, params, soft_cap_declared, function)?;
    for (index, run) in runs.iter().enumerate() {
        if run.tokens.is_empty()
            || run.tokens.len() as u64 > crate::plugin::repr::SPECULATIVE_VERIFY_MAX_TOKENS
            || run
                .first_position
                .checked_add(run.tokens.len() as u64)
                .is_none()
            || runs
                .get(..index)
                .is_some_and(|earlier| earlier.iter().any(|seen| seen.slot == run.slot))
        {
            return Err(malformed());
        }
    }
    let widths: Vec<usize> = rows.iter().map(|row| row.len()).collect();
    let tokens: Vec<&[u32]> = runs.iter().map(|run| run.tokens).collect();
    let total = crate::plugin::repr::admit_speculative_kinds(
        kinds,
        params,
        &tokens,
        proposals,
        &widths,
        greedy.len(),
        sampled.len(),
        speculative.len(),
        None,
        function,
    )?;
    if total > most_rows {
        return Err(malformed());
    }
    let vocabulary = widths
        .first()
        .map_or(Ok(u32::MAX), |width| u32::try_from(*width))
        .map_err(|_| malformed())?;
    Ok((total as usize, vocabulary))
}

/// **What a `verify_speculative` may answer, checked after the call (ABI 46)**: every row of the
/// call ([`admit_counted_answer`], of every kind), every greedy and sampled record admitted against
/// `vocabulary` by its own rule, and every speculative record by its own rule against the draft
/// token it judged (`drafts`, in record order).
#[allow(
    clippy::too_many_arguments,
    reason = "the word's own records, as the C table spells them"
)]
pub(crate) fn admit_verify_speculative_answer(
    answered: u64,
    total: usize,
    greedy: &[crate::plugin::repr::GreedyPickRepr],
    sampled: &[crate::plugin::repr::SampledPickRepr],
    speculative: &[crate::plugin::repr::SpeculativePickRepr],
    drafts: &[Option<u32>],
    vocabulary: u32,
    function: GroupFunction,
) -> PluginResult<()> {
    admit_verify_sampled_answer(answered, total, greedy, sampled, vocabulary, function)?;
    if speculative.len() != drafts.len()
        || speculative
            .iter()
            .zip(drafts)
            .any(|(record, draft)| record.admit(vocabulary, *draft).is_err())
    {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    Ok(())
}

/// **What a caller may ask an `encode_features` for, checked before the call (ABI 31)**, in both
/// hosting modes by this one function: one to [`crate::plugin::repr::FEATURE_WINDOW_MAX_BINS`] bins,
/// one to [`crate::plugin::repr::FEATURE_WINDOW_MAX_FRAMES`] frames and exactly `bins x frames`
/// values for a mel window, and since ABI 37 an image window's own bounds and grid
/// ([`crate::plugin::repr::FeatureWindowRepr::admit`]). The bin count against the model is the
/// backend's to check.
pub fn admit_encode_features_request(
    window: &crate::plugin::repr::FeatureWindowInput<'_>,
) -> PluginResult<()> {
    window.admit()
}

/// **What a caller may ask an `enqueue_encode_features` for, checked before the call** in both hosting modes by this one
/// function: a window [`admit_encode_features_request`] admits, with no cut budget (ABI 91): a queued window has nobody to
/// ask it again.
pub fn admit_enqueue_encode_features_request(
    window: &crate::plugin::repr::FeatureWindowInput<'_>,
) -> PluginResult<()> {
    admit_encode_features_request(window)?;
    if window.cut_ms() != 0 {
        return Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::EnqueueEncodeFeatures,
        });
    }
    Ok(())
}

/// **The pair an `attach_tower` names, checked before the call (ABI 38)**, in both hosting modes
/// by this one function, as [`admit_drafter_pair`] checks a drafter's: two whole contexts of the
/// current size with `slot == 0`, under one envelope on one device incarnation, a text context
/// that names a model, and a tower model distinct from it. A tower context whose model handle is
/// null detaches and names nothing further.
pub fn admit_attach_tower_request(
    text: &SeatContextRepr,
    tower: &SeatContextRepr,
) -> PluginResult<()> {
    let function = GroupFunction::AttachTower;
    text.admit(function)?;
    admit_drafter_pair(text, tower, function)
}

/// **What a caller may ask an `enqueue_step_rows` for, checked before the call (ABI 36)**, in both
/// hosting modes by this one function: at least one step, each step well-formed, no slot named
/// twice. The rows and the presence bytes are admitted at the collect, against these steps.
pub fn admit_enqueue_step_rows_request(
    steps: &[BatchedStepRepr],
    function: GroupFunction,
) -> PluginResult<()> {
    if steps.is_empty() {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    for (index, step) in steps.iter().enumerate() {
        step.admit()?;
        if steps
            .get(..index)
            .is_some_and(|earlier| earlier.iter().any(|seen| seen.slot == step.slot))
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
    }
    Ok(())
}

/// **What a caller may ask an `enqueue_step_greedy` for, checked before the call (ABI 44)**, in
/// both hosting modes by this one function: at least one step, each step well-formed
/// ([`crate::plugin::repr::ChainedStepRepr::admit`]), no slot named twice. Whether a seat may
/// take the step (its live tickets, the previous pick it names) is the host's per-seat rule and
/// the backend's own.
pub fn admit_enqueue_step_greedy_request(
    steps: &[crate::plugin::repr::ChainedStepRepr],
    function: GroupFunction,
) -> PluginResult<()> {
    if steps.is_empty() {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    for (index, step) in steps.iter().enumerate() {
        step.admit(function)?;
        if steps
            .get(..index)
            .is_some_and(|earlier| earlier.iter().any(|seen| seen.slot == step.slot))
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
    }
    Ok(())
}

/// **What a caller may ask an `enqueue_step_picks` for, checked before the call (ABI 70)**, in both hosting modes by
/// this one function: everything [`admit_enqueue_step_greedy_request`] refuses of the steps, then one kind and one
/// parameter record a step, each kind `1` (its parameters all zero) or `2` (its parameters admitted as `step_sampled`
/// admits them where no row is carried; its `position` is the draw's counter, the host's as `step_sampled`'s is).
/// Answers the greedy and the sampled steps counted, the records the collect owes.
pub fn admit_enqueue_step_picks_request(
    steps: &[crate::plugin::repr::ChainedStepRepr],
    kinds: &[u8],
    params: &[crate::plugin::repr::SamplingParamsRepr],
    soft_cap_declared: bool,
    function: GroupFunction,
) -> PluginResult<(usize, usize)> {
    use crate::plugin::repr::{SAMPLED_KIND_GREEDY, SAMPLED_KIND_SAMPLED};
    let malformed = || PluginRefusal::MalformedBuffer { function };
    admit_enqueue_step_greedy_request(steps, function)?;
    if kinds.len() != steps.len() || params.len() != steps.len() {
        return Err(malformed());
    }
    admit_soft_cap_declared(kinds, params, soft_cap_declared, function)?;
    let (mut greedy, mut sampled) = (0_usize, 0_usize);
    for (kind, entry) in kinds.iter().zip(params) {
        match *kind {
            SAMPLED_KIND_GREEDY if entry.is_zero() => greedy += 1,
            SAMPLED_KIND_SAMPLED if entry.admit(u32::MAX).is_ok() => {
                sampled += 1;
            }
            _ => return Err(malformed()),
        }
    }
    Ok((greedy, sampled))
}

/// **What a `collect_step_picks` may answer, checked after the call (ABI 70)**: the records of every step, and each
/// record admitted by its own rule against no vocabulary bound (no row is carried).
pub(crate) fn admit_step_picks_answer(
    written: u64,
    greedy: &[crate::plugin::repr::GreedyPickRepr],
    sampled: &[crate::plugin::repr::SampledPickRepr],
) -> bool {
    written == (greedy.len() + sampled.len()) as u64
        && greedy.iter().all(|record| record.admit(u32::MAX).is_ok())
        && sampled.iter().all(|record| record.admit(u32::MAX).is_ok())
}

/// **What a caller may ask a `synthesize` for, checked before the call (ABI 35)**, in both hosting
/// modes by this one function: [`crate::plugin::repr::SynthesisRequestRepr::admit`] against the
/// voice, every id inside its alphabet, and a destination of at least `ids x max_frames_per_id x hop`
/// samples. Answers that bound: the most samples the call may answer.
pub fn admit_synthesize_request(
    info: &crate::plugin::repr::VoiceInfoRepr,
    request: &crate::plugin::repr::SynthesisInput<'_>,
    destination_len: usize,
) -> PluginResult<u64> {
    let function = GroupFunction::Synthesize;
    let malformed = || PluginRefusal::MalformedBuffer { function };
    request.repr().admit(info)?;
    if request.ids.iter().any(|id| *id >= info.id_count) {
        return Err(malformed());
    }
    let bound = info
        .samples_bound(request.ids.len())
        .ok_or_else(malformed)?;
    if bound > crate::plugin::repr::SYNTHESIS_MAX_SAMPLES_PER_REQUEST
        || (destination_len as u64) < bound
    {
        return Err(malformed());
    }
    Ok(bound)
}

/// **What a caller may ask a `synthesize_rows` for, checked before the call (ABI 43)**, in both
/// hosting modes by this one function: one to
/// [`crate::plugin::repr::SYNTHESIS_ROWS_MAX`] requests with one destination each, and every row
/// as [`admit_synthesize_request`] admits a single one. Answers each row's bound.
pub fn admit_synthesize_rows_request(
    info: &crate::plugin::repr::VoiceInfoRepr,
    requests: &[crate::plugin::repr::SynthesisInput<'_>],
    destination_lens: &[usize],
) -> PluginResult<Vec<u64>> {
    let malformed = || PluginRefusal::MalformedBuffer {
        function: GroupFunction::SynthesizeRows,
    };
    if requests.is_empty()
        || requests.len() > crate::plugin::repr::SYNTHESIS_ROWS_MAX
        || requests.len() != destination_lens.len()
    {
        return Err(malformed());
    }
    let mut bounds = Vec::new();
    try_reserve_exact_vec(&mut bounds, requests.len(), GroupFunction::SynthesizeRows)?;
    for (request, length) in requests.iter().zip(destination_lens) {
        bounds.push(admit_synthesize_request(info, request, *length).map_err(|_| malformed())?);
    }
    Ok(bounds)
}

/// Room for `count` more elements, or the allocation refusal a hostile count would otherwise abort on.
fn try_reserve_exact_vec<T>(
    vector: &mut Vec<T>,
    count: usize,
    function: GroupFunction,
) -> PluginResult<()> {
    vector
        .try_reserve_exact(count)
        .map_err(|_| PluginRefusal::MalformedBuffer { function })
}

/// **What a caller may ask a `commit_verified` for, checked before the call (ABI 20)**: one to
/// `most_rows` admitted commits (the model's verify-call rows, ABI 84), no slot named twice.
pub fn admit_commit_request(
    commits: &[crate::plugin::repr::CommitVerifiedRepr],
    most_rows: u64,
    function: GroupFunction,
) -> PluginResult<()> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    if commits.is_empty() || commits.len() as u64 > most_rows {
        return Err(malformed());
    }
    for (index, commit) in commits.iter().enumerate() {
        commit.admit().map_err(|_| malformed())?;
        if commits
            .get(..index)
            .is_some_and(|earlier| earlier.iter().any(|seen| seen.slot == commit.slot))
        {
            return Err(malformed());
        }
    }
    Ok(())
}

/// **What a caller may ask a `draft` for, checked before the call (ABI 20)**: one to
/// [`crate::plugin::repr::SPECULATIVE_VERIFY_MAX_TOKENS`] slots, since no more can be verified in
/// one call.
pub fn admit_draft_request(capacity: usize, function: GroupFunction) -> PluginResult<()> {
    if capacity == 0 || capacity as u64 > crate::plugin::repr::SPECULATIVE_VERIFY_MAX_TOKENS {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    Ok(())
}

/// **The pair an `attach_drafter` names, checked before the call (ABI 20)**: two admitted contexts
/// with `slot == 0`, under one envelope on one device incarnation — a drafter shares its target's
/// security context, never another's — and a target that names a model. A drafter with a null
/// model detaches and names nothing further.
pub(crate) fn admit_drafter_pair(
    target: &SeatContextRepr,
    drafter: &SeatContextRepr,
    function: GroupFunction,
) -> PluginResult<()> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    drafter.admit(function)?;
    if target.slot != 0
        || drafter.slot != 0
        || target.model.is_null()
        || drafter.security != target.security
        || drafter.device_incarnation != target.device_incarnation
    {
        return Err(malformed());
    }
    if !drafter.model.is_null() && drafter.model == target.model {
        return Err(malformed());
    }
    Ok(())
}

/// **What a word that writes one answer per request may answer (ABI 20)**: every one of them. A
/// count short of the requests leaves a destination holding whatever the caller left there, and a
/// count past them is a backend that wrote outside what it was lent.
pub(crate) fn admit_counted_answer(
    written: u64,
    requested: usize,
    function: GroupFunction,
) -> PluginResult<()> {
    if written != requested as u64 {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    Ok(())
}

/// **What a caller may ask an `encode` for, checked before the call (ADR-0043)**, in both hosting
/// modes by this one function.
///
/// One to [`crate::plugin::repr::ENCODE_MAX_INPUTS`] inputs, each non-empty, a selected-logits
/// input naming one to [`crate::plugin::repr::ENCODE_MAX_SELECTED`] ids; one destination per
/// input; a selected-logits destination exactly as wide as its selection, and every hidden-state
/// destination one width, not zero. The host cannot know the model's hidden width, so the
/// backend holds that one against itself; what the host can refuse, it refuses here, before any
/// effect.
pub fn admit_encode_request(
    inputs: &[EncodeInput<'_>],
    outputs: &[&mut [f32]],
    function: GroupFunction,
) -> PluginResult<()> {
    let malformed = || PluginRefusal::MalformedBuffer { function };
    if inputs.is_empty()
        || inputs.len() > crate::plugin::repr::ENCODE_MAX_INPUTS
        || outputs.len() != inputs.len()
    {
        return Err(malformed());
    }
    let mut hidden_width: Option<usize> = None;
    for (input, output) in inputs.iter().zip(outputs) {
        if input.tokens.is_empty() {
            return Err(malformed());
        }
        match input.output {
            // A mean over the positions is as wide as one position's state (ABI 19).
            crate::plugin::repr::EncodeOutput::Hidden
            | crate::plugin::repr::EncodeOutput::MeanHidden
            | crate::plugin::repr::EncodeOutput::FirstHidden => {
                if output.is_empty() || hidden_width.is_some_and(|width| width != output.len()) {
                    return Err(malformed());
                }
                hidden_width = Some(output.len());
            }
            crate::plugin::repr::EncodeOutput::SelectedLogits(ids) => {
                if ids.is_empty()
                    || ids.len() > crate::plugin::repr::ENCODE_MAX_SELECTED
                    || output.len() != ids.len()
                {
                    return Err(malformed());
                }
            }
        }
    }
    Ok(())
}

/// **What an `encode` may answer, checked after the call (ADR-0043).** Every destination, or a
/// refusal: a count short of the inputs leaves some destination holding whatever the caller left
/// in it, and a count past them is a backend that wrote outside what it was lent.
pub(crate) fn admit_encode_answer(
    written: u64,
    inputs: usize,
    function: GroupFunction,
) -> PluginResult<()> {
    if written != inputs as u64 {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    Ok(())
}

/// **What a caller may ask a batched decode for, checked before the call.**
///
/// A presence buffer whose length is not the step count cannot carry one byte per step in submitted
/// order, so the pairing the whole design rests on would be a guess. It is refused here rather than
/// truncated.
pub(crate) fn admit_batched_request(
    steps: &[BatchedStepRepr],
    presence: &[u8],
    function: GroupFunction,
) -> PluginResult<()> {
    if steps.is_empty() || presence.len() != steps.len() {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    for (index, step) in steps.iter().enumerate() {
        step.admit()?;
        // **One seat, one step.** Two steps naming one slot would be two rows racing for one seat's
        // cache and recurrent state, and the host could not say which of the two rows is the
        // seat's; the batch is refused whole rather than answered for either.
        if steps
            .get(..index)
            .is_some_and(|earlier| earlier.iter().any(|seen| seen.slot == step.slot))
        {
            return Err(PluginRefusal::MalformedBuffer { function });
        }
    }
    Ok(())
}

/// **What a batched decode may answer, checked after the call.**
///
/// `rows_written` greater than the step count is a backend that has written past the window it was
/// given, and a count that does not equal the number of `1`s in the presence buffer means the host
/// cannot pair rows to steps — both are refusals rather than answers, because the alternative is
/// reading another request's logits back as this one's.
pub(crate) fn admit_batched_answer(
    rows: u64,
    steps: usize,
    presence: &[u8],
    function: GroupFunction,
) -> PluginResult<()> {
    if rows > steps as u64 {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    let mut present = 0_u64;
    for byte in presence {
        match byte {
            0 => {}
            1 => present = present.saturating_add(1),
            _ => return Err(PluginRefusal::MalformedBuffer { function }),
        }
    }
    if present != rows {
        return Err(PluginRefusal::MalformedBuffer { function });
    }
    Ok(())
}

impl WorkerTransport for InProcessAdapter {
    fn worker_owner_state(&self) -> WorkerOwnerState {
        if self.post_callback_fenced {
            return WorkerOwnerState::Terminal;
        }
        self.probe_owner
            .as_ref()
            .map_or(WorkerOwnerState::Clear, |owner| owner.state)
    }

    fn prepare_worker_exit(&mut self) -> PluginResult<WorkerOwnerState> {
        if self.post_callback_fenced {
            return Ok(WorkerOwnerState::Terminal);
        }
        let Some(mut owner) = self.probe_owner.take() else {
            return Ok(WorkerOwnerState::Clear);
        };
        if owner.state != WorkerOwnerState::RetryablePreflight {
            let state = owner.state;
            self.probe_owner = Some(owner);
            return Ok(state);
        }
        let Some(list) = owner.list.take() else {
            self.probe_owner = Some(owner);
            return Ok(self.worker_owner_state());
        };
        let list_repr = list.repr();
        match ffi::call(GroupFunction::FreeDeviceList, || {
            (owner.free)(owner.backend, list_repr)
        }) {
            Ok(()) => {
                if let Some(permit) = owner.permit.take()
                    && let Err(error) = permit.settle_clear()
                {
                    owner.state = WorkerOwnerState::Terminal;
                    self.probe_owner = Some(owner);
                    self.fence_post_callback();
                    return Err(error);
                }
                Ok(WorkerOwnerState::Clear)
            }
            Err(error) => {
                owner.list = Some(list);
                owner.state = WorkerOwnerState::FreeEnteredUncertain;
                self.probe_owner = Some(owner);
                self.fence_post_callback();
                Err(error)
            }
        }
    }
}

#[cfg(test)]
mod probe_tests {
    use super::{BackendAdapter, InProcessAdapter, WorkerOwnerState, WorkerTransport};
    use crate::plugin::api::{DeviceEntryRepr, DeviceListRepr, PluginTables};
    use crate::plugin::conformance::ConformanceWorld;
    use crate::plugin::error::{ActiveResource, PluginRefusal};
    use crate::plugin::ffi;
    use crate::plugin::fixture;
    use crate::plugin::groups::{DrainingAdmission, GroupFunction};
    use crate::plugin::lifecycle::{LifecycleHandle, LifecyclePhase};
    use crate::plugin::repr::{BackendHandle, DeviceHandle, MutSliceRepr, SliceRepr};
    use crate::plugin::status::Status;
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

    static PROBE_CALLS: AtomicUsize = AtomicUsize::new(0);
    static FREE_CALLS: AtomicUsize = AtomicUsize::new(0);
    static DESCRIPTOR_CALLS: AtomicUsize = AtomicUsize::new(0);
    static DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
    static SET_PHASE_CALLS: AtomicUsize = AtomicUsize::new(0);
    static LAST_FREE_POINTER: AtomicUsize = AtomicUsize::new(0);
    static LAST_FREE_LENGTH: AtomicUsize = AtomicUsize::new(0);
    static PROBE_MODE: AtomicUsize = AtomicUsize::new(PROBE_STATIC);
    static FREE_MODE: AtomicUsize = AtomicUsize::new(FREE_OK);
    static OWNED_LIST: AtomicUsize = AtomicUsize::new(0);
    static POISONED_ENTRIES: AtomicUsize = AtomicUsize::new(0);
    static SET_PHASE_STATUS: AtomicU32 = AtomicU32::new(0);
    static APPLIED_PHASE: AtomicU32 = AtomicU32::new(NO_PHASE);
    static PROBE_STATUS: AtomicU32 = AtomicU32::new(0);

    const PROBE_STATIC: usize = 0;
    const PROBE_INVALID: usize = 1;
    const PROBE_OVERSIZED: usize = 2;
    const PROBE_PANIC: usize = 3;
    const PROBE_OWNED: usize = 4;
    /// Writes the static list, then answers `PANIC`.
    const PROBE_WRITTEN_PANIC: usize = 5;
    /// Writes the static list, then answers a status this build does not define.
    const PROBE_WRITTEN_UNDEFINED: usize = 6;
    /// Writes nothing and answers `PROBE_STATUS`, `OK` included.
    const PROBE_UNWRITTEN_STATUS: usize = 7;
    /// Writes the static list, then answers `PROBE_STATUS`.
    const PROBE_WRITTEN_STATUS: usize = 8;
    const FREE_OK: usize = 0;
    const FREE_POISON: usize = 1;
    const FREE_REFUSE: usize = 2;
    const NO_PHASE: u32 = u32::MAX;
    /// A status this build does not define.
    const UNDEFINED_STATUS: Status = Status(0x7fff);

    static VALID_ENTRIES: [DeviceEntryRepr; 1] = [DeviceEntryRepr {
        physical_device: 7,
        adapter_instance: 1,
        adapter_path_kind: [
            b't', b'e', b's', b't', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0,
        ],
        adapter_path_kind_len: 4,
        adapter_path_version: 1,
    }];

    static INVALID_ENTRIES: [DeviceEntryRepr; 1] = [DeviceEntryRepr {
        physical_device: 0,
        adapter_instance: 1,
        adapter_path_kind: [
            b't', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0,
        ],
        adapter_path_kind_len: 1,
        adapter_path_version: 1,
    }];

    /// What a plugin may leave in list memory it has taken back. Every field fails validation.
    const POISON_ENTRY: DeviceEntryRepr = DeviceEntryRepr {
        physical_device: 0,
        adapter_instance: 0,
        adapter_path_kind: [0xff; 32],
        adapter_path_kind_len: 0,
        adapter_path_version: 0,
    };

    fn reset_witnesses() {
        PROBE_CALLS.store(0, Ordering::SeqCst);
        FREE_CALLS.store(0, Ordering::SeqCst);
        DESCRIPTOR_CALLS.store(0, Ordering::SeqCst);
        DESTROY_CALLS.store(0, Ordering::SeqCst);
        SET_PHASE_CALLS.store(0, Ordering::SeqCst);
        LAST_FREE_POINTER.store(0, Ordering::SeqCst);
        LAST_FREE_LENGTH.store(0, Ordering::SeqCst);
        PROBE_MODE.store(PROBE_STATIC, Ordering::SeqCst);
        FREE_MODE.store(FREE_OK, Ordering::SeqCst);
        OWNED_LIST.store(0, Ordering::SeqCst);
        POISONED_ENTRIES.store(0, Ordering::SeqCst);
        SET_PHASE_STATUS.store(Status::OK.0, Ordering::SeqCst);
        APPLIED_PHASE.store(NO_PHASE, Ordering::SeqCst);
        PROBE_STATUS.store(Status::OK.0, Ordering::SeqCst);
    }

    extern "C" fn probe_callback(_backend: BackendHandle, out: *mut DeviceListRepr) -> Status {
        PROBE_CALLS.fetch_add(1, Ordering::SeqCst);
        let devices = match PROBE_MODE.load(Ordering::SeqCst) {
            PROBE_PANIC => return Status::PANIC,
            PROBE_UNWRITTEN_STATUS => return Status(PROBE_STATUS.load(Ordering::SeqCst)),
            PROBE_INVALID => SliceRepr {
                ptr: INVALID_ENTRIES.as_ptr(),
                len: INVALID_ENTRIES.len(),
            },
            PROBE_OVERSIZED => SliceRepr {
                ptr: std::ptr::NonNull::<DeviceEntryRepr>::dangling().as_ptr(),
                len: super::MAX_PROBE_ENTRIES + 1,
            },
            // A list the plugin owns and may overwrite once it is given back. Leaked on purpose:
            // the test plugin never reclaims it, so the memory stays valid to inspect.
            PROBE_OWNED => {
                let owned: &'static mut [DeviceEntryRepr; 1] = Box::leak(Box::new(VALID_ENTRIES));
                let pointer = owned.as_mut_ptr();
                OWNED_LIST.store(pointer as usize, Ordering::SeqCst);
                SliceRepr {
                    ptr: pointer.cast_const(),
                    len: VALID_ENTRIES.len(),
                }
            }
            _ => SliceRepr {
                ptr: VALID_ENTRIES.as_ptr(),
                len: VALID_ENTRIES.len(),
            },
        };
        match ffi::write_out_within_call(GroupFunction::Probe, out, DeviceListRepr { devices }) {
            Ok(()) => match PROBE_MODE.load(Ordering::SeqCst) {
                PROBE_WRITTEN_PANIC => Status::PANIC,
                PROBE_WRITTEN_UNDEFINED => UNDEFINED_STATUS,
                PROBE_WRITTEN_STATUS => Status(PROBE_STATUS.load(Ordering::SeqCst)),
                _ => Status::OK,
            },
            Err(_) => Status::INVALID,
        }
    }

    extern "C" fn free_callback(_backend: BackendHandle, list: DeviceListRepr) -> Status {
        FREE_CALLS.fetch_add(1, Ordering::SeqCst);
        LAST_FREE_POINTER.store(list.devices.ptr as usize, Ordering::SeqCst);
        LAST_FREE_LENGTH.store(list.devices.len, Ordering::SeqCst);
        match FREE_MODE.load(Ordering::SeqCst) {
            FREE_REFUSE => Status::INVALID,
            // Only the list this plugin owns is overwritten; a static list is read-only memory.
            FREE_POISON if list.devices.ptr as usize == OWNED_LIST.load(Ordering::SeqCst) => {
                let poison = [POISON_ENTRY; 1];
                let target = MutSliceRepr {
                    ptr: list.devices.ptr.cast_mut(),
                    len: list.devices.len,
                };
                match ffi::write_slice_within_call(GroupFunction::FreeDeviceList, target, &poison) {
                    Ok(()) => {
                        POISONED_ENTRIES.fetch_add(poison.len(), Ordering::SeqCst);
                        Status::OK
                    }
                    Err(_) => Status::INVALID,
                }
            }
            _ => Status::OK,
        }
    }

    extern "C" fn descriptor_callback(_device: DeviceHandle, out: *mut DeviceEntryRepr) -> Status {
        DESCRIPTOR_CALLS.fetch_add(1, Ordering::SeqCst);
        match ffi::write_out_within_call(
            GroupFunction::GetDescriptor,
            out,
            *VALID_ENTRIES.first().expect("one descriptor is defined"),
        ) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    }

    extern "C" fn destroy_callback(_backend: BackendHandle) -> Status {
        DESTROY_CALLS.fetch_add(1, Ordering::SeqCst);
        Status::OK
    }

    /// Applies the phase unless it answers a defined refusal, then answers the configured status.
    ///
    /// A panic, a lost device or an undefined status after the phase moved is exactly the answer the
    /// host cannot read as either "moved" or "did not move".
    extern "C" fn set_phase_callback(_backend: BackendHandle, phase: u32) -> Status {
        SET_PHASE_CALLS.fetch_add(1, Ordering::SeqCst);
        let status = Status(SET_PHASE_STATUS.load(Ordering::SeqCst));
        if status != Status::INVALID {
            APPLIED_PHASE.store(phase, Ordering::SeqCst);
        }
        status
    }

    fn callback_tables() -> PluginTables {
        reset_witnesses();
        fixture::configure(fixture::Behaviour::conforming());
        let mut tables = fixture::conforming_tables();
        tables.core.probe = Some(probe_callback);
        tables.core.free_device_list = Some(free_callback);
        tables.core.get_descriptor = Some(descriptor_callback);
        tables.core.destroy = Some(destroy_callback);
        tables.core.set_lifecycle_phase = Some(set_phase_callback);
        tables
    }

    fn adapter_with_callbacks() -> (InProcessAdapter, BackendHandle) {
        let tables = callback_tables();
        let world = ConformanceWorld::fixed();
        let mut adapter = InProcessAdapter::new(tables, 1).expect("tables are admitted");
        let backend = adapter
            .create(world.create_info(1))
            .expect("backend is created");
        (adapter, backend)
    }

    /// A registered adapter and a separate alias of its registration's lifecycle.
    fn registered_adapter_with_callbacks() -> (InProcessAdapter, BackendHandle, LifecycleHandle) {
        let tables = callback_tables();
        let world = ConformanceWorld::fixed();
        let lifecycle = LifecycleHandle::active();
        let mut adapter = InProcessAdapter::registered(tables, 1, lifecycle.clone())
            .expect("tables are admitted");
        let backend = adapter
            .create(world.create_info(1))
            .expect("backend is created");
        (adapter, backend, lifecycle)
    }

    fn retained_owner_state(adapter: &InProcessAdapter) -> Option<WorkerOwnerState> {
        adapter.probe_owner.as_ref().map(|owner| owner.state)
    }

    /// The exact list pointer and length the retained probe owner would free.
    fn retained_list(adapter: &InProcessAdapter) -> Option<(usize, usize)> {
        adapter
            .probe_owner
            .as_ref()
            .and_then(|owner| owner.list)
            .map(|list| (list.pointer, list.length))
    }

    fn uncertain_phase_refusal(status: Status) -> PluginRefusal {
        if status == Status::PANIC {
            PluginRefusal::PluginPanicked {
                function: GroupFunction::SetLifecyclePhase,
            }
        } else if status == Status::DEVICE_LOST {
            // A defined status, but the plugin's own report that the device is gone: the host
            // cannot read it as "the phase did not move" any more than a panic.
            PluginRefusal::PluginRefused {
                function: GroupFunction::SetLifecyclePhase,
                status,
            }
        } else {
            PluginRefusal::UnknownStatus { raw: status.0 }
        }
    }

    fn callback_holds_probe_owner(count: usize) -> PluginRefusal {
        PluginRefusal::UnloadWithActiveResources {
            held: ActiveResource::Callback,
            count,
        }
    }

    #[test]
    fn probe_copies_before_exact_matching_free() {
        let _fixture_lock = fixture::behaviour_lock();
        let (mut adapter, backend) = adapter_with_callbacks();
        PROBE_MODE.store(PROBE_OWNED, Ordering::SeqCst);
        FREE_MODE.store(FREE_POISON, Ordering::SeqCst);

        let entries = adapter.probe(backend).expect("probe succeeds");

        // The free callback overwrote every entry with values that fail validation before it
        // returned, so a copy made after the free could neither validate nor match the original.
        assert_eq!(POISONED_ENTRIES.load(Ordering::SeqCst), VALID_ENTRIES.len());
        assert_eq!(entries.len(), VALID_ENTRIES.len());
        let entry = entries.first().expect("one entry is returned");
        let expected = VALID_ENTRIES.first().expect("one entry is defined");
        assert_eq!(entry.physical_device, expected.physical_device);
        assert_eq!(entry.adapter_instance, expected.adapter_instance);
        assert_eq!(entry.adapter_path_kind, expected.adapter_path_kind);
        assert_eq!(entry.adapter_path_kind_len, expected.adapter_path_kind_len);
        assert_eq!(entry.adapter_path_version, expected.adapter_path_version);
        assert_eq!(PROBE_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(FREE_CALLS.load(Ordering::SeqCst), 1);
        assert_ne!(OWNED_LIST.load(Ordering::SeqCst), 0);
        assert_eq!(
            LAST_FREE_POINTER.load(Ordering::SeqCst),
            OWNED_LIST.load(Ordering::SeqCst)
        );
        assert_eq!(LAST_FREE_LENGTH.load(Ordering::SeqCst), VALID_ENTRIES.len());
        assert!(!adapter.terminally_fenced());
        assert_eq!(adapter.worker_owner_state(), WorkerOwnerState::Clear);
    }

    #[test]
    fn malformed_and_oversized_probe_lists_are_freed_without_dereference() {
        let _fixture_lock = fixture::behaviour_lock();
        for mode in [PROBE_INVALID, PROBE_OVERSIZED] {
            let (mut adapter, backend) = adapter_with_callbacks();
            PROBE_MODE.store(mode, Ordering::SeqCst);

            assert!(matches!(
                adapter.probe(backend),
                Err(PluginRefusal::MalformedBuffer {
                    function: GroupFunction::Probe
                })
            ));
            assert_eq!(PROBE_CALLS.load(Ordering::SeqCst), 1);
            assert_eq!(FREE_CALLS.load(Ordering::SeqCst), 1);
            if mode == PROBE_OVERSIZED {
                assert_eq!(
                    LAST_FREE_LENGTH.load(Ordering::SeqCst),
                    super::MAX_PROBE_ENTRIES + 1
                );
            }
        }
    }

    #[test]
    fn entered_probe_failure_is_retained_and_never_retried() {
        let _fixture_lock = fixture::behaviour_lock();
        let (mut adapter, backend) = adapter_with_callbacks();
        PROBE_MODE.store(PROBE_PANIC, Ordering::SeqCst);

        assert!(matches!(
            adapter.probe(backend),
            Err(PluginRefusal::PluginPanicked { .. })
        ));
        assert!(matches!(
            adapter.probe(backend),
            Err(PluginRefusal::WorkerLost { incarnation: 1 })
        ));
        assert_eq!(PROBE_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(FREE_CALLS.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn registered_probe_settles_its_owner_count_only_through_exact_free() {
        let _fixture_lock = fixture::behaviour_lock();
        let (mut adapter, backend, lifecycle) = registered_adapter_with_callbacks();

        adapter
            .probe(backend)
            .expect("probe is served while active");
        lifecycle.begin_draining().expect("draining is allowed");
        adapter
            .probe(backend)
            .expect("probe is served while draining");
        assert_eq!(PROBE_CALLS.load(Ordering::SeqCst), 2);
        assert_eq!(FREE_CALLS.load(Ordering::SeqCst), 2);
        assert_eq!(retained_owner_state(&adapter), None);

        // Both acquisitions reserved a count on the shared lifecycle. Only the settlement after
        // each definite free gives it back, and the alias can then finish the lifecycle.
        lifecycle
            .quiesce()
            .expect("both exact frees settled their probe owners");
        lifecycle.release_devices().expect("devices released");
        lifecycle.detach().expect("backend detached");
        assert!(lifecycle.may_unload().expect("lifecycle is readable"));
    }

    #[test]
    fn registered_entered_probe_failure_keeps_its_owner_count() {
        let _fixture_lock = fixture::behaviour_lock();
        let (mut adapter, backend, lifecycle) = registered_adapter_with_callbacks();
        PROBE_MODE.store(PROBE_PANIC, Ordering::SeqCst);

        assert_eq!(
            adapter.probe(backend).map(|entries| entries.len()),
            Err(PluginRefusal::PluginPanicked {
                function: GroupFunction::Probe
            })
        );
        assert!(adapter.terminally_fenced());
        assert_eq!(
            retained_owner_state(&adapter),
            Some(WorkerOwnerState::UnknownAcquisition)
        );
        assert_eq!(
            adapter.prepare_worker_exit(),
            Ok(WorkerOwnerState::Terminal)
        );

        lifecycle.begin_draining().expect("draining is allowed");
        assert_eq!(lifecycle.quiesce(), Err(callback_holds_probe_owner(1)));
        assert_eq!(lifecycle.phase(), Ok(LifecyclePhase::Draining));
        assert!(!lifecycle.may_unload().expect("lifecycle is readable"));
        assert_eq!(PROBE_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(FREE_CALLS.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn registered_probe_that_writes_a_list_then_fails_keeps_its_owner_and_list() {
        let _fixture_lock = fixture::behaviour_lock();
        for (mode, refusal) in [
            (
                PROBE_WRITTEN_PANIC,
                PluginRefusal::PluginPanicked {
                    function: GroupFunction::Probe,
                },
            ),
            (
                PROBE_WRITTEN_UNDEFINED,
                PluginRefusal::UnknownStatus {
                    raw: UNDEFINED_STATUS.0,
                },
            ),
        ] {
            let (mut adapter, backend, lifecycle) = registered_adapter_with_callbacks();
            PROBE_MODE.store(mode, Ordering::SeqCst);

            // The plugin wrote a list and then gave an answer that says nothing about whether it
            // still owns that list, so the list is neither copied, freed nor forgotten.
            assert_eq!(
                adapter.probe(backend).map(|entries| entries.len()),
                Err(refusal)
            );
            assert!(adapter.terminally_fenced());
            assert_eq!(
                retained_owner_state(&adapter),
                Some(WorkerOwnerState::UnknownAcquisition)
            );
            let written = Some((VALID_ENTRIES.as_ptr() as usize, VALID_ENTRIES.len()));
            assert_eq!(retained_list(&adapter), written);

            // Neither exit preparation nor another probe enters a callback.
            assert_eq!(
                adapter.prepare_worker_exit(),
                Ok(WorkerOwnerState::Terminal)
            );
            assert_eq!(
                adapter.probe(backend).map(|entries| entries.len()),
                Err(PluginRefusal::WorkerLost { incarnation: 1 })
            );
            assert_eq!(PROBE_CALLS.load(Ordering::SeqCst), 1);
            assert_eq!(FREE_CALLS.load(Ordering::SeqCst), 0);
            assert_eq!(
                retained_owner_state(&adapter),
                Some(WorkerOwnerState::UnknownAcquisition)
            );
            assert_eq!(retained_list(&adapter), written);

            // The unknown acquisition still holds its count on the registration's lifecycle, so
            // no alias can finish the lifecycle past it.
            lifecycle.begin_draining().expect("draining is allowed");
            assert_eq!(lifecycle.quiesce(), Err(callback_holds_probe_owner(1)));
            assert_eq!(
                lifecycle.release_devices(),
                Err(callback_holds_probe_owner(1))
            );
            assert_eq!(lifecycle.detach(), Err(callback_holds_probe_owner(1)));
            assert_eq!(lifecycle.phase(), Ok(LifecyclePhase::Draining));
            assert!(!lifecycle.may_unload().expect("lifecycle is readable"));
            assert_eq!(FREE_CALLS.load(Ordering::SeqCst), 0);
        }
    }

    #[test]
    fn registered_probe_without_a_readable_list_keeps_an_unknown_owner_and_never_frees() {
        let _fixture_lock = fixture::behaviour_lock();
        let written = Some((VALID_ENTRIES.as_ptr() as usize, VALID_ENTRIES.len()));
        let refused = |status| PluginRefusal::PluginRefused {
            function: GroupFunction::Probe,
            status,
        };
        for (mode, status, refusal, list) in [
            // `OK` with the witness still in place: nothing says what the plugin holds, and the
            // witness is a dangling `usize::MAX` descriptor that must be neither read nor freed.
            (
                PROBE_UNWRITTEN_STATUS,
                Status::OK,
                PluginRefusal::MissingOutput {
                    function: GroupFunction::Probe,
                },
                None,
            ),
            // A defined refusal is still the answer of an entered callback.
            (
                PROBE_UNWRITTEN_STATUS,
                Status::BUSY,
                refused(Status::BUSY),
                None,
            ),
            (
                PROBE_UNWRITTEN_STATUS,
                Status::INVALID,
                refused(Status::INVALID),
                None,
            ),
            (
                PROBE_UNWRITTEN_STATUS,
                Status::DEVICE_LOST,
                refused(Status::DEVICE_LOST),
                None,
            ),
            (
                PROBE_WRITTEN_STATUS,
                Status::BUSY,
                refused(Status::BUSY),
                written,
            ),
            (
                PROBE_WRITTEN_STATUS,
                Status::INVALID,
                refused(Status::INVALID),
                written,
            ),
        ] {
            let (mut adapter, backend, lifecycle) = registered_adapter_with_callbacks();
            PROBE_MODE.store(mode, Ordering::SeqCst);
            PROBE_STATUS.store(status.0, Ordering::SeqCst);
            let case = format!("probe mode {mode} answering {status}");

            assert_eq!(
                adapter.probe(backend).map(|entries| entries.len()),
                Err(refusal),
                "{case}"
            );
            assert!(adapter.terminally_fenced(), "{case}");
            assert_eq!(
                adapter.worker_owner_state(),
                WorkerOwnerState::Terminal,
                "{case}"
            );
            assert_eq!(
                retained_owner_state(&adapter),
                Some(WorkerOwnerState::UnknownAcquisition),
                "{case}"
            );
            assert_eq!(retained_list(&adapter), list, "{case}");

            // No exit preparation, probe or destroy enters a callback, and nothing is freed.
            assert_eq!(
                adapter.prepare_worker_exit(),
                Ok(WorkerOwnerState::Terminal),
                "{case}"
            );
            assert_eq!(
                adapter.probe(backend).map(|entries| entries.len()),
                Err(PluginRefusal::WorkerLost { incarnation: 1 }),
                "{case}"
            );
            assert_eq!(
                adapter.destroy(backend),
                Err(PluginRefusal::PluginRefused {
                    function: GroupFunction::Destroy,
                    status: Status::BUSY,
                }),
                "{case}"
            );
            assert_eq!(PROBE_CALLS.load(Ordering::SeqCst), 1, "{case}");
            assert_eq!(FREE_CALLS.load(Ordering::SeqCst), 0, "{case}");
            assert_eq!(LAST_FREE_POINTER.load(Ordering::SeqCst), 0, "{case}");
            assert_eq!(DESTROY_CALLS.load(Ordering::SeqCst), 0, "{case}");
            assert_eq!(retained_list(&adapter), list, "{case}");

            // The reserved count is retained, so no alias can finish the lifecycle past it.
            lifecycle.begin_draining().expect("draining is allowed");
            assert_eq!(
                lifecycle.quiesce(),
                Err(callback_holds_probe_owner(1)),
                "{case}"
            );
            assert_eq!(lifecycle.phase(), Ok(LifecyclePhase::Draining), "{case}");
            assert!(
                !lifecycle.may_unload().expect("lifecycle is readable"),
                "{case}"
            );
        }
    }

    #[test]
    fn unknown_same_generation_backend_is_refused_before_the_probe_callback() {
        let _fixture_lock = fixture::behaviour_lock();
        let (mut adapter, backend, lifecycle) = registered_adapter_with_callbacks();
        let unknown = BackendHandle::new(backend.0.raw + 999, backend.generation());

        assert_eq!(
            adapter.probe(unknown).map(|entries| entries.len()),
            Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::Probe
            })
        );
        assert_eq!(PROBE_CALLS.load(Ordering::SeqCst), 0);
        assert_eq!(FREE_CALLS.load(Ordering::SeqCst), 0);
        assert!(!adapter.terminally_fenced());
        assert_eq!(retained_owner_state(&adapter), None);

        // Nothing was reserved: the known backend still probes and the lifecycle can finish.
        assert_eq!(
            adapter.probe(backend).map(|entries| entries.len()),
            Ok(VALID_ENTRIES.len())
        );
        assert_eq!(PROBE_CALLS.load(Ordering::SeqCst), 1);
        lifecycle.begin_draining().expect("draining is allowed");
        lifecycle.quiesce().expect("no probe owner is held");
    }

    #[test]
    fn entered_free_failure_withholds_entries_and_retains_the_owner() {
        let _fixture_lock = fixture::behaviour_lock();
        let (mut adapter, backend, lifecycle) = registered_adapter_with_callbacks();
        FREE_MODE.store(FREE_REFUSE, Ordering::SeqCst);

        // A defined status from an entered free still does not prove the list was not taken back.
        assert_eq!(
            adapter.probe(backend).map(|entries| entries.len()),
            Err(PluginRefusal::PluginRefused {
                function: GroupFunction::FreeDeviceList,
                status: Status::INVALID,
            })
        );
        assert!(adapter.terminally_fenced());
        assert_eq!(
            retained_owner_state(&adapter),
            Some(WorkerOwnerState::FreeEnteredUncertain)
        );
        assert_eq!(
            adapter
                .probe_owner
                .as_ref()
                .and_then(|owner| owner.list)
                .map(|list| (list.pointer, list.length)),
            Some((VALID_ENTRIES.as_ptr() as usize, VALID_ENTRIES.len()))
        );

        // Neither exit preparation nor another probe retries the entered free.
        assert_eq!(
            adapter.prepare_worker_exit(),
            Ok(WorkerOwnerState::Terminal)
        );
        assert_eq!(
            adapter.probe(backend).map(|entries| entries.len()),
            Err(PluginRefusal::WorkerLost { incarnation: 1 })
        );
        assert_eq!(PROBE_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(FREE_CALLS.load(Ordering::SeqCst), 1);

        lifecycle.begin_draining().expect("draining is allowed");
        assert_eq!(lifecycle.quiesce(), Err(callback_holds_probe_owner(1)));
    }

    #[test]
    fn destroy_is_refused_before_its_callback_while_a_probe_owner_is_retained() {
        let _fixture_lock = fixture::behaviour_lock();
        for (probe_mode, free_mode, retained) in [
            (PROBE_PANIC, FREE_OK, WorkerOwnerState::UnknownAcquisition),
            (
                PROBE_STATIC,
                FREE_REFUSE,
                WorkerOwnerState::FreeEnteredUncertain,
            ),
        ] {
            let (mut adapter, backend) = adapter_with_callbacks();
            PROBE_MODE.store(probe_mode, Ordering::SeqCst);
            FREE_MODE.store(free_mode, Ordering::SeqCst);
            assert!(adapter.probe(backend).is_err());
            assert_eq!(retained_owner_state(&adapter), Some(retained));

            // Destroy is a drain call, so the fence alone does not refuse it.
            assert_eq!(
                adapter.destroy(backend),
                Err(PluginRefusal::PluginRefused {
                    function: GroupFunction::Destroy,
                    status: Status::BUSY,
                })
            );
            assert_eq!(DESTROY_CALLS.load(Ordering::SeqCst), 0);
            assert_eq!(retained_owner_state(&adapter), Some(retained));
        }
    }

    #[test]
    fn descriptor_requires_membership_before_callback_and_validates_known_device() {
        let _fixture_lock = fixture::behaviour_lock();
        let (mut adapter, backend) = adapter_with_callbacks();
        let unknown = DeviceHandle::new(999, 1);
        assert!(matches!(
            adapter.descriptor(unknown),
            Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::GetDescriptor
            })
        ));
        assert_eq!(DESCRIPTOR_CALLS.load(Ordering::SeqCst), 0);

        let world = ConformanceWorld::fixed();
        let device = adapter
            .open_device(backend, world.physical_device, world.security)
            .expect("device is opened");
        let descriptor = adapter.descriptor(device).expect("descriptor succeeds");
        let expected = VALID_ENTRIES.first().expect("one descriptor is defined");
        assert_eq!(descriptor.physical_device, expected.physical_device);
        assert_eq!(descriptor.adapter_instance, expected.adapter_instance);
        assert_eq!(descriptor.adapter_path_kind, expected.adapter_path_kind);
        assert_eq!(
            descriptor.adapter_path_kind_len,
            expected.adapter_path_kind_len
        );
        assert_eq!(
            descriptor.adapter_path_version,
            expected.adapter_path_version
        );
        assert_eq!(DESCRIPTOR_CALLS.load(Ordering::SeqCst), 1);
    }

    /// Probes once in `phase` and checks the adapter's answer against the drain rule, written out
    /// here rather than read back from [`LifecyclePhase::admits`].
    fn assert_probe_admission(
        adapter: &mut InProcessAdapter,
        backend: BackendHandle,
        phase: LifecyclePhase,
    ) {
        let probes = PROBE_CALLS.load(Ordering::SeqCst);
        let frees = FREE_CALLS.load(Ordering::SeqCst);
        let answer = adapter.probe(backend).map(|entries| entries.len());
        if matches!(phase, LifecyclePhase::Active | LifecyclePhase::Draining) {
            assert_eq!(answer, Ok(VALID_ENTRIES.len()), "probe in {phase}");
            assert_eq!(PROBE_CALLS.load(Ordering::SeqCst), probes + 1);
            assert_eq!(FREE_CALLS.load(Ordering::SeqCst), frees + 1);
        } else {
            assert_eq!(
                answer,
                Err(PluginRefusal::NotAcceptingWork { phase }),
                "probe in {phase}"
            );
            assert_eq!(PROBE_CALLS.load(Ordering::SeqCst), probes);
            assert_eq!(FREE_CALLS.load(Ordering::SeqCst), frees);
        }
    }

    #[test]
    fn probe_is_a_drain_operation_in_every_lifecycle_phase() {
        let _fixture_lock = fixture::behaviour_lock();
        assert_eq!(
            GroupFunction::Probe.draining_admission(),
            DrainingAdmission::Drain
        );
        let phases = [
            LifecyclePhase::Active,
            LifecyclePhase::Draining,
            LifecyclePhase::Quiesced,
            LifecyclePhase::Released,
            LifecyclePhase::Detached,
        ];

        // Worker-side adapter: the local mirror moves only through the plugin's phase callback.
        let (mut adapter, backend) = adapter_with_callbacks();
        for phase in phases {
            if phase != LifecyclePhase::Active {
                adapter
                    .set_lifecycle_phase(backend, phase)
                    .expect("phase advances");
            }
            assert_probe_admission(&mut adapter, backend, phase);
        }

        // Registered adapter: an alias of the registration's lifecycle moves the phase.
        let (mut adapter, backend, lifecycle) = registered_adapter_with_callbacks();
        for phase in phases {
            match phase {
                LifecyclePhase::Active => Ok(()),
                LifecyclePhase::Draining => lifecycle.begin_draining(),
                LifecyclePhase::Quiesced => lifecycle.quiesce(),
                LifecyclePhase::Released => lifecycle.release_devices(),
                LifecyclePhase::Detached => lifecycle.detach(),
            }
            .expect("phase advances");
            assert_probe_admission(&mut adapter, backend, phase);
        }
    }

    #[test]
    fn uncertain_lifecycle_phase_answer_fences_both_hosting_variants() {
        let _fixture_lock = fixture::behaviour_lock();
        let world = ConformanceWorld::fixed();
        for status in [Status::PANIC, Status::DEVICE_LOST, UNDEFINED_STATUS] {
            // Worker-side adapter: the callback applied Draining, then answered unreadably.
            let (mut adapter, backend) = adapter_with_callbacks();
            SET_PHASE_STATUS.store(status.0, Ordering::SeqCst);
            assert_eq!(
                adapter.set_lifecycle_phase(backend, LifecyclePhase::Draining),
                Err(uncertain_phase_refusal(status))
            );
            assert_eq!(
                APPLIED_PHASE.load(Ordering::SeqCst),
                LifecyclePhase::Draining.as_repr()
            );
            assert!(adapter.terminally_fenced());
            assert_eq!(adapter.worker_owner_state(), WorkerOwnerState::Terminal);

            // The backend is explicitly lost: no later step is guessed from the stale mirror, and
            // no call reaches the plugin.
            SET_PHASE_STATUS.store(Status::OK.0, Ordering::SeqCst);
            for phase in [LifecyclePhase::Draining, LifecyclePhase::Quiesced] {
                assert_eq!(
                    adapter.set_lifecycle_phase(backend, phase),
                    Err(PluginRefusal::WorkerLost { incarnation: 1 })
                );
            }
            assert_eq!(
                adapter.create(world.create_info(1)),
                Err(PluginRefusal::WorkerLost { incarnation: 1 })
            );
            assert_eq!(SET_PHASE_CALLS.load(Ordering::SeqCst), 1);

            // Registered adapter: the registration owns the phase, and the adapter is still lost.
            let (mut adapter, backend, lifecycle) = registered_adapter_with_callbacks();
            SET_PHASE_STATUS.store(status.0, Ordering::SeqCst);
            assert_eq!(
                adapter.set_lifecycle_phase(backend, LifecyclePhase::Draining),
                Err(uncertain_phase_refusal(status))
            );
            assert!(adapter.terminally_fenced());
            assert_eq!(lifecycle.phase(), Ok(LifecyclePhase::Active));
            SET_PHASE_STATUS.store(Status::OK.0, Ordering::SeqCst);
            assert_eq!(
                adapter.set_lifecycle_phase(backend, LifecyclePhase::Draining),
                Err(PluginRefusal::WorkerLost { incarnation: 1 })
            );
            assert_eq!(
                adapter.create(world.create_info(1)),
                Err(PluginRefusal::WorkerLost { incarnation: 1 })
            );
            assert_eq!(SET_PHASE_CALLS.load(Ordering::SeqCst), 1);
        }
    }

    #[test]
    fn definite_lifecycle_phase_refusal_keeps_the_mirror_and_stays_unfenced() {
        let _fixture_lock = fixture::behaviour_lock();
        let (mut adapter, backend) = adapter_with_callbacks();
        SET_PHASE_STATUS.store(Status::INVALID.0, Ordering::SeqCst);
        let refused = Err(PluginRefusal::PluginRefused {
            function: GroupFunction::SetLifecyclePhase,
            status: Status::INVALID,
        });

        assert_eq!(
            adapter.set_lifecycle_phase(backend, LifecyclePhase::Draining),
            refused
        );
        assert_eq!(APPLIED_PHASE.load(Ordering::SeqCst), NO_PHASE);
        assert!(!adapter.terminally_fenced());
        assert_eq!(adapter.worker_owner_state(), WorkerOwnerState::Clear);

        // The mirror is still Active: Quiesced is out of order and refused before the callback.
        assert_eq!(
            adapter.set_lifecycle_phase(backend, LifecyclePhase::Quiesced),
            Err(PluginRefusal::LifecycleOutOfOrder {
                from: LifecyclePhase::Active,
                to: LifecyclePhase::Quiesced,
            })
        );
        assert_eq!(SET_PHASE_CALLS.load(Ordering::SeqCst), 1);

        // The same step is still available once the plugin accepts it.
        SET_PHASE_STATUS.store(Status::OK.0, Ordering::SeqCst);
        adapter
            .set_lifecycle_phase(backend, LifecyclePhase::Draining)
            .expect("draining after a definite refusal");
        adapter
            .set_lifecycle_phase(backend, LifecyclePhase::Quiesced)
            .expect("the mirror followed the accepted step");
        assert!(!adapter.terminally_fenced());

        let (mut adapter, backend, lifecycle) = registered_adapter_with_callbacks();
        SET_PHASE_STATUS.store(Status::INVALID.0, Ordering::SeqCst);
        assert_eq!(
            adapter.set_lifecycle_phase(backend, LifecyclePhase::Draining),
            refused
        );
        assert!(!adapter.terminally_fenced());
        assert_eq!(lifecycle.phase(), Ok(LifecyclePhase::Active));
    }
}

/// The actual operation attempted in the original startup observation frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootstrapOperation {
    Sysinfo,
    AddressSpace,
    Data,
    Stack,
    /// Darwin: `sysctlbyname("hw.memsize")` (accepted ADR-0035 amendment of 2026-10-05).
    PhysicalMemory,
    /// Darwin: `sysctlbyname("hw.pagesize")`.
    PageSize,
    /// Darwin: `sysctlbyname("vm.page_free_count")`.
    FreePages,
}

/// How many observations one frame makes on this target: four on Linux (`sysinfo` and three
/// `prlimit64`), six on Darwin (three `sysctlbyname`, three `getrlimit`).
const BOOTSTRAP_OBSERVATIONS: u8 = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
    6
} else {
    4
};

/// A non-owning interruption; its actual raw result and first cause remain in the frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootstrapInterrupted;

/// The first typed cause retained before any later observation can enter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootstrapCause {
    UnsupportedPlatform,
    IncompleteEntry,
    Kernel {
        operation: BootstrapOperation,
        raw: i64,
    },
    UnexpectedReply {
        operation: BootstrapOperation,
        raw: i64,
    },
    ZeroMemoryUnit,
    MemoryUnitOverflow,
}

/// Distinct process-limit domains; an unlimited limit is not physical memory authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootstrapLimit {
    Finite(u64),
    Unlimited,
}

/// A descriptive projection of the same original output, never an allowance constructor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootstrapLimitReading {
    pub current: BootstrapLimit,
    pub maximum: BootstrapLimit,
}

/// Original initialized storage prepared before the command's work/catch boundary.
/// All helpers remain allocation-free; the inline marker requires no ThreadId or TLS setup.
///
/// ```compile_fail
/// use tenta_device::plugin::hosting::BootstrapObservation;
/// fn require_send<T: Send>() {}
/// require_send::<BootstrapObservation>();
/// ```
pub struct BootstrapObservation {
    sysinfo: ffi::BootstrapSysinfo,
    darwin: ffi::BootstrapDarwin,
    limits: [ffi::BootstrapRlimit; 3],
    raw_results: [i64; 6],
    entered: u8,
    completed: u8,
    first_cause: Option<BootstrapCause>,
    supported: bool,
    /// The fixture's wrong-width reading (ADR-0035 Darwin amendment acceptance): `hw.memsize` read
    /// into a slot twice its width, so the kernel answers a length the slot is not.
    #[cfg(all(feature = "fixture", target_os = "macos", target_arch = "aarch64"))]
    wrong_width: bool,
    command_affinity: std::marker::PhantomData<*mut ()>,
}

impl BootstrapObservation {
    pub const fn prepare() -> Self {
        Self {
            sysinfo: ffi::BootstrapSysinfo::initialized(),
            darwin: ffi::BootstrapDarwin::initialized(),
            limits: [
                ffi::BootstrapRlimit::initialized(),
                ffi::BootstrapRlimit::initialized(),
                ffi::BootstrapRlimit::initialized(),
            ],
            raw_results: [0; 6],
            entered: 0,
            completed: 0,
            first_cause: None,
            #[cfg(all(feature = "fixture", target_os = "macos", target_arch = "aarch64"))]
            wrong_width: false,
            supported: cfg!(any(
                all(
                    target_os = "windows",
                    target_arch = "x86_64",
                    target_pointer_width = "64",
                    target_endian = "little"
                ),
                all(
                    target_os = "linux",
                    any(target_arch = "x86_64", target_arch = "aarch64"),
                    target_pointer_width = "64",
                    target_endian = "little"
                ),
                all(target_os = "macos", target_arch = "aarch64")
            )),
            command_affinity: std::marker::PhantomData,
        }
    }

    pub fn observe(&mut self) -> Result<(), BootstrapInterrupted> {
        self.observe_original(false, false)
    }

    fn refuse(&mut self, cause: BootstrapCause) -> Result<(), BootstrapInterrupted> {
        if self.first_cause.is_none() {
            self.first_cause = Some(cause);
        }
        Err(BootstrapInterrupted)
    }

    fn observe_original(
        &mut self,
        invalid_limit: bool,
        unwind_after_first: bool,
    ) -> Result<(), BootstrapInterrupted> {
        if self.first_cause.is_some() {
            return Err(BootstrapInterrupted);
        }
        if !self.supported {
            return self.refuse(BootstrapCause::UnsupportedPlatform);
        }
        if self.entered != self.completed {
            return self.refuse(BootstrapCause::IncompleteEntry);
        }
        while self.completed < BOOTSTRAP_OBSERVATIONS {
            let ordinal = self.completed;
            self.entered = ordinal + 1;
            let (operation, raw) = self.enter(ordinal, invalid_limit);
            if let Some(slot) = self.raw_results.get_mut(usize::from(ordinal)) {
                *slot = raw;
            }
            if raw < 0 {
                return self.refuse(BootstrapCause::Kernel { operation, raw });
            }
            if raw != 0 {
                return self.refuse(BootstrapCause::UnexpectedReply { operation, raw });
            }
            #[cfg(feature = "fixture")]
            #[expect(
                clippy::panic,
                reason = "The fixture-only closed seam retains an actual panic payload in the original outer owner"
            )]
            if unwind_after_first && ordinal == 0 {
                std::panic::panic_any(0x4253_4f53_u64);
            }
            #[cfg(not(feature = "fixture"))]
            let _ = unwind_after_first;
            if let Some(cause) = self.unit_refusal(ordinal) {
                return self.refuse(cause);
            }
            self.completed = ordinal + 1;
        }
        Ok(())
    }

    /// One observation of this target, entered into its own original slot: the operation it was
    /// and the raw reply, deposited before anything reads it.
    #[cfg(any(
        all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64"),
            target_pointer_width = "64",
            target_endian = "little"
        ),
        all(
            target_os = "windows",
            target_arch = "x86_64",
            target_pointer_width = "64",
            target_endian = "little"
        )
    ))]
    fn enter(&mut self, ordinal: u8, invalid_limit: bool) -> (BootstrapOperation, i64) {
        match ordinal {
            0 => (
                BootstrapOperation::Sysinfo,
                ffi::observe_bootstrap_sysinfo(&mut self.sysinfo),
            ),
            1..=3 => {
                let operation = match ordinal {
                    1 => BootstrapOperation::AddressSpace,
                    2 => BootstrapOperation::Data,
                    _ => BootstrapOperation::Stack,
                };
                let raw = match self.limits.get_mut(usize::from(ordinal - 1)) {
                    Some(slot) => {
                        ffi::observe_bootstrap_rlimit(slot, ordinal, invalid_limit && ordinal == 1)
                    }
                    None => -22,
                };
                (operation, raw)
            }
            _ => (BootstrapOperation::Stack, -22),
        }
    }

    /// One observation of this target (accepted ADR-0035 amendment of 2026-10-05): ordinals 0–2
    /// are `sysctlbyname` reads, 3–5 `getrlimit`.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn enter(&mut self, ordinal: u8, invalid_limit: bool) -> (BootstrapOperation, i64) {
        match ordinal {
            0..=2 => {
                let operation = match ordinal {
                    0 => BootstrapOperation::PhysicalMemory,
                    1 => BootstrapOperation::PageSize,
                    _ => BootstrapOperation::FreePages,
                };
                #[cfg(feature = "fixture")]
                if self.wrong_width && ordinal == 0 {
                    return (operation, ffi::observe_bootstrap_darwin_wrong_width());
                }
                (
                    operation,
                    ffi::observe_bootstrap_darwin(&mut self.darwin, ordinal),
                )
            }
            3..=5 => {
                let operation = match ordinal {
                    3 => BootstrapOperation::AddressSpace,
                    4 => BootstrapOperation::Data,
                    _ => BootstrapOperation::Stack,
                };
                let raw = match self.limits.get_mut(usize::from(ordinal - 3)) {
                    Some(slot) => ffi::observe_bootstrap_darwin_rlimit(
                        slot,
                        ordinal,
                        invalid_limit && ordinal == 3,
                    ),
                    None => -22,
                };
                (operation, raw)
            }
            _ => (BootstrapOperation::Stack, -22),
        }
    }

    /// Unreachable: `supported` is false on every other target, so `observe_original` refuses
    /// before entering.
    #[cfg(not(any(
        all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64"),
            target_pointer_width = "64",
            target_endian = "little"
        ),
        all(
            target_os = "windows",
            target_arch = "x86_64",
            target_pointer_width = "64",
            target_endian = "little"
        ),
        all(target_os = "macos", target_arch = "aarch64")
    )))]
    fn enter(&mut self, _ordinal: u8, _invalid_limit: bool) -> (BootstrapOperation, i64) {
        (BootstrapOperation::Sysinfo, -22)
    }

    /// The unit check after a successful memory observation: a zero unit, or a total or free
    /// figure that overflows in bytes.
    fn unit_refusal(&self, ordinal: u8) -> Option<BootstrapCause> {
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            match ordinal {
                1 if self.darwin.pagesize == 0 => Some(BootstrapCause::ZeroMemoryUnit),
                2 if u64::from(self.darwin.free_pages)
                    .checked_mul(self.darwin.pagesize)
                    .is_none() =>
                {
                    Some(BootstrapCause::MemoryUnitOverflow)
                }
                _ => None,
            }
        } else if ordinal == 0 {
            if self.sysinfo.mem_unit == 0 {
                return Some(BootstrapCause::ZeroMemoryUnit);
            }
            let unit = u64::from(self.sysinfo.mem_unit);
            if self.sysinfo.totalram.checked_mul(unit).is_none()
                || self.sysinfo.freeram.checked_mul(unit).is_none()
            {
                return Some(BootstrapCause::MemoryUnitOverflow);
            }
            None
        } else {
            None
        }
    }

    pub fn cause(&self) -> Option<&BootstrapCause> {
        self.first_cause.as_ref()
    }

    pub fn progress(&self) -> (u8, u8) {
        (self.entered, self.completed)
    }

    /// The raw reply of every observation this target makes: four on Linux, six on Darwin.
    pub fn raw_results(&self) -> &[i64] {
        self.raw_results
            .get(..usize::from(BOOTSTRAP_OBSERVATIONS))
            .unwrap_or(&[])
    }

    /// Rejected extraction returns the whole same original frame.
    #[expect(
        clippy::result_large_err,
        reason = "Rejected extraction retains the whole original inline observation owner without a new allocation"
    )]
    pub fn into_ready(self) -> Result<BootstrapObservationReady, Self> {
        if self.first_cause.is_none()
            && self.completed == BOOTSTRAP_OBSERVATIONS
            && self.entered == BOOTSTRAP_OBSERVATIONS
        {
            Ok(BootstrapObservationReady { original: self })
        } else {
            Err(self)
        }
    }

    #[cfg(feature = "fixture")]
    pub fn observe_invalid_resource_control(&mut self) -> Result<(), BootstrapInterrupted> {
        self.observe_original(true, false)
    }

    /// The Darwin wrong-width control: the first reading answers a length its slot is not.
    #[cfg(all(feature = "fixture", target_os = "macos", target_arch = "aarch64"))]
    pub fn observe_wrong_width_control(&mut self) -> Result<(), BootstrapInterrupted> {
        self.wrong_width = true;
        self.observe_original(false, false)
    }

    /// The Darwin layout control: `struct rlimit`, the `sysctl` slot widths and the resources.
    #[cfg(all(feature = "fixture", target_os = "macos", target_arch = "aarch64"))]
    pub fn darwin_layout_control() -> [usize; 10] {
        ffi::bootstrap_darwin_layout_control()
    }

    #[cfg(feature = "fixture")]
    pub fn observe_closed_unwind_control(&mut self) -> Result<(), BootstrapInterrupted> {
        self.observe_original(false, true)
    }

    #[cfg(feature = "fixture")]
    pub fn unsupported_control() -> Self {
        let mut original = Self::prepare();
        original.supported = false;
        original
    }
}

/// One raw limit as this target's kernel encodes it: its own `RLIM_INFINITY` is unlimited (all ones
/// on Linux, `i64::MAX` on Darwin) and every other value is finite.
pub(crate) fn decode_bootstrap_limit(value: u64) -> BootstrapLimit {
    if value == ffi::BOOTSTRAP_RLIM_INFINITY {
        BootstrapLimit::Unlimited
    } else {
        BootstrapLimit::Finite(value)
    }
}

/// Healthy readings retain the entire actual original observation storage.
pub struct BootstrapObservationReady {
    original: BootstrapObservation,
}

impl BootstrapObservationReady {
    pub fn original(&self) -> &BootstrapObservation {
        &self.original
    }

    pub fn total_physical_bytes(&self) -> u64 {
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            return self.original.darwin.memsize;
        }
        self.original.sysinfo.totalram * u64::from(self.original.sysinfo.mem_unit)
    }

    /// Immediate free is not MemAvailable or reclaimable credit. On Darwin it is the kernel's
    /// free-page queue, `vm.page_free_count` pages of `hw.pagesize` bytes.
    pub fn immediate_free_bytes(&self) -> u64 {
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            return u64::from(self.original.darwin.free_pages) * self.original.darwin.pagesize;
        }
        self.original.sysinfo.freeram * u64::from(self.original.sysinfo.mem_unit)
    }

    /// Darwin's `hw.pagesize`; zero elsewhere (Linux reports its unit through `sysinfo`).
    pub fn page_bytes(&self) -> u64 {
        self.original.darwin.pagesize
    }

    fn limit(slot: &ffi::BootstrapRlimit) -> BootstrapLimitReading {
        let decode = decode_bootstrap_limit;
        BootstrapLimitReading {
            current: decode(slot.current),
            maximum: decode(slot.maximum),
        }
    }

    pub fn address_space_limit(&self) -> BootstrapLimitReading {
        Self::limit(&self.original.limits[0])
    }

    pub fn data_limit(&self) -> BootstrapLimitReading {
        Self::limit(&self.original.limits[1])
    }

    pub fn stack_limit(&self) -> BootstrapLimitReading {
        Self::limit(&self.original.limits[2])
    }
}

#[cfg(feature = "fixture")]
impl BootstrapObservation {
    pub fn native_layout_control() -> [usize; 22] {
        ffi::bootstrap_layout_control()
    }

    pub fn slot_addresses_control(&self) -> [usize; 4] {
        ffi::bootstrap_slot_addresses(&self.sysinfo, &self.limits)
    }
}

#[cfg(test)]
mod original_begin_reply_tests {
    use super::{SourceModelBeginCompletion, SourceModelBeginReply};
    use crate::plugin::error::PluginRefusal;
    use crate::plugin::groups::GroupFunction;
    use crate::plugin::repr::{ModelLoadHandle, ModelLoadWorkspacePairRepr, WorkspaceHandle};
    use crate::plugin::status::Status;
    use std::cell::Cell;

    #[test]
    fn partial_refused_begin_keeps_original_pair_status_and_inert_retry() {
        let entered = Cell::new(0);
        let mut original = None;
        let load = ModelLoadHandle::new(71, 9);
        let result = SourceModelBeginReply::capture(&mut original, |output| {
            entered.set(entered.get() + 1);
            output.load = load;
            Status::INVALID
        });
        assert!(matches!(
            result,
            Err(PluginRefusal::PluginRefused {
                function: GroupFunction::BeginModelLoad,
                status: Status::INVALID,
            })
        ));
        let reply = original
            .as_ref()
            .expect("the actual retained callback destination");
        let address = std::ptr::from_ref(reply);
        assert_eq!(reply.output.load, load);
        assert_eq!(reply.output.workspace, WorkspaceHandle::NULL);
        assert!(matches!(
            reply.completion,
            SourceModelBeginCompletion::Returned(Status::INVALID)
        ));
        let retry = SourceModelBeginReply::capture(&mut original, |_| {
            entered.set(entered.get() + 1);
            Status::OK
        });
        assert!(matches!(
            retry,
            Err(PluginRefusal::PluginRefused {
                function: GroupFunction::BeginModelLoad,
                status: Status::BUSY,
            })
        ));
        assert_eq!(entered.get(), 1);
        let retained = original.as_ref().expect("the first reply remains original");
        assert_eq!(std::ptr::from_ref(retained), address);
        assert_eq!(retained.output.load, load);
    }

    #[test]
    fn unwound_begin_keeps_original_partial_pair_and_same_panic_owner() {
        let mut original = None;
        let cause = Box::new([19_u8; 17]);
        let cause_address = std::ptr::from_ref(cause.as_ref());
        let workspace = WorkspaceHandle::new(73, 9);
        let result = SourceModelBeginReply::capture(&mut original, |output| {
            output.workspace = workspace;
            std::panic::panic_any(cause)
        });
        assert!(matches!(
            result,
            Err(PluginRefusal::PluginPanicked {
                function: GroupFunction::BeginModelLoad,
            })
        ));
        let reply = original
            .as_ref()
            .expect("the whole unwound callback observation");
        assert_eq!(reply.output.load, ModelLoadHandle::NULL);
        assert_eq!(reply.output.workspace, workspace);
        let SourceModelBeginCompletion::Panic(raw) = &reply.completion else {
            panic!("the original unwind payload is retained");
        };
        let retained = raw
            .view()
            .downcast_ref::<Box<[u8; 17]>>()
            .expect("same typed raw cause");
        assert_eq!(std::ptr::from_ref(retained.as_ref()), cause_address);
        assert_eq!(**retained, [19_u8; 17]);
        assert!(reply.transport_panic.is_none());
    }

    #[test]
    fn complete_returned_begin_keeps_original_output_before_projection() {
        let mut original = None;
        let pair = ModelLoadWorkspacePairRepr {
            struct_size: std::mem::size_of::<ModelLoadWorkspacePairRepr>(),
            load: ModelLoadHandle::new(79, 9),
            workspace: WorkspaceHandle::new(83, 9),
        };
        SourceModelBeginReply::capture(&mut original, |output| {
            *output = pair;
            Status::OK
        })
        .expect("the original returned callback status");
        let reply = original
            .as_ref()
            .expect("retained before any model front is built");
        assert_eq!(reply.output, pair);
        assert!(matches!(
            reply.completion,
            SourceModelBeginCompletion::Returned(Status::OK)
        ));
    }
}

#[cfg(test)]
mod unknown_ticket_record_tests {
    use super::{TRANSFER_WINDOW_OUT_OF_ORDER, names_unknown_ticket};

    /// **A record ends a move only where it names that move's ticket unknown** (the review of d77914bca, its
    /// Medium: both sides matched the sentence's opening alone, so an earlier ticket's record, still the device's
    /// last, ended a LIVE ticket whose `INVALID` wrote none).
    ///
    /// **Mutation.** Match the opening alone: ticket 9 is ended by ticket 5's sentence.
    #[test]
    fn a_record_ends_a_move_only_where_it_names_its_ticket() {
        assert!(names_unknown_ticket("transfer-unknown-ticket: ticket=5", 5));
        assert!(names_unknown_ticket(
            "transfer-unknown-ticket: ticket=5 seat=2",
            5
        ));
        // an earlier ticket's sentence says nothing about this one
        assert!(!names_unknown_ticket(
            "transfer-unknown-ticket: ticket=5",
            9
        ));
        // a number that only begins with this ticket's digits is another ticket
        assert!(!names_unknown_ticket(
            "transfer-unknown-ticket: ticket=59",
            5
        ));
        assert!(!names_unknown_ticket(
            "transfer-unknown-ticket: ticket=5",
            59
        ));
        // no number, or another sentence
        assert!(!names_unknown_ticket("transfer-unknown-ticket:", 5));
        assert!(!names_unknown_ticket("transfer-unknown-ticket: ticket=", 0));
        assert!(!names_unknown_ticket(
            &format!("{TRANSFER_WINDOW_OUT_OF_ORDER} ticket=5 seat=1 offset=0"),
            5
        ));
        assert!(!names_unknown_ticket("", 0));
    }
}
