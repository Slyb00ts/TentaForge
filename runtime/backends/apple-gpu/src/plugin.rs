// =============================================================================
// File: plugin.rs
// Description: The `extern "C"` surface of the Apple GPU plugin: each function a guard, a pointer
//              check and a call into the executor. Nothing here decides anything.
// Example: let tables = plugin::tables();
// =============================================================================

//! The same three rules as the CPU backend's surface: **a panic does not cross** (every body runs
//! inside [`tenta_device::plugin::ffi::guard`]); **a pointer is checked before it is read**
//! (`crate::ffi` is the only place that dereferences one); **a refusal is a status and never
//! a default** (every arm maps an [`AppleRefusal`] through [`AppleRefusal::status`], which has no
//! arm producing `UNSUPPORTED`).
//!
//! `device_metrics` and `utilization` are null: chapter 34 lets a present telemetry group leave
//! them empty, and this backend publishes neither rather than a fabricated number.

use crate::executor::{self, CoreCompletionCallback, PlannedChunk};
use crate::ffi;
use crate::refusal::AppleRefusal;
use tenta_device::plugin::api::{
    BackendApi, BackendCreateInfo, BatchedPrefillApi, BindInfoRepr, CacheSharingApi,
    CapabilityBlobRepr, ComputePrecisionApi, DeviceEntryRepr, DeviceListRepr, ExecutableApi,
    ExecuteInfoRepr, ExecuteResultRepr, HealthRepr, MemoryApi, ModelArtifactLoadApi,
    ModelEncodeApi, ModelExecutionStateApi, ModelStepRowsApi, OpenedDeviceIdentityApi,
    OpenedDeviceIdentityReport, OptionalApiTable, PlacementCapabilitiesApi, PluginTables,
    PrefixTransferApi, PromptChunkRunApi, QueuesEventsApi, RecurrentSnapshotsApi,
    ServingSupportApi, SpeculativeVerifyApi, TelemetryHealthApi, WrongAnswerDeclarationRepr,
};
use tenta_device::plugin::ffi as core_ffi;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::hosting::ExecutionBuffers;
use tenta_device::plugin::lifecycle::LifecyclePhase;
use tenta_device::plugin::repr::{
    ArtifactRepr, BackendHandle, BackendSubmitIdentity, BatchedStepRepr, CommitVerifiedRepr,
    ContentHashRepr, DeviceHandle, EncodeInputRepr, EventHandle, ExecutableHandle,
    KvBlockBytesRepr, ModelArtifactLoadCapabilityRepr, ModelHandle, ModelLoadContextRepr,
    ModelLoadHandle, ModelLoadWorkspacePairRepr, ModelShapeRepr, ModelSnapshotRepr, MutSliceRepr,
    PlacementCapabilitiesRepr, PlacementLedgerRepr, PlacementReportRepr, PrefillChunkRepr,
    PrefixContextRepr, PrefixHoldingRepr, PrefixShareRepr, PrefixTransferRepr, ProfileRefRepr,
    QueueHandle, SeatCapacityRepr, SeatContextRepr, SeatReservationRepr, SecurityEnvelope,
    SliceRepr, SnapshotStoreRepr, SourceOperationContext, SourceParentEndpoint, VerifyRunRepr,
    WorkingSetRepr, WorkspaceCapacityRepr, WorkspaceHandle, WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;

use crate::reason::Refused;

/// Writes an answer, or says the out-parameter could not be written.
fn answer<T>(out: *mut T, value: T) -> Status {
    if ffi::write_out(out, value) {
        Status::OK
    } else {
        Status::INVALID
    }
}

/// Turns a result into the status it crosses as.
fn finish<T>(out: *mut T, result: Result<T, AppleRefusal>) -> Status {
    match result {
        Ok(value) => answer(out, value),
        Err(refusal) => refusal.refused(),
    }
}

/// Runs `body` only when its answer can be delivered: an out-parameter is checked before any
/// effect is published.
fn answering<T>(out: *mut T, body: impl FnOnce() -> Result<T, AppleRefusal>) -> Status {
    if !ffi::can_write(out) {
        return Status::INVALID;
    }
    finish(out, body())
}

/// Turns a result with no answer into the status it crosses as.
fn finish_unit(result: Result<(), AppleRefusal>) -> Status {
    match result {
        Ok(()) => Status::OK,
        Err(refusal) => refusal.refused(),
    }
}

/// Turns a graph word's result with no answer into the status it crosses as.
fn graph_unit(result: Result<(), crate::graph_host::MetalGraphError>) -> Status {
    match result {
        Ok(()) => Status::OK,
        Err(refusal) => refusal.refused(),
    }
}

// ---- core ---------------------------------------------------------------------------------------

extern "C" fn create(info: *const BackendCreateInfo, out: *mut BackendHandle) -> Status {
    guard(|| {
        let Some(info) = ffi::read_in(info) else {
            return Status::INVALID;
        };
        answering(out, || executor::backend().create(&info))
    })
}

extern "C" fn destroy(backend: BackendHandle) -> Status {
    guard_beside_a_round(|| finish_unit(executor::backend().destroy(backend)))
}

extern "C" fn probe(backend: BackendHandle, out: *mut DeviceListRepr) -> Status {
    guard(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let mut state = executor::backend();
        match state.probe(backend) {
            // The descriptor is over a buffer this plugin owns and does not change until
            // `destroy`, so it stays valid until `free_device_list`.
            Ok(devices) => answer(
                out,
                DeviceListRepr {
                    devices: SliceRepr::of(devices),
                },
            ),
            Err(refusal) => refusal.refused(),
        }
    })
}

extern "C" fn free_device_list(backend: BackendHandle, _list: DeviceListRepr) -> Status {
    guard(|| finish_unit(executor::backend().free_device_list(backend)))
}

extern "C" fn get_descriptor(device: DeviceHandle, out: *mut DeviceEntryRepr) -> Status {
    guard(|| answering(out, || executor::backend().descriptor(device)))
}

extern "C" fn get_capabilities(device: DeviceHandle, out: *mut CapabilityBlobRepr) -> Status {
    guard(|| answering(out, || executor::backend().capabilities(device)))
}

/// **Every word enters through here**: the word's device is not known until the executor resolves its handle
/// (`crate::reason`: a refusal is written to that device's record, group 39), then the shared guard. While a chained
/// round waits on the device for its side rows (ABI 79) the word is the ordinary `BUSY` before any effect
/// ([`executor::waits_behind_a_round`]); the words that run beside such a round enter through [`guard_beside_a_round`].
fn guard(body: impl FnOnce() -> Status) -> Status {
    crate::reason::begin_word();
    let status = core_ffi::guard(|| {
        if executor::waits_behind_a_round() {
            return Status::BUSY;
        }
        body()
    });
    crate::reason::end_word(status);
    status
}

/// [`guard`] for the words that run while a chained round waits for its side rows: the chained group's own
/// (`enqueue_step_greedy`, `collect_step_greedy`, `stage_side_rows_behind`), `poll_step`, which waits for nothing, and
/// the teardowns (`destroy`, `close_device`, `set_lifecycle_phase`, `unload_region`, `publish_rebind`,
/// `abort_rebind`), which let such a round go and drain every round before they free anything.
fn guard_beside_a_round(body: impl FnOnce() -> Status) -> Status {
    crate::reason::begin_word();
    let status = core_ffi::guard(body);
    crate::reason::end_word(status);
    status
}

/// [`guard`] for the two words that never touch a record, which also answer their refusals as a bare status:
/// `get_refusal_reason`, which the host calls to read a record (a refused read must not wipe what it was sent to
/// read), and `get_seat_supply`, which the acquire contract says writes no record and leaves the previous one.
fn guard_a_query(body: impl FnOnce() -> Status) -> Status {
    crate::reason::begin_word();
    core_ffi::guard(body)
}

extern "C" fn open_device(
    backend: BackendHandle,
    physical: u64,
    security: *const SecurityEnvelope,
    out: *mut DeviceHandle,
) -> Status {
    guard(|| {
        let Some(security) = ffi::read_in(security) else {
            return Status::INVALID;
        };
        // (a device that opens has refused nothing yet: the executor sets its own record to `NONE`)
        answering(out, || {
            executor::backend().open_device(backend, physical, security)
        })
    })
}

extern "C" fn close_device(device: DeviceHandle) -> Status {
    guard_beside_a_round(|| finish_unit(executor::backend().close_device(device)))
}

/// The phase crosses as a `u32`; a number this build does not define is `INVALID`.
extern "C" fn set_lifecycle_phase(backend: BackendHandle, phase: u32) -> Status {
    guard_beside_a_round(|| {
        let Some(phase) = LifecyclePhase::from_repr(phase) else {
            return Status::INVALID;
        };
        finish_unit(executor::backend().set_lifecycle_phase(backend, phase))
    })
}

// ---- memory -------------------------------------------------------------------------------------

extern "C" fn alloc(device: DeviceHandle, bytes: u64, out: *mut u64) -> Status {
    guard(|| answering(out, || executor::backend().alloc(device, bytes)))
}

extern "C" fn free(device: DeviceHandle, allocation: u64) -> Status {
    guard(|| finish_unit(executor::backend().free(device, allocation)))
}

extern "C" fn copy(
    device: DeviceHandle,
    from: u64,
    to: u64,
    bytes: u64,
    out: *mut EventHandle,
) -> Status {
    guard(|| answering(out, || executor::backend().copy(device, from, to, bytes)))
}

extern "C" fn residency(
    device: DeviceHandle,
    allocation: u64,
    _mode: u32,
    out: *mut EventHandle,
) -> Status {
    guard(|| answering(out, || executor::backend().residency(device, allocation)))
}

extern "C" fn import_external_memory(
    device: DeviceHandle,
    _external: u64,
    out: *mut u64,
) -> Status {
    guard(|| answering(out, || executor::backend().import_external_memory(device)))
}

/// Copies host bytes into a device buffer. The slice is read inside the call and nothing about
/// it is kept.
extern "C" fn copy_from_host(
    device: DeviceHandle,
    allocation: u64,
    offset: u64,
    source: SliceRepr<u8>,
    out: *mut EventHandle,
) -> Status {
    guard(|| {
        let Ok(bytes) = core_ffi::read_slice(GroupFunction::CopyFromHost, source) else {
            return Status::INVALID;
        };
        if bytes.is_empty() {
            return Status::INVALID;
        }
        answering(out, || {
            executor::backend().copy_from_host(device, allocation, offset, &bytes)
        })
    })
}

/// Copies bytes out of a device buffer into host memory the caller owns.
extern "C" fn copy_to_host(
    device: DeviceHandle,
    allocation: u64,
    offset: u64,
    destination: MutSliceRepr<u8>,
    out: *mut EventHandle,
) -> Status {
    guard(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        match ffi::with_out_slice(destination, |slot| {
            executor::backend().copy_to_host(device, allocation, offset, slot)
        }) {
            Some(result) => finish(out, result),
            None => Status::INVALID,
        }
    })
}

// ---- queues and events --------------------------------------------------------------------------

extern "C" fn create_queue(device: DeviceHandle, _kind: u32, out: *mut QueueHandle) -> Status {
    guard(|| answering(out, || executor::backend().create_queue(device)))
}

extern "C" fn destroy_queue(queue: QueueHandle) -> Status {
    guard(|| finish_unit(executor::backend().destroy_queue(queue)))
}

extern "C" fn submit(
    queue: QueueHandle,
    identity: *const BackendSubmitIdentity,
    out: *mut EventHandle,
) -> Status {
    guard(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(value) = ffi::read_in(identity) else {
            return Status::INVALID;
        };
        let Ok(leases) = core_ffi::read_slice(GroupFunction::Submit, value.state_read_lease_ids)
        else {
            return Status::INVALID;
        };
        let mut state = executor::backend();
        let result = state.submit(queue, &value, &leases);
        let pending = state.take_pending_delivery();
        drop(state);
        deliver(pending, identity);
        finish(out, result)
    })
}

extern "C" fn query_event(event: EventHandle, out: *mut u32) -> Status {
    guard(|| answering(out, || executor::backend().query_event(event)))
}

extern "C" fn wait_event(event: EventHandle, _timeout: u64) -> Status {
    guard(|| finish_unit(executor::backend().wait_event(event)))
}

extern "C" fn cancel_event(event: EventHandle) -> Status {
    guard(|| finish_unit(executor::backend().cancel_event(event)))
}

extern "C" fn register_callback(
    device: DeviceHandle,
    callback: CoreCompletionCallback,
    context: u64,
) -> Status {
    guard(|| finish_unit(executor::backend().register_callback(device, callback, context)))
}

extern "C" fn unregister_callback(device: DeviceHandle, _context: u64) -> Status {
    guard(|| {
        let mut state = executor::backend();
        if state.device_is_open(device).is_err() {
            return Status::INVALID;
        }
        state.unregister_callback();
        Status::OK
    })
}

/// Calls the core's callback outside this plugin's lock, and records what it answered.
fn deliver(pending: Option<(CoreCompletionCallback, u32)>, identity: *const BackendSubmitIdentity) {
    if let Some((callback, context)) = pending {
        let answered = callback(identity, context);
        executor::backend().record_callback_status(answered);
    }
}

// ---- telemetry and health -----------------------------------------------------------------------

extern "C" fn health(device: DeviceHandle, out: *mut HealthRepr) -> Status {
    guard(|| answering(out, || executor::backend().health(device)))
}

/// Says what this backend was told to do to its own answers: nothing, and it says so.
extern "C" fn wrong_answer_probes(
    device: DeviceHandle,
    _names: MutSliceRepr<u8>,
    out: *mut WrongAnswerDeclarationRepr,
) -> Status {
    guard(|| {
        answering(out, || {
            let (declared, probes) = executor::backend().wrong_answer_declaration(device)?;
            // No probe exists, so no name is ever written into `_names`.
            Ok(WrongAnswerDeclarationRepr {
                struct_size: std::mem::size_of::<WrongAnswerDeclarationRepr>(),
                declared: u32::from(declared),
                probe_count: probes.len() as u32,
                name_bytes: 0,
                required_name_bytes: 0,
            })
        })
    })
}

extern "C" fn subscribe_events(
    device: DeviceHandle,
    _callback: extern "C" fn(u32, u64) -> Status,
    _context: u64,
) -> Status {
    guard(|| finish_unit(executor::backend().subscribe_events(device)))
}

// ---- placement capabilities (ADR-0039, ABI 14 group 18) -----------------------------------------

extern "C" fn get_placement_capabilities(
    device: DeviceHandle,
    out: *mut PlacementCapabilitiesRepr,
) -> Status {
    guard(|| answering(out, || executor::backend().placement_capabilities(device)))
}

/// **ABI 19's cache-encoding row**: no pair until this plugin cuts a pool.
extern "C" fn get_cache_encodings(
    device: DeviceHandle,
    out: *mut tenta_device::plugin::repr::CacheEncodingRowRepr,
) -> Status {
    guard(|| answering(out, || executor::backend().cache_encodings(device)))
}

/// What one block of the Metal engine's pool costs for a shape in fp16/fp16 — every layer of a
/// dense shape, the attention layers of a recurrent one; every other pair refused
/// (`crate::placement::kv_block_bytes`).
extern "C" fn get_kv_block_bytes(
    device: DeviceHandle,
    shape: *const ModelShapeRepr,
    key_encoding: u32,
    value_encoding: u32,
    out: *mut KvBlockBytesRepr,
) -> Status {
    guard(|| {
        let Some(shape) = ffi::read_in(shape) else {
            return Status::INVALID;
        };
        answering(out, || {
            executor::backend().kv_block_bytes(device, &shape, key_encoding, value_encoding)
        })
    })
}

/// The working set of the Metal engine that runs a shape — dense or hybrid
/// (`crate::placement::working_set`).
extern "C" fn working_set_bytes(
    device: DeviceHandle,
    shape: *const ModelShapeRepr,
    seats: u64,
    positions: u64,
    chunk_tokens: u64,
    out: *mut WorkingSetRepr,
) -> Status {
    guard(|| {
        let Some(shape) = ffi::read_in(shape) else {
            return Status::INVALID;
        };
        answering(out, || {
            executor::backend().working_set_bytes(device, &shape, seats, positions, chunk_tokens)
        })
    })
}

// ---- model artifact load (ABI group 13) ---------------------------------------------------------

/// Reads one value a caller passed by pointer, or the status a pointer that cannot be read is.
fn read<T: Copy>(pointer: *const T) -> Result<T, Status> {
    ffi::read_in(pointer).ok_or(Status::INVALID)
}

extern "C" fn install_source_parent(
    device: DeviceHandle,
    endpoint: *const SourceParentEndpoint,
    context: *const SourceOperationContext,
) -> Status {
    guard(|| {
        let (endpoint, context) = match (read(endpoint), read(context)) {
            (Ok(endpoint), Ok(context)) => (endpoint, context),
            _ => return Status::INVALID,
        };
        finish_unit(executor::backend().install_source_parent(device, &endpoint, &context))
    })
}

extern "C" fn get_model_load_capability(
    device: DeviceHandle,
    profile: *const ProfileRefRepr,
    source_context: *const SourceOperationContext,
    out: *mut ModelArtifactLoadCapabilityRepr,
) -> Status {
    guard(|| {
        let (profile, source_context) = match (read(profile), read(source_context)) {
            (Ok(profile), Ok(context)) => (profile, context),
            _ => return Status::INVALID,
        };
        let backend = executor::backend();
        match backend.graph_capability(device, &profile) {
            Ok(Some(row)) => return answer(out, row),
            Ok(None) => {}
            Err(refusal) => return refusal.refused(),
        }
        answering(out, || {
            backend.get_model_load_capability(device, &profile, &source_context)
        })
    })
}

/// The manifest is read out of the caller's artifact for the duration of the call; the backend
/// keeps its decoded form, never the caller's bytes.
extern "C" fn begin_model_load(
    device: DeviceHandle,
    context: *const ModelLoadContextRepr,
    artifact: *const ArtifactRepr,
    snapshot: *const ModelSnapshotRepr,
    policy: *const WorkspacePolicyRepr,
    out: *mut ModelLoadWorkspacePairRepr,
) -> Status {
    guard(|| {
        let (Ok(context), Ok(artifact), Ok(snapshot), Ok(policy)) =
            (read(context), read(artifact), read(snapshot), read(policy))
        else {
            return Status::INVALID;
        };
        let Ok(manifest) = core_ffi::read_artifact_bytes(GroupFunction::BeginModelLoad, &artifact)
        else {
            return Status::INVALID;
        };
        if manifest.is_empty() {
            return Status::INVALID;
        }
        answering(out, || {
            executor::backend().begin_model_load(
                device,
                &context,
                manifest,
                artifact.hash,
                &snapshot,
                &policy,
            )
        })
    })
}

/// The chunk is borrowed for the duration of the call, bounded by the declared chunk ceiling
/// before it is read, and copied into the arena by the executor.
extern "C" fn write_model_chunk(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    component: u32,
    offset: u64,
    source: SliceRepr<u8>,
    chunk_hash: ContentHashRepr,
) -> Status {
    guard(|| {
        let Ok(context) = read(context) else {
            return Status::INVALID;
        };
        let ceiling =
            usize::try_from(ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES).unwrap_or(0);
        core_ffi::with_slice_bounded(GroupFunction::WriteModelChunk, source, ceiling, |bytes| {
            let mut backend = executor::backend();
            if backend.is_graph_load(load) {
                return Ok(graph_unit(backend.write_graph_chunk(
                    load,
                    &context,
                    component,
                    offset,
                    bytes,
                    &chunk_hash,
                )));
            }
            Ok(finish_unit(backend.write_model_chunk(
                load, &context, component, offset, bytes, chunk_hash,
            )))
        })
        .unwrap_or(Status::INVALID)
    })
}

extern "C" fn seal_model(
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    context: *const ModelLoadContextRepr,
    out: *mut ModelHandle,
) -> Status {
    guard(|| {
        let Ok(context) = read(context) else {
            return Status::INVALID;
        };
        let mut backend = executor::backend();
        if backend.is_graph_load(load) {
            if !ffi::can_write(out) {
                return Status::INVALID;
            }
            return match backend.seal_graph(load, workspace, &context) {
                Ok(model) => answer(out, model),
                Err(refusal) => refusal.refused(),
            };
        }
        answering(out, || backend.seal_model(load, workspace, &context))
    })
}

// ---- weight streaming (ADR-0040, group 19) ------------------------------------------------------

/// What a window of `slots` staging slots costs for a manifest (`crate::tiers::streaming_window`).
/// The window is the manifest's; the shape names a whole-input encoder, which has none.
extern "C" fn streaming_window_bytes(
    device: DeviceHandle,
    shape: *const ModelShapeRepr,
    manifest: *const ArtifactRepr,
    slots: u64,
    out: *mut tenta_device::plugin::repr::StreamingWindowRepr,
) -> Status {
    guard(|| {
        let (Ok(shape), Ok(artifact)) = (read(shape), read(manifest)) else {
            return Status::INVALID;
        };
        // an encoder's engine streams nothing, and only the shape names an encoder
        if let Err(refusal) = crate::tiers::refuse_streaming_an_encoder(&shape) {
            return refusal.refused();
        }
        let Ok(bytes) =
            core_ffi::read_artifact_bytes(GroupFunction::StreamingWindowBytes, &artifact)
        else {
            return Status::INVALID;
        };
        if bytes.is_empty() {
            return Status::INVALID;
        }
        answering(out, || {
            executor::backend().streaming_window_bytes(device, bytes, artifact.hash, slots)
        })
    })
}

/// A load's tiers, set before its first write (`crate::executor::AppleBackend::set_weight_tiers`).
extern "C" fn set_weight_tiers(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    tiers: *const tenta_device::plugin::repr::WeightTiersRepr,
) -> Status {
    guard(|| {
        let (Ok(context), Ok(tiers)) = (read(context), read(tiers)) else {
            return Status::INVALID;
        };
        finish_unit(executor::backend().set_weight_tiers(load, &context, &tiers))
    })
}

/// A load's disk directory, set before its first write (`crate::executor::AppleBackend::set_disk_directory`).
extern "C" fn set_disk_directory(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    directory: *const tenta_device::plugin::repr::DiskDirectoryRepr,
) -> Status {
    guard(|| {
        let (Ok(context), Ok(directory)) = (read(context), read(directory)) else {
            return Status::INVALID;
        };
        if directory.admit().is_err() {
            return Status::INVALID;
        }
        finish_unit(executor::backend().set_disk_directory(load, &context, &directory))
    })
}

/// The bytes of a sealed model's weights the disk streams, by the seat that names it.
extern "C" fn get_weights_on_disk(
    seat: *const tenta_device::plugin::repr::SeatContextRepr,
    out: *mut tenta_device::plugin::repr::WeightsOnDiskRepr,
) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        answering(out, || executor::backend().get_weights_on_disk(&seat))
    })
}

// ---- compute precision (ADR-0050, ABI 22 group 24) ------------------------------------------------

/// The rows this backend computes, written into the caller's destination, and their count.
extern "C" fn get_precision_capabilities(
    device: DeviceHandle,
    rows: MutSliceRepr<tenta_device::plugin::repr::PrecisionCapabilityRepr>,
    written: *mut u64,
) -> Status {
    guard(|| {
        if !ffi::can_write(written) {
            return Status::INVALID;
        }
        let answered = match executor::backend().get_precision_capabilities(device) {
            Ok(answered) => answered,
            Err(refusal) => return refusal.refused(),
        };
        ffi::with_out_values(rows, |into| {
            let Some(destination) = into.get_mut(..answered.len()) else {
                return Status::INVALID;
            };
            destination.copy_from_slice(&answered);
            answer(written, answered.len() as u64)
        })
        .unwrap_or(Status::INVALID)
    })
}

/// A shape's working set under a plan; a required entry this backend does not compute is
/// `UNSUPPORTED`. The manifest and the resident metadata it is asked beside (ABI 57 and 58) are verified against their
/// addresses, the metadata against the manifest's section too, and read only where the plan asks of the manifest (the FP8
/// cache's schedule class) or the model's weights are not the manifest's arena: `device_weight_bytes` is a routed-stream
/// model's program arena (`crate::stream_program`), zero (the manifest's arena) for every other.
extern "C" fn plan_working_set_bytes(
    device: DeviceHandle,
    shape: *const ModelShapeRepr,
    manifest: *const ArtifactRepr,
    metadata: *const ArtifactRepr,
    seats: u64,
    positions: u64,
    plan: SliceRepr<tenta_device::plugin::repr::PrecisionRoleRepr>,
    out: *mut WorkingSetRepr,
) -> Status {
    guard(|| {
        let Some(shape) = ffi::read_in(shape) else {
            return Status::INVALID;
        };
        let Some(artifact) = ffi::read_in(manifest) else {
            return Status::INVALID;
        };
        let Some(resident) = ffi::read_in(metadata) else {
            return Status::INVALID;
        };
        let Ok(asked) = core_ffi::read_working_set_artifacts(
            GroupFunction::PlanWorkingSetBytes,
            &artifact,
            &resident,
        ) else {
            return Status::INVALID;
        };
        if let Some((manifest, Some((metadata, address)))) = &asked
            && tenta_execution_artifact::metadata_named_by(manifest, (metadata, address)).is_err()
        {
            return Status::INVALID;
        }
        let Ok(plan) = core_ffi::with_slice_bounded(
            GroupFunction::PlanWorkingSetBytes,
            plan,
            tenta_device::plugin::repr::PRECISION_PLAN_MAX_ROLES,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        if tenta_device::plugin::repr::admit_precision_plan(
            &plan,
            GroupFunction::PlanWorkingSetBytes,
        )
        .is_err()
            || !ffi::can_write(out)
        {
            return Status::INVALID;
        }
        match executor::backend().plan_working_set_bytes(
            device,
            &shape,
            seats,
            positions,
            &plan,
            // the manifest and the resident metadata it names: read only where the plan prices something from them
            match &asked {
                Some((manifest, Some((metadata, _)))) => Some((*manifest, *metadata)),
                _ => None,
            },
        ) {
            Ok(Ok(value)) => answer(out, value),
            // by name, as a load's plan is refused: on stderr and in the device's reason record
            Ok(Err(why)) => {
                eprintln!("tenta-backend-apple-gpu precision plan refused: {why}");
                crate::reason::note(
                    tenta_device::plugin::repr::RefusalReasonRepr::UNSUPPORTED_ENCODING,
                    &why,
                );
                Status::UNSUPPORTED
            }
            Err(refusal) => refusal.refused(),
        }
    })
}

/// A load's plan, admitted whole before the executor reads it, and the answer written into the
/// caller's destination of the plan's length. A required entry this backend does not compute is
/// `UNSUPPORTED`, with nothing changed.
extern "C" fn set_precision_plan(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    plan: SliceRepr<tenta_device::plugin::repr::PrecisionRoleRepr>,
    answer_to: MutSliceRepr<tenta_device::plugin::repr::PrecisionRoleRepr>,
    arena_out: *mut u64,
) -> Status {
    guard(|| {
        if !ffi::can_write(arena_out) {
            return Status::INVALID;
        }
        let Ok(context) = read(context) else {
            return Status::INVALID;
        };
        let Ok(plan) = core_ffi::with_slice_bounded(
            GroupFunction::SetPrecisionPlan,
            plan,
            tenta_device::plugin::repr::PRECISION_PLAN_MAX_ROLES,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        if tenta_device::plugin::repr::admit_precision_plan(&plan, GroupFunction::SetPrecisionPlan)
            .is_err()
            || answer_to.len != plan.len()
        {
            return Status::INVALID;
        }
        // The destination is checked before the plan is taken: a pointer the answer could not be
        // written through refuses the call with nothing stored.
        if ffi::with_out_values(answer_to, |_| ()).is_none() {
            return Status::INVALID;
        }
        // a graph load answers its arena a seat (ABI 69), which no plan of this backend changes; any other load none
        let mut backend = executor::backend();
        let resolved = if backend.is_graph_load(load) {
            match backend.set_graph_precision_plan(load, &context, &plan) {
                Ok(resolved) => resolved,
                Err(refusal) => return refusal.refused(),
            }
        } else {
            match backend.set_precision_plan(load, &context, &plan) {
                Ok(resolved) => resolved.map(|answered| (answered, 0)),
                Err(refusal) => return refusal.refused(),
            }
        };
        drop(backend);
        let (answered, arena) = match resolved {
            Ok(answered) => answered,
            Err(why) => {
                eprintln!("tenta-backend-apple-gpu precision plan refused: {why}");
                crate::reason::note(
                    tenta_device::plugin::repr::RefusalReasonRepr::UNSUPPORTED_ENCODING,
                    &why,
                );
                return Status::UNSUPPORTED;
            }
        };
        ffi::with_out_values(answer_to, |into| {
            if into.len() != answered.len() {
                return Status::INVALID;
            }
            into.copy_from_slice(&answered);
            if ffi::write_out(arena_out, arena) {
                Status::OK
            } else {
                Status::INVALID
            }
        })
        .unwrap_or(Status::INVALID)
    })
}

/// The effective plan of the seat's model, written into the caller's destination, and its count.
extern "C" fn get_precision_plan(
    seat: *const SeatContextRepr,
    out: MutSliceRepr<tenta_device::plugin::repr::PrecisionRoleRepr>,
    written: *mut u64,
) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        if !ffi::can_write(written) {
            return Status::INVALID;
        }
        let effective = match executor::backend().get_precision_plan(&seat) {
            Ok(effective) => effective,
            Err(refusal) => return refusal.refused(),
        };
        ffi::with_out_values(out, |into| {
            let Some(destination) = into.get_mut(..effective.len()) else {
                return Status::INVALID;
            };
            destination.copy_from_slice(&effective);
            answer(written, effective.len() as u64)
        })
        .unwrap_or(Status::INVALID)
    })
}

/// **The compute-precision group (ADR-0050, group 24)**: the cache pair and the prompt pass of a
/// load, and the native path for every other role.
#[must_use]
pub fn compute_precision_table() -> ComputePrecisionApi {
    ComputePrecisionApi {
        struct_size: std::mem::size_of::<ComputePrecisionApi>(),
        get_precision_capabilities: Some(get_precision_capabilities),
        plan_working_set_bytes: Some(plan_working_set_bytes),
        set_precision_plan: Some(set_precision_plan),
        get_precision_plan: Some(get_precision_plan),
    }
}

/// **The weight-streaming group (ADR-0040, group 19)**: present on a device with one memory, which
/// streams the top layers of a model past it from an unnamed spill file (`crate::tiers`).
#[must_use]
pub fn weight_streaming_table() -> tenta_device::plugin::api::WeightStreamingApi {
    tenta_device::plugin::api::WeightStreamingApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::WeightStreamingApi>(),
        streaming_window_bytes: Some(streaming_window_bytes),
        set_weight_tiers: Some(set_weight_tiers),
        get_weights_on_disk: Some(get_weights_on_disk),
        // ABI 47: `unit-tiers` is declared absent; nothing here places weights by unit (ADR-0068).
        plan_unit_tiers: None,
        set_unit_homes: None,
        get_unit_tiers: None,
    }
}

extern "C" fn abort_model_load(
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    context: *const ModelLoadContextRepr,
) -> Status {
    guard(|| {
        let Ok(context) = read(context) else {
            return Status::INVALID;
        };
        let mut backend = executor::backend();
        if backend.is_graph_load(load) {
            return graph_unit(backend.abort_graph(load, workspace, &context));
        }
        finish_unit(backend.abort_model_load(load, workspace, &context))
    })
}

extern "C" fn release_model(model: ModelHandle, context: *const ModelLoadContextRepr) -> Status {
    guard(|| {
        let Ok(context) = read(context) else {
            return Status::INVALID;
        };
        let mut backend = executor::backend();
        if backend.is_graph_model(model) {
            return graph_unit(backend.release_graph_model(model, &context));
        }
        finish_unit(backend.release_model(model, &context))
    })
}

extern "C" fn attach_workspace(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    policy: *const WorkspacePolicyRepr,
    out: *mut WorkspaceHandle,
) -> Status {
    guard(|| {
        let (Ok(context), Ok(policy)) = (read(context), read(policy)) else {
            return Status::INVALID;
        };
        answering(out, || {
            executor::backend().attach_workspace(model, &context, &policy)
        })
    })
}

/// Refused for every workspace: no engine is cut, so there is no seat, window or pool to count.
extern "C" fn get_workspace_capacity(
    workspace: WorkspaceHandle,
    context: *const ModelLoadContextRepr,
    out: *mut WorkspaceCapacityRepr,
) -> Status {
    guard(|| {
        let Ok(context) = read(context) else {
            return Status::INVALID;
        };
        answering(out, || {
            executor::backend().get_workspace_capacity(workspace, &context)
        })
    })
}

extern "C" fn release_workspace(
    workspace: WorkspaceHandle,
    context: *const ModelLoadContextRepr,
) -> Status {
    guard(|| {
        let Ok(context) = read(context) else {
            return Status::INVALID;
        };
        let mut backend = executor::backend();
        if backend.is_graph_workspace(workspace) {
            return graph_unit(backend.release_graph_workspace(workspace, &context));
        }
        finish_unit(backend.release_workspace(workspace, &context))
    })
}

// ---- executable (ABI group 4) -------------------------------------------------------------------

extern "C" fn compile_region(
    device: DeviceHandle,
    source: *const ArtifactRepr,
    out: *mut ExecutableHandle,
) -> Status {
    guard(|| {
        let Some(artifact) = ffi::read_in(source) else {
            return Status::INVALID;
        };
        answering(out, || {
            executor::backend().compile_region(device, &artifact)
        })
    })
}

extern "C" fn load_region(
    device: DeviceHandle,
    source: *const ArtifactRepr,
    out: *mut ExecutableHandle,
) -> Status {
    compile_region(device, source, out)
}

extern "C" fn unload_region(executable: ExecutableHandle) -> Status {
    guard_beside_a_round(|| finish_unit(executor::backend().unload_region(executable)))
}

extern "C" fn get_binding_schema(
    executable: ExecutableHandle,
    out: *mut ContentHashRepr,
) -> Status {
    guard(|| answering(out, || executor::backend().binding_schema(executable)))
}

extern "C" fn bind(executable: ExecutableHandle, info: *const BindInfoRepr) -> Status {
    guard(|| {
        let Some(info) = ffi::read_in(info) else {
            return Status::INVALID;
        };
        let Ok(allocations) = core_ffi::read_slice(GroupFunction::Bind, info.allocations) else {
            return Status::INVALID;
        };
        finish_unit(executor::backend().bind(executable, &info, &allocations))
    })
}

extern "C" fn prepare_rebind(
    executable: ExecutableHandle,
    info: *const BindInfoRepr,
    out: *mut ExecutableHandle,
) -> Status {
    guard(|| {
        let Some(info) = ffi::read_in(info) else {
            return Status::INVALID;
        };
        answering(out, || {
            executor::backend().prepare_rebind(executable, &info)
        })
    })
}

extern "C" fn publish_rebind(executable: ExecutableHandle, candidate: ExecutableHandle) -> Status {
    guard_beside_a_round(|| finish_unit(executor::backend().publish_rebind(executable, candidate)))
}

extern "C" fn abort_rebind(candidate: ExecutableHandle) -> Status {
    guard_beside_a_round(|| finish_unit(executor::backend().abort_rebind(candidate)))
}

extern "C" fn execute(
    executable: ExecutableHandle,
    info: *const ExecuteInfoRepr,
    out: *mut ExecuteResultRepr,
) -> Status {
    guard(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(info) = ffi::read_in(info) else {
            return Status::INVALID;
        };
        if info.struct_size != std::mem::size_of::<ExecuteInfoRepr>() {
            return Status::INVALID;
        }
        let (Ok(preconditions), Ok(contracts), Ok(inputs), Ok(outputs)) = (
            core_ffi::read_slice(GroupFunction::Execute, info.exact_preconditions),
            core_ffi::read_slice(GroupFunction::Execute, info.publication_contracts),
            core_ffi::read_slice(GroupFunction::Execute, info.inputs),
            core_ffi::read_slice(GroupFunction::Execute, info.outputs),
        ) else {
            return Status::INVALID;
        };
        let mut state = executor::backend();
        let result = state.execute(
            executable,
            &info.identity,
            &preconditions,
            &contracts,
            ExecutionBuffers::new(&inputs, &outputs),
        );
        let pending = state.take_pending_delivery();
        drop(state);
        let identity: *const BackendSubmitIdentity = &info.identity;
        deliver(pending, identity);
        finish(out, result)
    })
}

extern "C" fn invalidate_executable(executable: ExecutableHandle) -> Status {
    guard(|| finish_unit(executor::backend().invalidate(executable)))
}

// ---- the tables ---------------------------------------------------------------------------------

/// The core group, complete.
#[must_use]
pub fn core_table() -> BackendApi {
    BackendApi {
        struct_size: std::mem::size_of::<BackendApi>(),
        create: Some(create),
        destroy: Some(destroy),
        probe: Some(probe),
        free_device_list: Some(free_device_list),
        get_descriptor: Some(get_descriptor),
        get_capabilities: Some(get_capabilities),
        open_device: Some(open_device),
        close_device: Some(close_device),
        set_lifecycle_phase: Some(set_lifecycle_phase),
    }
}

/// The telemetry group: health, the event subscription and the wrong-answer declaration; the two
/// optional metrics are null.
#[must_use]
pub fn telemetry_table() -> TelemetryHealthApi {
    TelemetryHealthApi {
        struct_size: std::mem::size_of::<TelemetryHealthApi>(),
        device_metrics: None,
        utilization: None,
        health: Some(health),
        subscribe_events: Some(subscribe_events),
        wrong_answer_probes: Some(wrong_answer_probes),
    }
}

/// The memory group, complete.
#[must_use]
pub fn memory_table() -> MemoryApi {
    MemoryApi {
        struct_size: std::mem::size_of::<MemoryApi>(),
        alloc: Some(alloc),
        free: Some(free),
        copy: Some(copy),
        residency: Some(residency),
        import_external_memory: Some(import_external_memory),
        copy_from_host: Some(copy_from_host),
        copy_to_host: Some(copy_to_host),
    }
}

/// The queues and events group, complete: gated on `MemoryAndCopy` alone since ABI 5, which is
/// what lets a backend whose work completes inside its call offer it.
#[must_use]
pub fn queues_table() -> QueuesEventsApi {
    QueuesEventsApi {
        struct_size: std::mem::size_of::<QueuesEventsApi>(),
        create_queue: Some(create_queue),
        destroy_queue: Some(destroy_queue),
        submit: Some(submit),
        query_event: Some(query_event),
        wait_event: Some(wait_event),
        cancel_event: Some(cancel_event),
        register_callback: Some(register_callback),
        unregister_callback: Some(unregister_callback),
    }
}

/// The placement-capabilities group, complete: one tier of unified memory, and two sizing words
/// answered with a refusal because no model runs through this plugin yet.
#[must_use]
pub fn placement_capabilities_table() -> PlacementCapabilitiesApi {
    PlacementCapabilitiesApi {
        struct_size: std::mem::size_of::<PlacementCapabilitiesApi>(),
        get_placement_capabilities: Some(get_placement_capabilities),
        get_kv_block_bytes: Some(get_kv_block_bytes),
        working_set_bytes: Some(working_set_bytes),
        get_cache_encodings: Some(get_cache_encodings),
    }
}

/// The model artifact load group (13), complete: ten functions, none null.
#[must_use]
pub fn model_table() -> ModelArtifactLoadApi {
    ModelArtifactLoadApi {
        struct_size: std::mem::size_of::<ModelArtifactLoadApi>(),
        get_model_load_capability: Some(get_model_load_capability),
        begin_model_load: Some(begin_model_load),
        write_model_chunk: Some(write_model_chunk),
        seal_model: Some(seal_model),
        abort_model_load: Some(abort_model_load),
        release_model: Some(release_model),
        attach_workspace: Some(attach_workspace),
        get_workspace_capacity: Some(get_workspace_capacity),
        release_workspace: Some(release_workspace),
        install_source_parent: Some(install_source_parent),
    }
}

// ---- seats and serving support (ABI groups 15 and 16, TF-P02-077 slice S2) ---------------------

extern "C" fn bind_model(executable: ExecutableHandle, seat: *const SeatContextRepr) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        finish_unit(executor::backend().bind_model(executable, &seat))
    })
}

extern "C" fn reserve_seat(
    seat: *const SeatContextRepr,
    positions: u64,
    out: *mut SeatReservationRepr,
) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        answering(out, || executor::backend().reserve_seat(&seat, positions))
    })
}

extern "C" fn truncate_seat(seat: *const SeatContextRepr, positions: u64, out: *mut u64) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        answering(out, || executor::backend().truncate_seat(&seat, positions))
    })
}

extern "C" fn get_seat_capacity(
    seat: *const SeatContextRepr,
    capacity_out: *mut SeatCapacityRepr,
    placement_out: *mut PlacementReportRepr,
) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        // Both structures are written, or neither: they were read off one pool at one instant.
        if !ffi::can_write(capacity_out) || !ffi::can_write(placement_out) {
            return Status::INVALID;
        }
        let (capacity, placement) = match executor::backend().get_seat_capacity(&seat) {
            Ok(pair) => pair,
            Err(refusal) => return refusal.refused(),
        };
        if !ffi::write_out(placement_out, placement) {
            return Status::INVALID;
        }
        answer(capacity_out, capacity)
    })
}

/// One prefix word: the context read, the answer's out-parameter checked before the effect.
fn prefix_word<T>(
    prefix: *const PrefixContextRepr,
    out: *mut T,
    body: impl FnOnce(&PrefixContextRepr) -> Result<T, AppleRefusal>,
) -> Status {
    let Ok(prefix) = read(prefix) else {
        return Status::INVALID;
    };
    answering(out, || body(&prefix))
}

extern "C" fn park_prefix(prefix: *const PrefixContextRepr, out: *mut u32) -> Status {
    guard(|| {
        prefix_word(prefix, out, |prefix| {
            executor::backend().park_prefix(prefix)
        })
    })
}

extern "C" fn unpark_prefix(prefix: *const PrefixContextRepr, out: *mut u64) -> Status {
    guard(|| {
        prefix_word(prefix, out, |prefix| {
            executor::backend().unpark_prefix(prefix)
        })
    })
}

extern "C" fn drop_parked_prefix(prefix: *const PrefixContextRepr, out: *mut u32) -> Status {
    guard(|| {
        prefix_word(prefix, out, |prefix| {
            executor::backend().drop_parked_prefix(prefix)
        })
    })
}

extern "C" fn read_parked_prefix(
    prefix: *const PrefixContextRepr,
    destination: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let Ok(prefix) = read(prefix) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        ffi::with_out_slice(destination, |bytes| {
            finish(out, executor::backend().read_parked_prefix(&prefix, bytes))
        })
        .unwrap_or(Status::INVALID)
    })
}

/// One prefix word that reads the caller's bytes.
fn prefix_bytes_word(
    prefix: *const PrefixContextRepr,
    bytes: SliceRepr<u8>,
    function: GroupFunction,
    out: *mut u32,
    body: impl FnOnce(&PrefixContextRepr, &[u8]) -> Result<u32, AppleRefusal>,
) -> Status {
    let Ok(prefix) = read(prefix) else {
        return Status::INVALID;
    };
    if !ffi::can_write(out) {
        return Status::INVALID;
    }
    let Ok(source) = core_ffi::read_slice(function, bytes) else {
        return Status::INVALID;
    };
    finish(out, body(&prefix, &source))
}

extern "C" fn admit_parked_prefix(
    prefix: *const PrefixContextRepr,
    bytes: SliceRepr<u8>,
    out: *mut u32,
) -> Status {
    guard(|| {
        prefix_bytes_word(
            prefix,
            bytes,
            GroupFunction::AdmitParkedPrefix,
            out,
            |prefix, source| executor::backend().admit_parked_prefix(prefix, source),
        )
    })
}

extern "C" fn restore_prefix_bytes(
    prefix: *const PrefixContextRepr,
    bytes: SliceRepr<u8>,
    out: *mut u32,
) -> Status {
    guard(|| {
        prefix_bytes_word(
            prefix,
            bytes,
            GroupFunction::RestorePrefixBytes,
            out,
            |prefix, source| executor::backend().restore_prefix_bytes(prefix, source),
        )
    })
}

extern "C" fn graft_prefix_bytes(
    prefix: *const PrefixContextRepr,
    bytes: SliceRepr<u8>,
    out: *mut u32,
) -> Status {
    guard(|| {
        prefix_bytes_word(
            prefix,
            bytes,
            GroupFunction::GraftPrefixBytes,
            out,
            |prefix, source| executor::backend().graft_prefix_bytes(prefix, source),
        )
    })
}

extern "C" fn decode_batched(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<BatchedStepRepr>,
    presence: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        let Ok(steps) = core_ffi::read_slice(GroupFunction::DecodeBatched, steps) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        ffi::with_out_slice(presence, |marks| {
            finish(
                out,
                executor::backend().decode_batched(executable, &seat, &steps, marks),
            )
        })
        .unwrap_or(Status::INVALID)
    })
}

extern "C" fn release_seat(seat: *const SeatContextRepr) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        finish_unit(executor::backend().release_seat(&seat))
    })
}

extern "C" fn set_prefix_store_budget(seat: *const SeatContextRepr, bytes: u64) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        finish_unit(executor::backend().set_prefix_store_budget(&seat, bytes))
    })
}

extern "C" fn get_placement_ledger(
    seat: *const SeatContextRepr,
    out: *mut PlacementLedgerRepr,
) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        answering(out, || executor::backend().get_placement_ledger(&seat))
    })
}

extern "C" fn last_step_occupancy(seat: *const SeatContextRepr, out: *mut u64) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        answering(out, || executor::backend().last_step_occupancy(&seat))
    })
}

// ---- cache sharing (ABI 26 group 28, ADR-0052) -------------------------------------------------

/// One group 28 word: the share read, the answer's out-parameter checked before the effect.
fn share_word<T>(
    share: *const PrefixShareRepr,
    out: *mut T,
    body: impl FnOnce(&PrefixShareRepr) -> Result<T, AppleRefusal>,
) -> Status {
    let Ok(share) = read(share) else {
        return Status::INVALID;
    };
    answering(out, || body(&share))
}

extern "C" fn publish_prefix(share: *const PrefixShareRepr, out: *mut u32) -> Status {
    guard(|| {
        share_word(share, out, |share| {
            executor::backend().publish_prefix(share)
        })
    })
}

extern "C" fn attach_prefix(share: *const PrefixShareRepr, out: *mut u64) -> Status {
    guard(|| share_word(share, out, |share| executor::backend().attach_prefix(share)))
}

extern "C" fn drop_prefix(share: *const PrefixShareRepr, out: *mut u32) -> Status {
    guard(|| share_word(share, out, |share| executor::backend().drop_prefix(share)))
}

extern "C" fn get_prefix_holding(
    share: *const PrefixShareRepr,
    out: *mut PrefixHoldingRepr,
) -> Status {
    guard(|| {
        share_word(share, out, |share| {
            executor::backend().get_prefix_holding(share)
        })
    })
}

extern "C" fn set_snapshot_budget(seat: *const SeatContextRepr, bytes: u64) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        finish_unit(executor::backend().set_snapshot_budget(&seat, bytes))
    })
}

extern "C" fn get_snapshot_store(
    seat: *const SeatContextRepr,
    out: *mut SnapshotStoreRepr,
) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        answering(out, || executor::backend().get_snapshot_store(&seat))
    })
}

// ---- prefix transfer (ABI 28 group 30, ADR-0054) -----------------------------------------------

extern "C" fn export_prefix(
    transfer: *const PrefixTransferRepr,
    destination: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let Ok(transfer) = read(transfer) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        // A query's destination is empty, which `with_out_slice` refuses as a descriptor.
        if destination.len == 0 {
            return finish(out, executor::backend().export_prefix(&transfer, &mut []));
        }
        ffi::with_out_slice(destination, |bytes| {
            finish(out, executor::backend().export_prefix(&transfer, bytes))
        })
        .unwrap_or(Status::INVALID)
    })
}

extern "C" fn import_prefix(
    transfer: *const PrefixTransferRepr,
    source: SliceRepr<u8>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let Ok(transfer) = read(transfer) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Ok(bytes) = core_ffi::read_slice(GroupFunction::ImportPrefix, source) else {
            return Status::INVALID;
        };
        finish(out, executor::backend().import_prefix(&transfer, &bytes))
    })
}

/// **Group 30, complete**: a published handle's transfer image read out in windows and written back
/// into an empty seat (ADR-0054), for the dense and hybrid engines.
#[must_use]
pub fn prefix_transfer_table() -> PrefixTransferApi {
    PrefixTransferApi {
        struct_size: std::mem::size_of::<PrefixTransferApi>(),
        export_prefix: Some(export_prefix),
        import_prefix: Some(import_prefix),
    }
}

/// **Group 29, complete**: the hybrid engine keeps one snapshot page of recurrent state with each
/// prefix handle it publishes (ADR-0053).
#[must_use]
pub fn recurrent_snapshots_table() -> RecurrentSnapshotsApi {
    RecurrentSnapshotsApi {
        struct_size: std::mem::size_of::<RecurrentSnapshotsApi>(),
        set_snapshot_budget: Some(set_snapshot_budget),
        get_snapshot_store: Some(get_snapshot_store),
    }
}

/// **Group 28, complete**: the dense engine shares prompt-prefix blocks of the paged pool between
/// seats; the hybrid engine adds a snapshot page of its recurrent state (group 29) and the encoder answers every publish 0.
#[must_use]
pub fn cache_sharing_table() -> CacheSharingApi {
    CacheSharingApi {
        struct_size: std::mem::size_of::<CacheSharingApi>(),
        publish_prefix: Some(publish_prefix),
        attach_prefix: Some(attach_prefix),
        drop_prefix: Some(drop_prefix),
        get_prefix_holding: Some(get_prefix_holding),
        // ABI 59: null, no host key/value store to spill a cached prefix into
        spill_prefix: None,
    }
}

/// The seat group (15), complete: the workspace's seats over one shared pool; every prefix word
/// answers a miss (no prefix store on Metal yet).
#[must_use]
pub fn model_execution_state_table() -> ModelExecutionStateApi {
    ModelExecutionStateApi {
        struct_size: std::mem::size_of::<ModelExecutionStateApi>(),
        bind_model: Some(bind_model),
        reserve_seat: Some(reserve_seat),
        truncate_seat: Some(truncate_seat),
        get_seat_capacity: Some(get_seat_capacity),
        park_prefix: Some(park_prefix),
        unpark_prefix: Some(unpark_prefix),
        drop_parked_prefix: Some(drop_parked_prefix),
        read_parked_prefix: Some(read_parked_prefix),
        admit_parked_prefix: Some(admit_parked_prefix),
        restore_prefix_bytes: Some(restore_prefix_bytes),
        graft_prefix_bytes: Some(graft_prefix_bytes),
        decode_batched: Some(decode_batched),
        release_seat: Some(release_seat),
    }
}

/// The serving-support group (16), complete.
#[must_use]
pub fn serving_support_table() -> ServingSupportApi {
    ServingSupportApi {
        struct_size: std::mem::size_of::<ServingSupportApi>(),
        set_prefix_store_budget: Some(set_prefix_store_budget),
        get_placement_ledger: Some(get_placement_ledger),
        last_step_occupancy: Some(last_step_occupancy),
    }
}

/// The executable group (4), complete: the region is the resident model's step (PM answer Q4).
#[must_use]
pub fn executable_table() -> ExecutableApi {
    ExecutableApi {
        struct_size: std::mem::size_of::<ExecutableApi>(),
        compile_region: Some(compile_region),
        load_region: Some(load_region),
        unload_region: Some(unload_region),
        get_binding_schema: Some(get_binding_schema),
        bind: Some(bind),
        prepare_rebind: Some(prepare_rebind),
        publish_rebind: Some(publish_rebind),
        abort_rebind: Some(abort_rebind),
        execute: Some(execute),
        invalidate_executable: Some(invalidate_executable),
    }
}

/// Whole-input encoding on a bound scratch seat; caller answers are published only after success.
extern "C" fn encode(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    inputs: SliceRepr<EncodeInputRepr>,
    outputs: SliceRepr<MutSliceRepr<f32>>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        let Ok(inputs) = core_ffi::with_slice_bounded(
            GroupFunction::Encode,
            inputs,
            tenta_device::plugin::repr::ENCODE_MAX_INPUTS,
            |values| Ok(values.to_vec()),
        ) else {
            return Status::INVALID;
        };
        // ABI 68: only the post-norm encoder lays out the first position; any other engine refuses the code by
        // name before any work (`model-encode-first` is the device's declaration)
        if tenta_device::plugin::repr::names_first_hidden(&inputs) {
            match executor::backend().lays_out_first(executable, &seat) {
                Ok(true) => {}
                Ok(false) => return Status::UNSUPPORTED,
                Err(refusal) => return refusal.refused(),
            }
        }
        if outputs.len != inputs.len() || !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Ok(destinations) = core_ffi::with_slice_bounded(
            GroupFunction::Encode,
            outputs,
            tenta_device::plugin::repr::ENCODE_MAX_INPUTS,
            |values| Ok(values.to_vec()),
        ) else {
            return Status::INVALID;
        };
        let window = match executor::backend().encode_window(executable, &seat) {
            Ok(window) => window,
            Err(refusal) => return refusal.refused(),
        };
        let mut owned = Vec::with_capacity(inputs.len());
        for input in inputs {
            if input.admit().is_err() || input.tokens.len as u64 > window {
                return Status::INVALID;
            }
            let (Ok(tokens), Ok(selected)) = (
                core_ffi::read_slice(GroupFunction::Encode, input.tokens),
                core_ffi::read_slice(GroupFunction::Encode, input.select),
            ) else {
                return Status::INVALID;
            };
            owned.push(executor::encode_words::MetalEncodeRequest {
                tokens,
                selected,
                output: input.output,
            });
        }
        match ffi::with_out_rows(&destinations, |rows| {
            executor::backend().encode(executable, &seat, &owned, rows)
        }) {
            Some(result) => finish(out, result),
            None => Status::INVALID,
        }
    })
}

/// **ABI 31 group 32 `encode_features`** (ADR-0060): one window of log-mel frames through the speech
/// encoder into the seat's cross region; complete on return.
extern "C" fn encode_features(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    window: *const tenta_device::plugin::repr::FeatureWindowRepr,
    out: *mut u64,
) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        let Some(window) = ffi::read_in(window) else {
            return Status::INVALID;
        };
        // The window's own admission decides its flags and grid; the speech encoder refuses an image
        // window and the vision tower a mel one, each by name (ABI 37).
        if window.admit().is_err() || !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Ok(values) = core_ffi::read_slice(GroupFunction::EncodeFeatures, window.frames_data)
        else {
            return Status::INVALID;
        };
        let input = tenta_device::plugin::repr::FeatureWindowInput {
            bins: window.bins,
            frames: window.frames,
            values: &values,
            flags: window.flags,
            grid_width: window.grid_width,
            grid_height: window.grid_height,
        };
        finish(
            out,
            executor::backend().encode_features(executable, &seat, &input),
        )
    })
}

/// **ABI 31 group 32 `get_cross_region`**: what a seat of the seat's model holds for the encoder's
/// product, zeros for a model that needs none.
extern "C" fn get_cross_region(
    seat: *const SeatContextRepr,
    out: *mut tenta_device::plugin::repr::CrossRegionRepr,
) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        answering(out, || executor::backend().get_cross_region(&seat))
    })
}

/// **ABI 31 group 32 `drop_cross`**: releases the seat's cross region.
extern "C" fn drop_cross(seat: *const SeatContextRepr) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        finish_unit(executor::backend().drop_cross(&seat))
    })
}

/// **ABI 35 group 34 `get_voice`** (ADR-0013 amendment of 2026-11-01): what the resident voice is.
extern "C" fn get_voice(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    out: *mut tenta_device::plugin::repr::VoiceInfoRepr,
) -> Status {
    guard(|| {
        let Ok(context) = read(context) else {
            return Status::INVALID;
        };
        answering(out, || executor::backend().get_voice(model, &context))
    })
}

/// **ABI 35 group 34 `synthesize`**: one request of phoneme ids to mono samples, complete on return.
extern "C" fn synthesize(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    request: *const tenta_device::plugin::repr::SynthesisRequestRepr,
    destination: MutSliceRepr<f32>,
    out: *mut u64,
) -> Status {
    guard(|| {
        if let Err(refusal) = executor::backend().admit_synthesis() {
            return refusal.refused();
        }
        let Ok(context) = read(context) else {
            return Status::INVALID;
        };
        let Some(request) = ffi::read_in(request) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        // The request is admitted against the voice's own answer, before any pointer is followed.
        let info = match executor::backend().get_voice(model, &context) {
            Ok(info) => info,
            Err(refusal) => return refusal.refused(),
        };
        // refused by name, with a record: a request the voice's own description does not admit is the same at every
        // call, and a bare status would leave an older refusal's record standing for the caller to read
        if request.admit(&info).is_err() {
            return AppleRefusal::VoiceRefused(format!(
                "a request of {} ids with a length scale of {} and noise scales of {} and {} is outside the \
                 voice's description (at most {} ids, a length scale of {} to {}, noise scales finite and at \
                 least zero)",
                request.ids.len,
                request.length_scale,
                request.noise_scale,
                request.noise_w,
                info.max_ids,
                info.length_scale_min,
                info.length_scale_max
            ))
            .refused();
        }
        let Ok(ids) = core_ffi::read_slice(GroupFunction::Synthesize, request.ids) else {
            return Status::INVALID;
        };
        let input = tenta_device::plugin::repr::SynthesisInput {
            ids: &ids,
            noise_scale: request.noise_scale,
            length_scale: request.length_scale,
            noise_w: request.noise_w,
            seed: request.seed,
        };
        match ffi::with_out_rows(&[destination], |rows| match rows {
            [samples] => executor::backend().synthesize(model, &context, &input, samples),
            _ => Err(AppleRefusal::OutOfRange),
        }) {
            Some(result) => finish(out, result),
            None => Status::INVALID,
        }
    })
}

/// **ABI 87 group 51 `get_speech_patches`** (ADR-0071): what the resident speech model is.
extern "C" fn get_speech_patches(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    out: *mut tenta_device::plugin::repr::SpeechPatchesInfoRepr,
) -> Status {
    guard(|| {
        let Ok(context) = read(context) else {
            return Status::INVALID;
        };
        answering(out, || {
            executor::backend().get_speech_patches(model, &context)
        })
    })
}

/// **ABI 87 group 51 `encode_reference`**: a reference's samples to latent patches, frame-major; complete on return.
extern "C" fn encode_reference(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    samples: SliceRepr<f32>,
    latents: MutSliceRepr<f32>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let Ok(context) = read(context) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        // new work, refused while draining: what the model is, read next, is an observation that a drain still serves
        if let Err(refusal) = executor::backend().admit_call(GroupFunction::EncodeReference) {
            return refusal.refused();
        }
        let info = match executor::backend().get_speech_patches(model, &context) {
            Ok(info) => info,
            Err(refusal) => return refusal.refused(),
        };
        if info.admit_reference(samples.len, latents.len).is_err() {
            return Status::INVALID;
        }
        let Ok(samples) = core_ffi::read_slice(GroupFunction::EncodeReference, samples) else {
            return Status::INVALID;
        };
        match ffi::with_out_rows(&[latents], |rows| match rows {
            [latents] => executor::backend().encode_reference(model, &context, &samples, latents),
            _ => Err(AppleRefusal::OutOfRange),
        }) {
            Some(result) => finish(out, result),
            None => Status::INVALID,
        }
    })
}

/// **ABI 88 group 51 `prefill_speech`**: every row's prompt through both LMs into its seat's blocks of `P` in one packed
/// pass, each row's answer its own; complete on return. The answers' destination is checked before any effect.
extern "C" fn prefill_speech(
    executable: ExecutableHandle,
    workspace: *const SeatContextRepr,
    rows: SliceRepr<tenta_device::plugin::repr::SpeechPrefillRowRepr>,
    answers: MutSliceRepr<tenta_device::plugin::repr::SpeechPrefillAnswerRepr>,
) -> Status {
    guard(|| {
        let function = GroupFunction::PrefillSpeech;
        let Ok(workspace) = read(workspace) else {
            return Status::INVALID;
        };
        let info = match executor::backend().speech_patches_of_seat(&workspace, function) {
            Ok(info) => info,
            Err(refusal) => return refusal.refused(),
        };
        let Ok(rows) = core_ffi::read_speech_prefill_rows(rows, &info) else {
            return Status::INVALID;
        };
        if !tenta_device::plugin::ffi::can_write_slice(answers, rows.len()) {
            return Status::INVALID;
        }
        match executor::backend().prefill_speech(executable, &workspace, &rows) {
            Ok(written) => {
                if ffi::write_answers(function, answers, &written) {
                    Status::OK
                } else {
                    Status::INVALID
                }
            }
            Err(failure) => failure.refused(),
        }
    })
}

/// **ABI 87 group 51 `step_speech_rows`**: one round of seats' next patches, each row's answer its own; complete on
/// return.
extern "C" fn step_speech_rows(
    executable: ExecutableHandle,
    workspace: *const SeatContextRepr,
    rows: SliceRepr<tenta_device::plugin::repr::SpeechStepRowRepr>,
    destinations: SliceRepr<MutSliceRepr<f32>>,
    answers: MutSliceRepr<tenta_device::plugin::repr::SpeechStepAnswerRepr>,
) -> Status {
    guard(|| {
        let function = GroupFunction::StepSpeechRows;
        let Ok(workspace) = read(workspace) else {
            return Status::INVALID;
        };
        let info = match executor::backend().speech_patches_of_seat(&workspace, function) {
            Ok(info) => info,
            Err(refusal) => return refusal.refused(),
        };
        let Ok(rows) = core_ffi::read_speech_rows(rows, &info) else {
            return Status::INVALID;
        };
        let Ok(destinations) = core_ffi::read_slice(function, destinations) else {
            return Status::INVALID;
        };
        let inputs: Vec<_> = rows
            .iter()
            .map(tenta_device::plugin::repr::SpeechStepRow::input)
            .collect();
        let lengths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        // the answers' destination is checked with the call's shape, before any seat moves
        if !tenta_device::plugin::ffi::can_write_slice(answers, rows.len())
            || tenta_device::plugin::repr::admit_speech_rows(&info, &inputs, &lengths).is_err()
        {
            return Status::INVALID;
        }
        let Some(result) = ffi::with_out_rows(&destinations, |words| {
            executor::backend().step_speech_rows(executable, &workspace, &rows, words)
        }) else {
            return Status::INVALID;
        };
        match result {
            Ok(written) => {
                if ffi::write_answers(function, answers, &written) {
                    Status::OK
                } else {
                    Status::INVALID
                }
            }
            Err(failure) => failure.refused(),
        }
    })
}

/// The speech patches group (ABI 87 group 51, ADR-0071): VoxCPM2's engine.
fn speech_patches_table() -> tenta_device::plugin::api::SpeechPatchesApi {
    tenta_device::plugin::api::SpeechPatchesApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::SpeechPatchesApi>(),
        get_speech_patches: Some(get_speech_patches),
        encode_reference: Some(encode_reference),
        prefill_speech: Some(prefill_speech),
        step_speech_rows: Some(step_speech_rows),
    }
}

/// **ABI 20 group 22 `verify_rows`** (TF-P02-096): every run's rows bit for bit what a single step
/// answers, each into its destination, complete on return.
extern "C" fn verify_rows(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    runs: SliceRepr<VerifyRunRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        let Ok(runs) = core_ffi::read_slice(GroupFunction::VerifyRows, runs) else {
            return Status::INVALID;
        };
        let mut planned = Vec::with_capacity(runs.len());
        for run in &runs {
            if run.admit().is_err() {
                return Status::INVALID;
            }
            let Ok(tokens) = core_ffi::read_slice(GroupFunction::VerifyRows, run.tokens) else {
                return Status::INVALID;
            };
            planned.push((run.slot, run.first_position, tokens));
        }
        let Ok(destinations) = core_ffi::read_slice(GroupFunction::VerifyRows, rows) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        match ffi::with_out_rows(&destinations, |words| {
            executor::backend().verify_rows(executable, &seat, &planned, words)
        }) {
            Some(result) => finish(out, result),
            None => Status::INVALID,
        }
    })
}

/// **ABI 30 group 31 `prefill_rows`** (ADR-0058): one prompt chunk on each of several seats, every
/// deciding chunk's row into its destination, complete on return. A refusal before any seat moved
/// answers its own code; a failure after a chunk began answers `PARTIAL`.
extern "C" fn prefill_rows(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    chunks: SliceRepr<PrefillChunkRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let function = GroupFunction::PrefillRows;
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        const MOST_CHUNKS: usize = tenta_device::plugin::repr::BATCHED_PREFILL_MAX_CHUNKS as usize;
        let Ok(chunks) = core_ffi::with_slice_bounded(function, chunks, MOST_CHUNKS, |borrowed| {
            Ok(borrowed.to_vec())
        }) else {
            return Status::INVALID;
        };
        let destinations = if rows.len == 0 {
            Vec::new()
        } else {
            let Ok(destinations) =
                core_ffi::with_slice_bounded(function, rows, MOST_CHUNKS, |borrowed| {
                    Ok(borrowed.to_vec())
                })
            else {
                return Status::INVALID;
            };
            destinations
        };
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        if tenta_device::plugin::repr::admit_prefill_rows(&chunks, &widths, None).is_err() {
            return Status::INVALID;
        }
        let mut planned = Vec::with_capacity(chunks.len());
        for chunk in &chunks {
            let Ok(tokens) = core_ffi::read_slice(function, chunk.tokens) else {
                return Status::INVALID;
            };
            planned.push(PlannedChunk {
                slot: chunk.slot,
                decides: chunk.deciding(),
                decode_row: chunk.decode_row(),
                first: chunk.first_position,
                tokens,
                prompt_end: chunk.prompt_end,
            });
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        // **a batch whose chunks decide no row lends no row** (the contract's `rows.len == 0`, as the reference fixture
        // runs it): `with_out_rows` refuses an empty list, which turned every such batch `INVALID` and sent the host
        // back to one `execute` a chunk
        // (ABI 80) the call's cut budget: every prompt chunk carries the same, a decode row none
        let cut_ms = chunks
            .iter()
            .find(|chunk| !chunk.decode_row())
            .map_or(0, PrefillChunkRepr::cut_ms);
        match with_rows_or_none(&destinations, |words| {
            executor::backend().prefill_rows(executable, &seat, &planned, words, cut_ms)
        }) {
            Some(Ok(written)) => answer(out, written),
            Some(Err(failure)) => failure.refused(),
            None => Status::INVALID,
        }
    })
}

/// The words a prompt of NemoChonk Nano is cut at on the matrix units: a run of them may stand at a layer's end (ABI 93).
pub const NANO_PROMPT_WORDS: [usize; 1] = [crate::nano_price::PROMPT_ROWS];

/// **The most of them that a lone prompt's run walks side by side**, their experts read once.
pub const NANO_JOINED_BLOCKS: usize = crate::nano_price::JOINED;

/// **ABI 72 group 48 `prefill_chunk_run`** (the ADR-0013 amendment of 2026-12-04): one seat's consecutive prompt chunks
/// in one word, each bit for bit the `prefill_rows` call of that one chunk after the ones before it. The run is
/// admitted whole before any chunk moves; past admission the count of chunks written whole is written on every answer,
/// the first failure's own status beside it (`PARTIAL` where the seat stands where nothing can say).
extern "C" fn prefill_chunk_run(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    chunks: SliceRepr<PrefillChunkRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let function = GroupFunction::PrefillChunkRun;
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        const MOST_CHUNKS: usize = tenta_device::plugin::repr::BATCHED_PREFILL_MAX_CHUNKS as usize;
        let Ok(chunks) = core_ffi::with_slice_bounded(function, chunks, MOST_CHUNKS, |borrowed| {
            Ok(borrowed.to_vec())
        }) else {
            return Status::INVALID;
        };
        let destinations = if rows.len == 0 {
            Vec::new()
        } else {
            let Ok(destinations) =
                core_ffi::with_slice_bounded(function, rows, MOST_CHUNKS, |borrowed| {
                    Ok(borrowed.to_vec())
                })
            else {
                return Status::INVALID;
            };
            destinations
        };
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        if tenta_device::plugin::repr::admit_prefill_chunk_run(&chunks, &widths, None).is_err() {
            return Status::INVALID;
        }
        let mut planned = Vec::with_capacity(chunks.len());
        for chunk in &chunks {
            let Ok(tokens) = core_ffi::read_slice(function, chunk.tokens) else {
                return Status::INVALID;
            };
            planned.push(PlannedChunk {
                slot: chunk.slot,
                decides: chunk.deciding(),
                decode_row: false,
                first: chunk.first_position,
                tokens,
                prompt_end: chunk.prompt_end,
            });
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        // one figure on every chunk, as the admission holds them
        let cut_ms = chunks.first().map_or(0, PrefillChunkRepr::cut_ms);
        match with_rows_or_none(&destinations, |words| {
            executor::backend().prefill_chunk_run(executable, &seat, &planned, words, cut_ms)
        }) {
            Some((written, Ok(()))) => answer(out, written),
            Some((written, Err(failure))) => {
                if !ffi::write_out(out, written) {
                    return Status::INVALID;
                }
                failure.refused()
            }
            None => Status::INVALID,
        }
    })
}

/// The prompt chunk run group (ABI 72 group 48): one seat's chunks in one word, joined where the engine's passes cut
/// them where the chunks do.
fn prompt_chunk_run_table() -> PromptChunkRunApi {
    PromptChunkRunApi {
        struct_size: std::mem::size_of::<PromptChunkRunApi>(),
        prefill_chunk_run: Some(prefill_chunk_run),
    }
}

/// The batched-prefill group (ABI 30 group 31, ADR-0058): the chunks run one after another through
/// the engine's own prompt passes; the host saves its per-chunk round trips.
fn batched_prefill_table() -> BatchedPrefillApi {
    BatchedPrefillApi {
        struct_size: std::mem::size_of::<BatchedPrefillApi>(),
        prefill_rows: Some(prefill_rows),
    }
}

// ---- ABI 32/33 group 33: greedy rows (ADR-0063) -------------------------------------------------

type GreedyPick = tenta_device::plugin::repr::GreedyPickRepr;

/// The records a greedy word writes, lent as [`ffi::with_out_values`] lends them, and none for a
/// call that flags nothing (which that lender refuses as an empty list).
fn with_out_picks<R>(
    answers: MutSliceRepr<GreedyPick>,
    body: impl FnOnce(&mut [GreedyPick]) -> R,
) -> Option<R> {
    if answers.len == 0 {
        return Some(body(&mut []));
    }
    ffi::with_out_values(answers, body)
}

/// **The caller's row destinations, and none for a call that owes no row** (a greedy call whose every entry is flagged,
/// a batched prefill whose chunks decide nothing): [`ffi::with_out_rows`] refuses an empty list.
fn with_rows_or_none<R>(
    destinations: &[MutSliceRepr<f32>],
    body: impl FnOnce(&mut [&mut [f32]]) -> R,
) -> Option<R> {
    if destinations.is_empty() {
        return Some(body(&mut []));
    }
    ffi::with_out_rows(destinations, body)
}

fn read_destinations(
    function: GroupFunction,
    rows: SliceRepr<MutSliceRepr<f32>>,
) -> Option<Vec<MutSliceRepr<f32>>> {
    if rows.len == 0 {
        return Some(Vec::new());
    }
    core_ffi::read_slice(function, rows).ok()
}

/// **ABI 32 group 33 `step_greedy`**: `step_rows` with a flag a step; a step flagged `1` answers the
/// pick of its row from the pass's logits, with no copy of the row.
extern "C" fn step_greedy(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<BatchedStepRepr>,
    picks: SliceRepr<u8>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    answers: MutSliceRepr<GreedyPick>,
    presence: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let function = GroupFunction::StepGreedy;
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        let Ok(steps) = core_ffi::read_slice(function, steps) else {
            return Status::INVALID;
        };
        let Ok(flags) = core_ffi::read_slice(function, picks) else {
            return Status::INVALID;
        };
        let Some(destinations) = read_destinations(function, rows) else {
            return Status::INVALID;
        };
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        if tenta_device::plugin::repr::admit_step_greedy(
            steps.len(),
            &flags,
            &widths,
            answers.len,
            None,
        )
        .is_err()
            || !ffi::can_write(out)
        {
            return Status::INVALID;
        }
        let answered = with_rows_or_none(&destinations, |words| {
            with_out_picks(answers, |records| {
                ffi::with_out_slice(presence, |marks| {
                    if tenta_device::plugin::hosting::admit_step_greedy_request(
                        &steps, &flags, words, records, marks, function,
                    )
                    .is_err()
                    {
                        return Status::INVALID;
                    }
                    finish(
                        out,
                        executor::backend()
                            .step_greedy(executable, &seat, &steps, &flags, words, records, marks),
                    )
                })
            })
        });
        match answered {
            Some(Some(Some(status))) => status,
            _ => Status::INVALID,
        }
    })
}

/// **ABI 32 group 33 `prefill_greedy`**: `prefill_rows` with a flag a chunk, `1` only on a deciding
/// chunk.
extern "C" fn prefill_greedy(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    chunks: SliceRepr<PrefillChunkRepr>,
    picks: SliceRepr<u8>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    answers: MutSliceRepr<GreedyPick>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let function = GroupFunction::PrefillGreedy;
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        const MOST_CHUNKS: usize = tenta_device::plugin::repr::BATCHED_PREFILL_MAX_CHUNKS as usize;
        let Ok(chunks) = core_ffi::with_slice_bounded(function, chunks, MOST_CHUNKS, |borrowed| {
            Ok(borrowed.to_vec())
        }) else {
            return Status::INVALID;
        };
        let Ok(flags) = core_ffi::with_slice_bounded(function, picks, MOST_CHUNKS, |borrowed| {
            Ok(borrowed.to_vec())
        }) else {
            return Status::INVALID;
        };
        let destinations = if rows.len == 0 {
            Vec::new()
        } else {
            let Ok(destinations) =
                core_ffi::with_slice_bounded(function, rows, MOST_CHUNKS, |borrowed| {
                    Ok(borrowed.to_vec())
                })
            else {
                return Status::INVALID;
            };
            destinations
        };
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        if tenta_device::plugin::repr::admit_prefill_greedy(
            &chunks,
            &flags,
            &widths,
            answers.len,
            None,
        )
        .is_err()
        {
            return Status::INVALID;
        }
        let mut planned = Vec::with_capacity(chunks.len());
        for chunk in &chunks {
            let Ok(tokens) = core_ffi::read_slice(function, chunk.tokens) else {
                return Status::INVALID;
            };
            planned.push(PlannedChunk {
                slot: chunk.slot,
                decides: chunk.deciding(),
                decode_row: chunk.decode_row(),
                first: chunk.first_position,
                tokens,
                prompt_end: chunk.prompt_end,
            });
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let inputs: Vec<tenta_device::plugin::repr::PrefillChunkInput<'_>> = planned
            .iter()
            .zip(&chunks)
            .map(
                |(planned, chunk)| tenta_device::plugin::repr::PrefillChunkInput {
                    slot: planned.slot,
                    decides: planned.decides,
                    decode_row: planned.decode_row,
                    first_position: planned.first,
                    tokens: &planned.tokens,
                    prompt_end: chunk.prompt_end,
                },
            )
            .collect();
        let answered = with_rows_or_none(&destinations, |words| {
            with_out_picks(answers, |records| {
                if tenta_device::plugin::hosting::admit_prefill_greedy_request(
                    &inputs, &flags, words, records, function,
                )
                .is_err()
                {
                    return Status::INVALID;
                }
                match executor::backend()
                    .prefill_greedy(executable, &seat, &planned, &flags, words, records)
                {
                    Ok(written) => answer(out, written),
                    Err(failure) => failure.refused(),
                }
            })
        });
        match answered {
            Some(Some(status)) => status,
            _ => Status::INVALID,
        }
    })
}

/// **ABI 33 group 33 `verify_greedy`**: `verify_rows` with a flag a run; every row of a flagged run
/// answers its pick.
extern "C" fn verify_greedy(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    runs: SliceRepr<VerifyRunRepr>,
    picks: SliceRepr<u8>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    answers: MutSliceRepr<GreedyPick>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let function = GroupFunction::VerifyGreedy;
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        let Ok(runs) = core_ffi::read_slice(function, runs) else {
            return Status::INVALID;
        };
        let Ok(flags) = core_ffi::read_slice(function, picks) else {
            return Status::INVALID;
        };
        let Some(destinations) = read_destinations(function, rows) else {
            return Status::INVALID;
        };
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        if tenta_device::plugin::repr::admit_verify_greedy(
            &runs,
            &flags,
            &widths,
            answers.len,
            None,
            tenta_device::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS,
        )
        .is_err()
        {
            return Status::INVALID;
        }
        let mut planned = Vec::with_capacity(runs.len());
        for run in &runs {
            let Ok(tokens) = core_ffi::read_slice(function, run.tokens) else {
                return Status::INVALID;
            };
            planned.push((run.slot, run.first_position, tokens));
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let inputs: Vec<tenta_device::plugin::repr::VerifyRunInput<'_>> = planned
            .iter()
            .map(
                |(slot, first, tokens)| tenta_device::plugin::repr::VerifyRunInput {
                    slot: *slot,
                    first_position: *first,
                    tokens,
                },
            )
            .collect();
        let answered = with_rows_or_none(&destinations, |words| {
            with_out_picks(answers, |records| {
                if tenta_device::plugin::hosting::admit_verify_greedy_request(
                    &inputs,
                    &flags,
                    words,
                    records,
                    tenta_device::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS,
                    function,
                )
                .is_err()
                {
                    return Status::INVALID;
                }
                finish(
                    out,
                    executor::backend()
                        .verify_greedy(executable, &seat, &planned, &flags, words, records),
                )
            })
        });
        match answered {
            Some(Some(status)) => status,
            _ => Status::INVALID,
        }
    })
}

fn greedy_rows_table() -> tenta_device::plugin::api::GreedyRowsApi {
    tenta_device::plugin::api::GreedyRowsApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::GreedyRowsApi>(),
        step_greedy: Some(step_greedy),
        prefill_greedy: Some(prefill_greedy),
        verify_greedy: Some(verify_greedy),
    }
}

// ---- ABI 45 group 42: sampled rows ----------------------------------------------------------

type SampledPick = tenta_device::plugin::repr::SampledPickRepr;
type SamplingParams = tenta_device::plugin::repr::SamplingParamsRepr;

/// The sampled records a sampled word writes, lent as [`ffi::with_out_values`] lends them, and none
/// for a call that samples nothing.
fn with_out_list<T: Copy, R>(
    answers: MutSliceRepr<T>,
    body: impl FnOnce(&mut [T]) -> R,
) -> Option<R> {
    if answers.len == 0 {
        return Some(body(&mut []));
    }
    ffi::with_out_values(answers, body)
}

/// **ABI 45 group 42 `step_sampled`**: `step_greedy` with a kind a step; kind `2` answers the step's
/// sampled pick (`SampledPickRepr::of_row` under its parameters), computed on the device in the
/// pass's command buffer, with no copy of the row.
#[allow(clippy::too_many_arguments)]
extern "C" fn step_sampled(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<BatchedStepRepr>,
    kinds: SliceRepr<u8>,
    params: SliceRepr<SamplingParams>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    greedy: MutSliceRepr<GreedyPick>,
    sampled: MutSliceRepr<SampledPick>,
    presence: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let function = GroupFunction::StepSampled;
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        let Ok(steps) = core_ffi::read_slice(function, steps) else {
            return Status::INVALID;
        };
        let Ok(kinds) = core_ffi::read_slice(function, kinds) else {
            return Status::INVALID;
        };
        let Ok(params) = core_ffi::read_slice(function, params) else {
            return Status::INVALID;
        };
        let Some(destinations) = read_destinations(function, rows) else {
            return Status::INVALID;
        };
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        if tenta_device::plugin::repr::admit_step_sampled(
            steps.len(),
            &kinds,
            &params,
            &widths,
            greedy.len,
            sampled.len,
            None,
        )
        .is_err()
            || !ffi::can_write(out)
        {
            return Status::INVALID;
        }
        let answered = with_rows_or_none(&destinations, |words| {
            with_out_picks(greedy, |records| {
                with_out_list(sampled, |drawn| {
                    ffi::with_out_slice(presence, |marks| {
                        // `sampled-soft-cap` is declared wherever these words are (`capability.rs`): a capped
                        // record's row is capped on the device before its draw
                        if tenta_device::plugin::hosting::admit_step_sampled_request(
                            &steps, &kinds, &params, words, records, drawn, marks, true, function,
                        )
                        .is_err()
                        {
                            return Status::INVALID;
                        }
                        finish(
                            out,
                            executor::backend().step_sampled(
                                executable, &seat, &steps, &kinds, &params, words, records, drawn,
                                marks,
                            ),
                        )
                    })
                })
            })
        });
        match answered {
            Some(Some(Some(Some(status)))) => status,
            _ => Status::INVALID,
        }
    })
}

/// **ABI 45 group 42 `verify_sampled`**: `verify_greedy` with a kind a run; every row of a run of
/// kind `2` answers its sampled pick under the run's parameters, its counter moved on by the row's
/// index; every seat moves as `verify_rows` moves it.
#[allow(clippy::too_many_arguments)]
extern "C" fn verify_sampled(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    runs: SliceRepr<VerifyRunRepr>,
    kinds: SliceRepr<u8>,
    params: SliceRepr<SamplingParams>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    greedy: MutSliceRepr<GreedyPick>,
    sampled: MutSliceRepr<SampledPick>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let function = GroupFunction::VerifySampled;
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        let Ok(runs) = core_ffi::read_slice(function, runs) else {
            return Status::INVALID;
        };
        let Ok(kinds) = core_ffi::read_slice(function, kinds) else {
            return Status::INVALID;
        };
        let Ok(params) = core_ffi::read_slice(function, params) else {
            return Status::INVALID;
        };
        let Some(destinations) = read_destinations(function, rows) else {
            return Status::INVALID;
        };
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        if tenta_device::plugin::repr::admit_verify_sampled(
            &runs,
            &kinds,
            &params,
            &widths,
            greedy.len,
            sampled.len,
            None,
            tenta_device::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS,
        )
        .is_err()
        {
            return Status::INVALID;
        }
        let mut planned = Vec::with_capacity(runs.len());
        for run in &runs {
            let Ok(tokens) = core_ffi::read_slice(function, run.tokens) else {
                return Status::INVALID;
            };
            planned.push((run.slot, run.first_position, tokens));
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let inputs: Vec<tenta_device::plugin::repr::VerifyRunInput<'_>> = planned
            .iter()
            .map(
                |(slot, first, tokens)| tenta_device::plugin::repr::VerifyRunInput {
                    slot: *slot,
                    first_position: *first,
                    tokens,
                },
            )
            .collect();
        let answered = with_rows_or_none(&destinations, |words| {
            with_out_picks(greedy, |records| {
                with_out_list(sampled, |drawn| {
                    // `sampled-soft-cap` is declared wherever this word is (`capability.rs`)
                    if tenta_device::plugin::hosting::admit_verify_sampled_request(
                        &inputs,
                        &kinds,
                        &params,
                        words,
                        records,
                        drawn,
                        true,
                        tenta_device::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS,
                        function,
                    )
                    .is_err()
                    {
                        return Status::INVALID;
                    }
                    finish(
                        out,
                        executor::backend().verify_sampled(
                            executable, &seat, &planned, &kinds, &params, words, records, drawn,
                        ),
                    )
                })
            })
        });
        match answered {
            Some(Some(Some(status))) => status,
            _ => Status::INVALID,
        }
    })
}

/// **ABI 46 group 42 `verify_speculative`**: `verify_sampled` with speculative runs, each row of a run of kind `3`
/// answering `SpeculativePickRepr::of_row` judging the run's next proposal record.
#[allow(clippy::too_many_arguments)]
extern "C" fn verify_speculative(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    runs: SliceRepr<VerifyRunRepr>,
    kinds: SliceRepr<u8>,
    params: SliceRepr<SamplingParams>,
    proposals: SliceRepr<tenta_device::plugin::repr::DraftProposalRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    greedy: MutSliceRepr<GreedyPick>,
    sampled: MutSliceRepr<SampledPick>,
    speculative: MutSliceRepr<tenta_device::plugin::repr::SpeculativePickRepr>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let function = GroupFunction::VerifySpeculative;
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        let Ok(runs) = core_ffi::read_slice(function, runs) else {
            return Status::INVALID;
        };
        let Ok(kinds) = core_ffi::read_slice(function, kinds) else {
            return Status::INVALID;
        };
        let Ok(params) = core_ffi::read_slice(function, params) else {
            return Status::INVALID;
        };
        let proposals = if proposals.len == 0 {
            Vec::new()
        } else {
            let Ok(proposals) = core_ffi::read_slice(function, proposals) else {
                return Status::INVALID;
            };
            proposals
        };
        let Some(destinations) = read_destinations(function, rows) else {
            return Status::INVALID;
        };
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        let mut planned = Vec::with_capacity(runs.len());
        for run in &runs {
            if run.admit().is_err() {
                return Status::INVALID;
            }
            let Ok(tokens) = core_ffi::read_slice(function, run.tokens) else {
                return Status::INVALID;
            };
            planned.push((run.slot, run.first_position, tokens));
        }
        let tokens: Vec<&[u32]> = planned
            .iter()
            .map(|(_, _, tokens)| tokens.as_slice())
            .collect();
        if tenta_device::plugin::repr::admit_speculative_kinds(
            &kinds,
            &params,
            &tokens,
            &proposals,
            &widths,
            greedy.len,
            sampled.len,
            speculative.len,
            None,
            function,
        )
        .is_err()
            || !ffi::can_write(out)
        {
            return Status::INVALID;
        }
        let inputs: Vec<tenta_device::plugin::repr::VerifyRunInput<'_>> = planned
            .iter()
            .map(
                |(slot, first, tokens)| tenta_device::plugin::repr::VerifyRunInput {
                    slot: *slot,
                    first_position: *first,
                    tokens,
                },
            )
            .collect();
        let answered = with_rows_or_none(&destinations, |words| {
            with_out_picks(greedy, |records| {
                with_out_list(sampled, |drawn| {
                    with_out_list(speculative, |judged| {
                        // `sampled-soft-cap` is declared wherever this word is (`capability.rs`)
                        if tenta_device::plugin::hosting::admit_verify_speculative_request(
                            &inputs,
                            &kinds,
                            &params,
                            &proposals,
                            words,
                            records,
                            drawn,
                            judged,
                            true,
                            tenta_device::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS,
                            function,
                        )
                        .is_err()
                        {
                            return Status::INVALID;
                        }
                        finish(
                            out,
                            executor::backend().verify_speculative(
                                executable, &seat, &planned, &kinds, &params, &proposals, words,
                                records, drawn, judged,
                            ),
                        )
                    })
                })
            })
        });
        match answered {
            Some(Some(Some(Some(status)))) => status,
            _ => Status::INVALID,
        }
    })
}

/// **ABI 46 group 42 `draft_sampled`**: `draft` under a draw, each proposal record holding the drafter's candidates and the
/// token drawn from them.
extern "C" fn draft_sampled(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    last_token: u32,
    params: *const SamplingParams,
    proposals: MutSliceRepr<tenta_device::plugin::repr::DraftProposalRepr>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let (Ok(seat), Ok(params)) = (read(seat), read(params)) else {
            return Status::INVALID;
        };
        if tenta_device::plugin::repr::admit_draft_sampled(&params, proposals.len).is_err()
            || !ffi::can_write(out)
        {
            return Status::INVALID;
        }
        match ffi::with_out_values(proposals, |into| {
            executor::backend().draft_sampled(executable, &seat, last_token, &params, into)
        }) {
            Some(result) => finish(out, result),
            None => Status::INVALID,
        }
    })
}

fn sampled_rows_table() -> tenta_device::plugin::api::SampledRowsApi {
    tenta_device::plugin::api::SampledRowsApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::SampledRowsApi>(),
        step_sampled: Some(step_sampled),
        verify_sampled: Some(verify_sampled),
        verify_speculative: Some(verify_speculative),
        draft_sampled: Some(draft_sampled),
    }
}

/// **ABI 20 group 22 `commit_verified`**: each named seat keeps a prefix of its verified rows.
extern "C" fn commit_verified(
    seat: *const SeatContextRepr,
    commits: SliceRepr<CommitVerifiedRepr>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        let Ok(commits) = core_ffi::read_slice(GroupFunction::CommitVerified, commits) else {
            return Status::INVALID;
        };
        let mut planned = Vec::with_capacity(commits.len());
        for commit in &commits {
            if commit.admit().is_err() {
                return Status::INVALID;
            }
            planned.push((commit.slot, commit.kept));
        }
        answering(out, || executor::backend().commit_verified(&seat, &planned))
    })
}

/// **ABI 20 group 22 `attach_drafter`**: the MTP head the second context's model carries is lent
/// to the target the first names; a drafter context whose model handle is null detaches.
extern "C" fn attach_drafter(
    target: *const SeatContextRepr,
    drafter: *const SeatContextRepr,
) -> Status {
    guard(|| {
        let (Ok(target), Ok(drafter)) = (read(target), read(drafter)) else {
            return Status::INVALID;
        };
        finish_unit(executor::backend().attach_drafter(&target, &drafter))
    })
}

/// **ABI 20 group 22 `draft`**: up to `tokens.len` tokens following `last_token` on a seat that is
/// not verify-pending; the seat is not changed.
extern "C" fn draft(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    last_token: u32,
    tokens: MutSliceRepr<u32>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        match ffi::with_out_tokens(tokens, |into| {
            executor::backend().draft(executable, &seat, last_token, into)
        }) {
            Some(result) => finish(out, result),
            None => Status::INVALID,
        }
    })
}

/// The speculative verify group (ABI 20 group 22): `verify_rows` and `commit_verified`, and, since
/// the model's own MTP head runs beside the hybrid engine (TF-P02-096 S4a), `attach_drafter` and
/// `draft`.
#[must_use]
pub fn speculative_verify_table() -> SpeculativeVerifyApi {
    SpeculativeVerifyApi {
        struct_size: std::mem::size_of::<SpeculativeVerifyApi>(),
        verify_rows: Some(verify_rows),
        commit_verified: Some(commit_verified),
        attach_drafter: Some(attach_drafter),
        draft: Some(draft),
        verify_call_rows: Some(verify_call_rows),
        let_go_drafting: Some(let_go_drafting),
        hold_drafting: Some(hold_drafting),
    }
}

/// **ABI 92 `hold_drafting`**: no record moves, whatever is asked (`AppleBackend::hold_drafting`).
extern "C" fn hold_drafting(seat: *const SeatContextRepr, held: u32, out: *mut u64) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        if held > 1 {
            return Status::INVALID;
        }
        finish(out, executor::chain_backend().hold_drafting(&seat))
    })
}

/// **ABI 86 `let_go_drafting`**: the host's gate let the seat's request go (`AppleBackend::let_go_drafting`). The word
/// marks the seat and moves nothing on the device, so it takes the state as it stands (`chain_backend`): no chained round
/// is settled for it, and it never waits on, or answers `BUSY` for, a round still waiting for its side rows (the review of
/// `8bdb5ba7b`).
extern "C" fn let_go_drafting(seat: *const SeatContextRepr) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        finish_unit(executor::chain_backend().let_go_drafting(&seat))
    })
}

/// **ABI 84 `verify_call_rows`**: zero, the default rows a verify call takes, for a workspace the executor admits as every
/// group 22 word's (`AppleBackend::verify_call_rows`).
extern "C" fn verify_call_rows(workspace: *const SeatContextRepr, out: *mut u64) -> Status {
    guard(|| {
        let Ok(workspace) = read(workspace) else {
            return Status::INVALID;
        };
        if workspace.slot != 0 {
            return Status::INVALID;
        }
        answering(out, || executor::backend().verify_call_rows(&workspace))
    })
}

/// **The ADR-0038 step word** (group 17): one decode step per named seat, each row into the
/// caller's own `f32` storage, complete on return.
extern "C" fn step_rows(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<BatchedStepRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    presence: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        let Ok(steps) = core_ffi::read_slice(GroupFunction::StepRows, steps) else {
            return Status::INVALID;
        };
        let Ok(destinations) = core_ffi::read_slice(GroupFunction::StepRows, rows) else {
            return Status::INVALID;
        };
        // Checked before the effect, as `decode_batched` checks it: a pointer found unwritable
        // after the seats moved leaves an effect the caller was never told of.
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(Some(status)) = ffi::with_out_rows(&destinations, |words| {
            ffi::with_out_slice(presence, |marks| {
                finish(
                    out,
                    executor::backend().step_rows(executable, &seat, &steps, words, marks),
                )
            })
        }) else {
            return Status::INVALID;
        };
        status
    })
}

/// Reports the Metal registry ID of the device an open handle belongs to (ADR-0031, ABI 29). A
/// null or misaligned `out` answers `INVALID` before the executor is asked anything.
extern "C" fn get_opened_device_identity(
    device: DeviceHandle,
    out: *mut OpenedDeviceIdentityReport,
) -> Status {
    guard(|| answering(out, || executor::backend().opened_device_identity(device)))
}

fn opened_device_identity_table() -> OpenedDeviceIdentityApi {
    OpenedDeviceIdentityApi {
        struct_size: std::mem::size_of::<OpenedDeviceIdentityApi>(),
        get_opened_device_identity: Some(get_opened_device_identity),
    }
}

fn model_step_rows_table() -> ModelStepRowsApi {
    ModelStepRowsApi {
        struct_size: std::mem::size_of::<ModelStepRowsApi>(),
        step_rows: Some(step_rows),
    }
}

fn speech_window_table() -> tenta_device::plugin::api::SpeechWindowApi {
    tenta_device::plugin::api::SpeechWindowApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::SpeechWindowApi>(),
        encode_features: Some(encode_features),
        get_cross_region: Some(get_cross_region),
        drop_cross: Some(drop_cross),
    }
}

/// **ABI 38 group 36 `attach_tower`**: slot `s` of the hybrid text model the first context names
/// takes image rows from slot `s` of the vision tower the second names; a tower context whose model
/// handle is null detaches.
extern "C" fn attach_tower(text: *const SeatContextRepr, tower: *const SeatContextRepr) -> Status {
    guard(|| {
        let (Ok(text), Ok(tower)) = (read(text), read(tower)) else {
            return Status::INVALID;
        };
        finish_unit(executor::backend().attach_tower(&text, &tower))
    })
}

// ---- the tensor graph group (ABI 18 group 21, ADR-0045) --------------------------------------

extern "C" fn begin_graph_load(
    device: DeviceHandle,
    context: *const ModelLoadContextRepr,
    artifact: *const ArtifactRepr,
    load: *const tenta_device::plugin::repr::GraphLoadRepr,
    out: *mut tenta_device::plugin::repr::GraphLoadAnswerRepr,
) -> Status {
    use tenta_device::plugin::repr::GraphPortRepr;
    guard(|| {
        let function = GroupFunction::BeginGraphLoad;
        // A phase that serves no new work answers before the arguments are read.
        if let Err(refusal) = executor::backend().admit_call(function) {
            return refusal.refused();
        }
        let (Ok(context), Ok(artifact), Ok(load)) = (read(context), read(artifact), read(load))
        else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Ok(bytes) = core_ffi::read_artifact_bytes(function, &artifact) else {
            return Status::INVALID;
        };
        let max = tenta_device::plugin::graph::GRAPH_MAX_PORTS;
        let ports = |slice: SliceRepr<GraphPortRepr>| {
            core_ffi::with_slice_bounded(function, slice, max, |ports| Ok(ports.to_vec()))
        };
        let (Ok(inputs), Ok(outputs)) = (ports(load.inputs), ports(load.outputs)) else {
            return Status::INVALID;
        };
        match executor::backend().begin_graph(
            device,
            &context,
            &artifact.hash,
            bytes,
            &load,
            &inputs,
            &outputs,
        ) {
            Ok(value) => answer(out, value),
            Err(refusal) => refusal.refused(),
        }
    })
}

extern "C" fn run_graph(
    seat: *const SeatContextRepr,
    requests: SliceRepr<tenta_device::plugin::repr::GraphRequestRepr>,
    out: *mut u64,
) -> Status {
    use crate::graph_host::MetalGraphError;
    guard(|| {
        // A phase that serves no new work answers before the arguments are read.
        if let Err(refusal) = executor::backend().admit_call(GroupFunction::RunGraph) {
            return refusal.refused();
        }
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        if seat.admit(GroupFunction::RunGraph).is_err() || !ffi::can_write(out) {
            return Status::INVALID;
        }
        let mut backend = executor::backend();
        let Some(max) = backend.graph_max_requests(&seat) else {
            return Status::INVALID;
        };
        let outcome = ffi::with_graph_requests(requests, max, |lent| {
            let mut ios: Vec<&mut crate::graph_host::MetalRequestIo<'_>> =
                lent.iter_mut().map(|request| &mut request.io).collect();
            let answers = backend.run_graph(&seat, &mut ios)?;
            for (request, rows) in lent.iter_mut().zip(&answers) {
                if !request.answer(rows) {
                    return Err(MetalGraphError::Invalid("answer"));
                }
            }
            Ok(answers.len() as u64)
        });
        match outcome {
            None => Status::INVALID,
            Some(Err(refusal)) => refusal.refused(),
            Some(Ok(count)) => answer(out, count),
        }
    })
}

// ---- graph calls in flight (ABI 67 group 47, ADR-0013 amendment of 2026-12-01) ------------------

/// `enqueue_graph` (function 630): the call admitted as `run_graph` admits it, committed and kept under `ticket`.
extern "C" fn enqueue_graph(
    seat: *const SeatContextRepr,
    requests: SliceRepr<tenta_device::plugin::repr::GraphRequestRepr>,
    ticket: u64,
) -> Status {
    guard(|| {
        // A phase that serves no new work answers before the arguments are read.
        if let Err(refusal) = executor::backend().admit_call(GroupFunction::EnqueueGraph) {
            return refusal.refused();
        }
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        if seat.admit(GroupFunction::EnqueueGraph).is_err() {
            return Status::INVALID;
        }
        let mut backend = executor::backend();
        let Some(max) = backend.graph_max_requests(&seat) else {
            return Status::INVALID;
        };
        let outcome = ffi::with_graph_requests(requests, max, |lent| {
            let mut ios: Vec<&mut crate::graph_host::MetalRequestIo<'_>> =
                lent.iter_mut().map(|request| &mut request.io).collect();
            backend.enqueue_graph(&seat, &mut ios, ticket)
        });
        match outcome {
            None => Status::INVALID,
            Some(Err(refusal)) => refusal.refused(),
            Some(Ok(())) => Status::OK,
        }
    })
}

/// `poll_graph` (function 631): whether the call is finished, with no wait; the ticket stays live.
extern "C" fn poll_graph(
    seat: *const SeatContextRepr,
    ticket: u64,
    out: *mut tenta_device::plugin::repr::StepStateRepr,
) -> Status {
    use tenta_device::plugin::repr::StepStateRepr;
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        if seat.admit(GroupFunction::PollGraph).is_err() || !ffi::can_write(out) {
            return Status::INVALID;
        }
        match executor::backend().poll_graph(&seat, ticket) {
            Ok(None) => answer(out, StepStateRepr::pending()),
            Ok(Some(true)) => answer(out, StepStateRepr::done()),
            // a command buffer that failed: the collect answers the refusal of a device that failed a run
            Ok(Some(false)) => answer(out, StepStateRepr::failed(Status::DEVICE_LOST.0)),
            Err(refusal) => refusal.refused(),
        }
    })
}

/// `collect_graph` (function 632): waits for the call and writes its outputs as `run_graph` would, then retires the
/// ticket; requests that do not match the call are refused and leave it live.
extern "C" fn collect_graph(
    seat: *const SeatContextRepr,
    ticket: u64,
    requests: SliceRepr<tenta_device::plugin::repr::GraphRequestRepr>,
    out: *mut u64,
) -> Status {
    use crate::graph_host::MetalGraphError;
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        if seat.admit(GroupFunction::CollectGraph).is_err() || !ffi::can_write(out) {
            return Status::INVALID;
        }
        let mut backend = executor::backend();
        let Some(max) = backend.graph_max_requests(&seat) else {
            return Status::INVALID;
        };
        let outcome = ffi::with_graph_requests(requests, max, |lent| {
            let mut ios: Vec<&mut crate::graph_host::MetalRequestIo<'_>> =
                lent.iter_mut().map(|request| &mut request.io).collect();
            let answers = backend.collect_graph(&seat, ticket, &mut ios)?;
            for (request, rows) in lent.iter_mut().zip(&answers) {
                if !request.answer(rows) {
                    return Err(MetalGraphError::Invalid("answer"));
                }
            }
            Ok(answers.len() as u64)
        });
        match outcome {
            None => Status::INVALID,
            Some(Err(refusal)) => refusal.refused(),
            Some(Ok(count)) => answer(out, count),
        }
    })
}

/// **Group 47, graph calls in flight** (ABI 67), present because `capability::capabilities` declares
/// `tensor_graph_async`.
pub(crate) fn tensor_graph_async_table() -> tenta_device::plugin::api::TensorGraphAsyncApi {
    tenta_device::plugin::api::TensorGraphAsyncApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::TensorGraphAsyncApi>(),
        enqueue_graph: Some(enqueue_graph),
        poll_graph: Some(poll_graph),
        collect_graph: Some(collect_graph),
    }
}

/// **Group 21, tensor graph** (ADR-0045), present because `capability::capabilities` declares
/// `tensor_graph`.
pub fn tensor_graph_table() -> tenta_device::plugin::api::TensorGraphApi {
    tenta_device::plugin::api::TensorGraphApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::TensorGraphApi>(),
        begin_graph_load: Some(begin_graph_load),
        run_graph: Some(run_graph),
    }
}

// ABI 36 group 35 (ADR-0064): asynchronous steps. The tickets are the executor's
// ([`crate::executor::AppleBackend::enqueue_step_rows`]); these are the C words.

/// `enqueue_step_rows` (function 510).
extern "C" fn enqueue_step_rows(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<BatchedStepRepr>,
    ticket: u64,
) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        let Ok(steps) = core_ffi::read_slice(GroupFunction::EnqueueStepRows, steps) else {
            return Status::INVALID;
        };
        if steps.is_empty() {
            return Status::INVALID;
        }
        match executor::backend().enqueue_step_rows(executable, &seat, &steps, ticket) {
            Ok(()) => Status::OK,
            Err(status) => status,
        }
    })
}

/// `enqueue_encode_features` (function 511).
extern "C" fn enqueue_encode_features(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    window: *const tenta_device::plugin::repr::FeatureWindowRepr,
    ticket: u64,
) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        let Some(window) = ffi::read_in(window) else {
            return Status::INVALID;
        };
        // a queued window carries no cut budget (ABI 91)
        if window.admit().is_err() || window.cut_ms() != 0 {
            return Status::INVALID;
        }
        let Ok(values) = core_ffi::read_slice(GroupFunction::EncodeFeatures, window.frames_data)
        else {
            return Status::INVALID;
        };
        let input = tenta_device::plugin::repr::FeatureWindowInput {
            bins: window.bins,
            frames: window.frames,
            values: &values,
            flags: window.flags,
            grid_width: window.grid_width,
            grid_height: window.grid_height,
        };
        match executor::backend().enqueue_encode_features(executable, &seat, &input, ticket) {
            Ok(()) => Status::OK,
            Err(status) => status,
        }
    })
}

/// `poll_step` (function 512): never waits and never retires the ticket.
extern "C" fn poll_step(
    executable: ExecutableHandle,
    ticket: u64,
    out: *mut tenta_device::plugin::repr::StepStateRepr,
) -> Status {
    use tenta_device::plugin::repr::StepStateRepr;
    use tenta_pool_runtime::tickets::StepPoll as AppleStepPoll;
    guard_beside_a_round(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let state = match executor::poll_step(executable, ticket) {
            Err(status) => return status,
            Ok(AppleStepPoll::Pending) => StepStateRepr::pending(),
            Ok(AppleStepPoll::Done) => StepStateRepr::done(),
            Ok(AppleStepPoll::Failed(status)) => StepStateRepr::failed(status.0),
        };
        answer(out, state)
    })
}

/// `collect_step` (function 513): writes the rows and presence bytes of `step_rows` (or an
/// encode's cross positions, with no destinations), then retires the ticket. A destination of the
/// wrong shape is refused and leaves the ticket live.
extern "C" fn collect_step(
    executable: ExecutableHandle,
    ticket: u64,
    rows: SliceRepr<MutSliceRepr<f32>>,
    presence: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    guard(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Ok(destinations) = core_ffi::read_slice(GroupFunction::CollectStep, rows) else {
            return Status::INVALID;
        };
        let collected = if destinations.is_empty() && presence.len == 0 {
            executor::collect_step(executable, ticket, &mut [], &mut [])
        } else {
            let Some(Some(collected)) = ffi::with_out_rows(&destinations, |words| {
                ffi::with_out_slice(presence, |marks| {
                    executor::collect_step(executable, ticket, words, marks)
                })
            }) else {
                return Status::INVALID;
            };
            collected
        };
        match collected {
            Ok(delivered) => answer(out, delivered),
            Err(status) => status,
        }
    })
}

/// The group's four words.
#[must_use]
pub fn async_step_table() -> tenta_device::plugin::api::AsyncStepApi {
    tenta_device::plugin::api::AsyncStepApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::AsyncStepApi>(),
        enqueue_step_rows: Some(enqueue_step_rows),
        enqueue_encode_features: Some(enqueue_encode_features),
        poll_step: Some(poll_step),
        collect_step: Some(collect_step),
    }
}

/// `enqueue_step_greedy` (function 570, ABI 44 group 41): a greedy decode round left on the device behind the one
/// before it (`executor::chained_words`). Every refusal has no effect.
extern "C" fn enqueue_step_greedy(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<tenta_device::plugin::repr::ChainedStepRepr>,
    ticket: u64,
) -> Status {
    guard_beside_a_round(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        let Ok(steps) = core_ffi::read_slice(GroupFunction::EnqueueStepGreedy, steps) else {
            return Status::INVALID;
        };
        if steps.is_empty() {
            return Status::INVALID;
        }
        // the round leaves the rounds before it on the device: the one lock taken as it stands
        match executor::chain_backend().enqueue_step_greedy(executable, &seat, &steps, ticket) {
            Ok(()) => Status::OK,
            Err(status) => status,
        }
    })
}

/// `collect_step_greedy` (function 571): waits for the oldest round of the model and writes one pick a step, then
/// retires the ticket. A destination of the wrong shape is refused and leaves the ticket live.
extern "C" fn collect_step_greedy(
    executable: ExecutableHandle,
    ticket: u64,
    answers: MutSliceRepr<tenta_device::plugin::repr::GreedyPickRepr>,
    out: *mut u64,
) -> Status {
    guard_beside_a_round(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(collected) = ffi::with_out_values(answers, |records| {
            executor::chain_backend().collect_step_greedy(executable, ticket, records)
        }) else {
            return Status::INVALID;
        };
        match collected {
            Ok(delivered) => answer(out, delivered),
            Err(status) => status,
        }
    })
}

/// Group 41's words; chained sampled picks (ABI 70) are not computed here (`chained-sampled` undeclared).
fn chained_greedy_table() -> tenta_device::plugin::api::ChainedGreedyApi {
    tenta_device::plugin::api::ChainedGreedyApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::ChainedGreedyApi>(),
        enqueue_step_greedy: Some(enqueue_step_greedy),
        collect_step_greedy: Some(collect_step_greedy),
        enqueue_step_picks: None,
        collect_step_picks: None,
    }
}

fn shared_graph_weights_table() -> tenta_device::plugin::api::SharedGraphWeightsApi {
    tenta_device::plugin::api::SharedGraphWeightsApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::SharedGraphWeightsApi>(),
        share_graph_weights: Some(share_graph_weights),
    }
}

/// Group 37 (ABI 39): a graph load that has written nothing reads the weights span of a sealed
/// graph model of the same device.
extern "C" fn share_graph_weights(
    load: ModelLoadHandle,
    from: ModelHandle,
    context: *const ModelLoadContextRepr,
) -> Status {
    guard(|| {
        // A phase that serves no new work answers before the arguments are read.
        if let Err(refusal) = executor::backend().admit_call(GroupFunction::ShareGraphWeights) {
            return refusal.refused();
        }
        let Ok(context) = read(context) else {
            return Status::INVALID;
        };
        graph_unit(executor::backend().share_graph_weights(load, from, &context))
    })
}

/// **ABI 78 group 50 `stage_side_rows`**: the host's n-gram table rows of the next step word, read through the device
/// crate's one reader and kept by the Metal Stream program; every other model refuses them with nothing kept.
extern "C" fn stage_side_rows(
    seat: *const SeatContextRepr,
    rows: *const tenta_device::plugin::repr::StepSideRowsRepr,
) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        let Some(rows) = ffi::read_step_side_rows(rows) else {
            return Status::INVALID;
        };
        finish_unit(executor::backend().stage_side_rows(&seat, rows))
    })
}

/// **ABI 79 group 50 `stage_side_rows_behind`**: the side rows of a chained round already on the device, waiting there for
/// them before its first n-gram layer; run on the plugin's state as it stands (settling would wait on that round).
extern "C" fn stage_side_rows_behind(
    seat: *const SeatContextRepr,
    ticket: u64,
    rows: *const tenta_device::plugin::repr::StepSideRowsRepr,
) -> Status {
    guard_beside_a_round(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        let Some(rows) = ffi::read_step_side_rows(rows) else {
            return Status::INVALID;
        };
        match executor::chain_backend().stage_side_rows_behind(&seat, ticket, &rows) {
            Ok(()) => Status::OK,
            Err(status) => status,
        }
    })
}

fn step_side_rows_table() -> tenta_device::plugin::api::StepSideRowsApi {
    tenta_device::plugin::api::StepSideRowsApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::StepSideRowsApi>(),
        stage_side_rows: Some(stage_side_rows),
        stage_side_rows_behind: Some(stage_side_rows_behind),
    }
}

fn tower_attachment_table() -> tenta_device::plugin::api::TowerAttachmentApi {
    tenta_device::plugin::api::TowerAttachmentApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::TowerAttachmentApi>(),
        attach_tower: Some(attach_tower),
    }
}

/// Tests: the `get_voice`, `get_refusal_reason`, `acquire_seat` and `get_seat_supply` words themselves, for the
/// calls the host's own admission refuses before the backend.
#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
#[allow(clippy::type_complexity)]
pub(crate) fn words_for_tests() -> (
    extern "C" fn(
        ModelHandle,
        *const ModelLoadContextRepr,
        *mut tenta_device::plugin::repr::VoiceInfoRepr,
    ) -> Status,
    extern "C" fn(DeviceHandle, *mut tenta_device::plugin::repr::RefusalReasonRepr) -> Status,
    extern "C" fn(
        *const SeatContextRepr,
        *mut tenta_device::plugin::repr::SeatAcquireRepr,
    ) -> Status,
    extern "C" fn(
        *const SeatContextRepr,
        *mut tenta_device::plugin::repr::SeatSupplyRepr,
    ) -> Status,
) {
    (get_voice, get_refusal_reason, acquire_seat, get_seat_supply)
}

/// Tests: the `synthesize` word itself, for a request the host's own admission would refuse before the backend.
#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub(crate) fn synthesize_word() -> extern "C" fn(
    ModelHandle,
    *const ModelLoadContextRepr,
    *const tenta_device::plugin::repr::SynthesisRequestRepr,
    MutSliceRepr<f32>,
    *mut u64,
) -> Status {
    synthesize
}

fn speech_synthesis_table() -> tenta_device::plugin::api::SpeechSynthesisApi {
    tenta_device::plugin::api::SpeechSynthesisApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::SpeechSynthesisApi>(),
        get_voice: Some(get_voice),
        synthesize: Some(synthesize),
    }
}

fn model_encode_table() -> ModelEncodeApi {
    ModelEncodeApi {
        struct_size: std::mem::size_of::<ModelEncodeApi>(),
        encode: Some(encode),
    }
}

/// Everything this plugin offers: core and telemetry, which are always present, and memory,
/// queues/events, placement capabilities and the model artifact load group — the four a device
/// with unified memory admits through [`crate::capability::declared_predicates`]. Fixed, not
/// derived from any declaration: where there is no such device the registry refuses these tables,
/// which is the point.
///
/// **Present since TF-P02-077 Q9:** group 19, weight streaming on one memory (`crate::tiers`).
///
/// **Present since TF-P02-077 slice S2:** groups 15 (seats over one shared pool; every prefix word
/// a miss) and 16 (serving support).
///
/// Group 20 (`encode`, ADR-0043) runs the verified Nemotron and Gemma Q8 encoder shapes.
///
/// **Present since TF-P02-096:** group 22, speculative verification (`verify_rows`, `commit_verified`).
///
/// **Present since 2026-10-25:** group 17, `step_rows` (ADR-0038): the batched pass of
/// `decode_batched`, each row into the caller's own storage.
///
/// **Present since TF-P02-081:** group 32, the speech window (ADR-0060): the Whisper encoder's
/// product kept in the seat.
///
/// **Present since TF-P02-082:** group 34, speech synthesis (ADR-0013 amendment of 2026-11-01): a
/// Piper voice sealed as a `piper-vits` model, run by `get_voice` and `synthesize`.
///
/// **Present since TF-P02-104:** group 36, tower attachment (ADR-0065): a Qwen3-VL tower's rows
/// into the hybrid text model's image pads.
///
/// **Present:** group 21, the tensor graph (ADR-0045: `begin_graph_load`, `run_graph` over
/// [`crate::graph_engine`]); group 31, batched prefill (ADR-0058); group 33, greedy rows
/// (ADR-0063: `step_greedy`, `prefill_greedy`, `verify_greedy` answering the pick of a row); group
/// 35, async step (ADR-0064); and group 37, shared graph weights. Each is declared in
/// [`crate::capability::apple_capabilities`] and checked against this table by
/// `the_declaration_and_the_offered_groups_are_one_statement`.
#[must_use]
/// `get_refusal_reason`: why the last load, open or execution of the device was refused (`NONE` when nothing was).
extern "C" fn get_refusal_reason(
    device: DeviceHandle,
    out: *mut tenta_device::plugin::repr::RefusalReasonRepr,
) -> Status {
    guard_a_query(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        if let Err(refusal) = executor::backend().device_is_open(device) {
            return refusal.status();
        }
        answer(out, crate::reason::last(device.0.raw))
    })
}

/// `acquire_seat`: the lowest seat id nobody holds with what it needs, or `OK` with the pool that could not give.
extern "C" fn acquire_seat(
    workspace: *const SeatContextRepr,
    out: *mut tenta_device::plugin::repr::SeatAcquireRepr,
) -> Status {
    guard(|| {
        let Ok(workspace) = read(workspace) else {
            return Status::INVALID;
        };
        answering(out, || executor::backend().acquire_seat(&workspace))
    })
}

/// `retire_seat`: gives a taken seat back; `INVALID` for one nobody took, `BUSY` while it holds blocks.
extern "C" fn retire_seat(seat: *const SeatContextRepr) -> Status {
    guard(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        finish_unit(executor::backend().retire_seat(&seat))
    })
}

/// `get_seat_supply`: how many more seats `acquire_seat` could take, the id range's bound and a seat's cost (advisory).
extern "C" fn get_seat_supply(
    workspace: *const SeatContextRepr,
    out: *mut tenta_device::plugin::repr::SeatSupplyRepr,
) -> Status {
    guard_a_query(|| {
        let Ok(workspace) = read(workspace) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        // (a bare status: the supply is advisory and leaves the previous record, an exhausted acquire's)
        match executor::backend().get_seat_supply(&workspace) {
            Ok(supply) => answer(out, supply),
            Err(refusal) => refusal.status(),
        }
    })
}

/// **The seat-lifecycle group (ABI 41, group 38)**.
fn seat_lifecycle_table() -> tenta_device::plugin::api::SeatLifecycleApi {
    tenta_device::plugin::api::SeatLifecycleApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::SeatLifecycleApi>(),
        acquire_seat: Some(acquire_seat),
        retire_seat: Some(retire_seat),
        get_seat_supply: Some(get_seat_supply),
        // no `seat-pin` yet (ABI 53): the backend orders its own moves
        pin_seat: None,
        // ABI 56: null until this backend spills a seat on the host's word
        spill_seat: None,
    }
}

// ---- seat images (ABI 49 group 43) ------------------------------------------------------------

/// `export_seat`: a query answers a seat image's length, a read one window of it, straight from the seat.
extern "C" fn export_seat(
    image: *const tenta_device::plugin::repr::SeatImageRepr,
    destination: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let Ok(image) = read(image) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        // A query's destination is empty, which `with_out_slice` refuses as a descriptor.
        if destination.len == 0 {
            return finish(out, executor::backend().export_seat(&image, &mut []));
        }
        ffi::with_out_slice(destination, |bytes| {
            finish(out, executor::backend().export_seat(&image, bytes))
        })
        .unwrap_or(Status::INVALID)
    })
}

/// `import_seat`: one window, in order, of a seat image written into the seat it names.
extern "C" fn import_seat(
    image: *const tenta_device::plugin::repr::SeatImageRepr,
    source: SliceRepr<u8>,
    out: *mut tenta_device::plugin::repr::SeatImageAnswerRepr,
) -> Status {
    guard(|| {
        let Ok(image) = read(image) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Ok(bytes) = core_ffi::read_slice(GroupFunction::ImportSeat, source) else {
            return Status::INVALID;
        };
        finish(out, executor::backend().import_seat(&image, &bytes))
    })
}

/// `get_seat_image_limits`: the window, the largest image and what a seat of the model can move.
extern "C" fn get_seat_image_limits(
    workspace: *const SeatContextRepr,
    out: *mut tenta_device::plugin::repr::SeatImageLimitsRepr,
) -> Status {
    guard(|| {
        let Ok(workspace) = read(workspace) else {
            return Status::INVALID;
        };
        answering(out, || {
            executor::backend().get_seat_image_limits(&workspace)
        })
    })
}

/// **The seat-image group (ABI 49, group 43)**: a seat's context moved out and back in windows, for
/// the dense engine by block-aligned ranges and for the hybrid engine whole.
fn seat_image_table() -> tenta_device::plugin::api::SeatImageApi {
    tenta_device::plugin::api::SeatImageApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::SeatImageApi>(),
        export_seat: Some(export_seat),
        import_seat: Some(import_seat),
        get_seat_image_limits: Some(get_seat_image_limits),
    }
}

// ---- asynchronous transfers (ABI 54 group 44, ADR-0069 step 3) --------------------------------

/// Reads a group 44 word's workspace (`slot` zero).
fn transfer_workspace(workspace: *const SeatContextRepr) -> Result<SeatContextRepr, Status> {
    let workspace = read(workspace)?;
    if workspace.slot != 0 {
        return Err(Status::INVALID);
    }
    Ok(workspace)
}

/// The segments a move names.
type Segments = SliceRepr<tenta_device::plugin::repr::TransferSegmentRepr>;

/// A move's segments, bounded before a descriptor is copied.
fn transfer_segments(
    function: GroupFunction,
    segments: Segments,
) -> Result<Vec<tenta_device::plugin::repr::TransferSegmentRepr>, Status> {
    const MOST: usize = tenta_device::plugin::repr::TRANSFER_MAX_SEGMENTS as usize;
    core_ffi::with_slice_bounded(function, segments, MOST, |borrowed| Ok(borrowed.to_vec()))
        .map_err(|_| Status::INVALID)
}

/// `register_region`: the region is the host's memory, kept past the call until it is unregistered (the group's
/// region rule), so it is handed on as an admitted region of whole pages rather than lent for the call.
extern "C" fn register_region(
    workspace: *const SeatContextRepr,
    region: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    guard(|| {
        let Ok(workspace) = transfer_workspace(workspace) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(region) =
            ffi::HostRegion::admitted(region, executor::transfer_async_words::TRANSFER_PAGE_BYTES)
        else {
            return Status::INVALID;
        };
        let grant = executor::transfer_async_words::AppleRegionGrant::new(region);
        finish(out, executor::backend().register_region(&workspace, grant))
    })
}

/// `unregister_region`.
extern "C" fn unregister_region(workspace: *const SeatContextRepr, region: u64) -> Status {
    guard(|| {
        let Ok(workspace) = transfer_workspace(workspace) else {
            return Status::INVALID;
        };
        finish_unit(executor::backend().unregister_region(&workspace, region))
    })
}

fn enqueue_prefix(
    function: GroupFunction,
    transfer: *const tenta_device::plugin::repr::PrefixTransferRepr,
    segments: Segments,
    ticket: u64,
) -> Status {
    let Ok(transfer) = read(transfer) else {
        return Status::INVALID;
    };
    let Ok(segments) = transfer_segments(function, segments) else {
        return Status::INVALID;
    };
    let mut backend = executor::backend();
    finish_unit(if function == GroupFunction::EnqueueExportPrefix {
        backend.enqueue_export_prefix(&transfer, &segments, ticket)
    } else {
        backend.enqueue_import_prefix(&transfer, &segments, ticket)
    })
}

/// `enqueue_export_prefix`: a held handle's image, or a window of it, copied into the segments at once.
extern "C" fn enqueue_export_prefix(
    transfer: *const tenta_device::plugin::repr::PrefixTransferRepr,
    segments: Segments,
    ticket: u64,
) -> Status {
    guard(|| {
        enqueue_prefix(
            GroupFunction::EnqueueExportPrefix,
            transfer,
            segments,
            ticket,
        )
    })
}

/// `enqueue_import_prefix`: an image, or a window of it, written into an empty seat at once.
extern "C" fn enqueue_import_prefix(
    transfer: *const tenta_device::plugin::repr::PrefixTransferRepr,
    segments: Segments,
    ticket: u64,
) -> Status {
    guard(|| {
        enqueue_prefix(
            GroupFunction::EnqueueImportPrefix,
            transfer,
            segments,
            ticket,
        )
    })
}

fn enqueue_seat(
    function: GroupFunction,
    image: *const tenta_device::plugin::repr::SeatImageRepr,
    segments: Segments,
    ticket: u64,
) -> Status {
    let Ok(image) = read(image) else {
        return Status::INVALID;
    };
    let Ok(segments) = transfer_segments(function, segments) else {
        return Status::INVALID;
    };
    let mut backend = executor::backend();
    finish_unit(if function == GroupFunction::EnqueueExportSeat {
        backend.enqueue_export_seat(&image, &segments, ticket)
    } else {
        backend.enqueue_import_seat(&image, &segments, ticket)
    })
}

/// `enqueue_export_seat`: a seat's image, or a window of a chain, copied at once.
extern "C" fn enqueue_export_seat(
    image: *const tenta_device::plugin::repr::SeatImageRepr,
    segments: Segments,
    ticket: u64,
) -> Status {
    guard(|| enqueue_seat(GroupFunction::EnqueueExportSeat, image, segments, ticket))
}

/// `enqueue_import_seat`: a window of a seat image written into the seat at once.
extern "C" fn enqueue_import_seat(
    image: *const tenta_device::plugin::repr::SeatImageRepr,
    segments: Segments,
    ticket: u64,
) -> Status {
    guard(|| enqueue_seat(GroupFunction::EnqueueImportSeat, image, segments, ticket))
}

/// `poll_transfer`.
extern "C" fn poll_transfer(
    workspace: *const SeatContextRepr,
    ticket: u64,
    out: *mut tenta_device::plugin::repr::TransferStateRepr,
) -> Status {
    guard(|| {
        let Ok(workspace) = transfer_workspace(workspace) else {
            return Status::INVALID;
        };
        answering(out, || {
            executor::backend().poll_transfer(&workspace, ticket)
        })
    })
}

/// `cancel_transfer`.
extern "C" fn cancel_transfer(workspace: *const SeatContextRepr, ticket: u64) -> Status {
    guard(|| {
        let Ok(workspace) = transfer_workspace(workspace) else {
            return Status::INVALID;
        };
        finish_unit(executor::backend().cancel_transfer(&workspace, ticket))
    })
}

/// `collect_transfer`.
extern "C" fn collect_transfer(
    workspace: *const SeatContextRepr,
    ticket: u64,
    out: *mut tenta_device::plugin::repr::TransferAnswerRepr,
) -> Status {
    guard(|| {
        let Ok(workspace) = transfer_workspace(workspace) else {
            return Status::INVALID;
        };
        answering(out, || {
            executor::backend().collect_transfer(&workspace, ticket)
        })
    })
}

/// `get_transfer_async_limits`.
extern "C" fn get_transfer_async_limits(
    workspace: *const SeatContextRepr,
    out: *mut tenta_device::plugin::repr::TransferAsyncLimitsRepr,
) -> Status {
    guard(|| {
        let Ok(workspace) = transfer_workspace(workspace) else {
            return Status::INVALID;
        };
        answering(out, || {
            executor::backend().get_transfer_async_limits(&workspace)
        })
    })
}

/// **The asynchronous transfer group (ABI 54, group 44)**: group 30's and 43's images moved between the shared-storage
/// caches and host regions the host registered, every copy done inside the word that enqueues it.
fn prefix_transfer_async_table() -> tenta_device::plugin::api::PrefixTransferAsyncApi {
    tenta_device::plugin::api::PrefixTransferAsyncApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::PrefixTransferAsyncApi>(),
        register_region: Some(register_region),
        unregister_region: Some(unregister_region),
        enqueue_export_prefix: Some(enqueue_export_prefix),
        enqueue_import_prefix: Some(enqueue_import_prefix),
        enqueue_export_seat: Some(enqueue_export_seat),
        enqueue_import_seat: Some(enqueue_import_seat),
        poll_transfer: Some(poll_transfer),
        cancel_transfer: Some(cancel_transfer),
        collect_transfer: Some(collect_transfer),
        get_transfer_async_limits: Some(get_transfer_async_limits),
    }
}

/// **The disk-directory group (ABI 66, group 46)**: present on a device with one memory, the directory a load's own
/// unnamed disk files are made in (the key/value disk tier's, plan role `kv-disk-store`).
#[must_use]
pub fn disk_directory_table() -> tenta_device::plugin::api::DiskDirectoryApi {
    tenta_device::plugin::api::DiskDirectoryApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::DiskDirectoryApi>(),
        set_disk_directory: Some(set_disk_directory),
    }
}

/// **The refusal-reason group (ABI 42, group 39)**.
fn refusal_reason_table() -> tenta_device::plugin::api::RefusalReasonApi {
    tenta_device::plugin::api::RefusalReasonApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::RefusalReasonApi>(),
        get_refusal_reason: Some(get_refusal_reason),
    }
}

pub fn tables() -> PluginTables {
    PluginTables {
        memory: OptionalApiTable::present(memory_table()),
        queues_events: OptionalApiTable::present(queues_table()),
        placement_capabilities: OptionalApiTable::present(placement_capabilities_table()),
        model_artifact_load: OptionalApiTable::present(model_table()),
        executable: OptionalApiTable::present(executable_table()),
        weight_streaming: OptionalApiTable::present(weight_streaming_table()),
        model_execution_state: OptionalApiTable::present(model_execution_state_table()),
        serving_support: OptionalApiTable::present(serving_support_table()),
        opened_device_identity: OptionalApiTable::present(opened_device_identity_table()),
        model_step_rows: OptionalApiTable::present(model_step_rows_table()),
        model_encode: OptionalApiTable::present(model_encode_table()),
        batched_prefill: OptionalApiTable::present(batched_prefill_table()),
        prompt_chunk_run: OptionalApiTable::present(prompt_chunk_run_table()),
        greedy_rows: OptionalApiTable::present(greedy_rows_table()),
        sampled_rows: OptionalApiTable::present(sampled_rows_table()),
        speculative_verify: OptionalApiTable::present(speculative_verify_table()),
        cache_sharing: OptionalApiTable::present(cache_sharing_table()),
        recurrent_snapshots: OptionalApiTable::present(recurrent_snapshots_table()),
        prefix_transfer: OptionalApiTable::present(prefix_transfer_table()),
        compute_precision: OptionalApiTable::present(compute_precision_table()),
        speech_window: OptionalApiTable::present(speech_window_table()),
        speech_synthesis: OptionalApiTable::present(speech_synthesis_table()),
        async_step: OptionalApiTable::present(async_step_table()),
        chained_greedy: OptionalApiTable::present(chained_greedy_table()),
        tower_attachment: OptionalApiTable::present(tower_attachment_table()),
        shared_graph_weights: OptionalApiTable::present(shared_graph_weights_table()),
        tensor_graph: OptionalApiTable::present(tensor_graph_table()),
        tensor_graph_async: OptionalApiTable::present(tensor_graph_async_table()),
        refusal_reason: OptionalApiTable::present(refusal_reason_table()),
        seat_lifecycle: OptionalApiTable::present(seat_lifecycle_table()),
        seat_image: OptionalApiTable::present(seat_image_table()),
        prefix_transfer_async: OptionalApiTable::present(prefix_transfer_async_table()),
        disk_directory: OptionalApiTable::present(disk_directory_table()),
        step_side_rows: OptionalApiTable::present(step_side_rows_table()),
        speech_patches: OptionalApiTable::present(speech_patches_table()),
        ..PluginTables::minimal(core_table(), telemetry_table())
    }
}
