// =============================================================================
// File: model_tables.rs
// Description: The `extern "C"` surface of the NVIDIA plugin's model groups: executable (4), model artifact load
//              (13), model execution state (15), serving support (16) and step rows (17). Each function is a
//              guard, pointer checks and a call into `models.rs` (with the device state of `executor.rs` where a
//              word touches an allocation or a submission).
// Example: let table = model_tables::model_artifact_load_table();
// =============================================================================

use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use crate::plugin::executor::{self, ExecutionStart, ModelDevice};
use crate::plugin::ffi;
use crate::plugin::graph;
use crate::plugin::models::{models, on_served, on_served_observing};
use tenta_device::plugin::api::{
    BindInfoRepr, CacheSharingApi, ExecutableApi, ExecuteInfoRepr, ExecuteResultRepr,
    ModelArtifactLoadApi, ModelExecutionStateApi, ModelStepRowsApi, RecurrentSnapshotsApi,
    RefusalReasonApi, SeatLifecycleApi, ServingSupportApi, SharedGraphWeightsApi,
    SpeculativeVerifyApi, TensorGraphApi,
};
use tenta_device::plugin::ffi as core_ffi;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    ArtifactRepr, BatchedStepRepr, CommitVerifiedRepr, ContentHashRepr, DraftProposalRepr,
    ExecutableHandle, GreedyPickRepr, ModelArtifactLoadCapabilityRepr, ModelHandle,
    ModelLoadContextRepr, ModelLoadHandle, ModelLoadWorkspacePairRepr, ModelSnapshotRepr,
    MutSliceRepr, PlacementLedgerRepr, PlacementReportRepr, PrefixContextRepr, PrefixHoldingRepr,
    PrefixShareRepr, ProfileRefRepr, RefusalReasonRepr, SampledPickRepr, SamplingParamsRepr,
    SeatAcquireRepr, SeatCapacityRepr, SeatContextRepr, SeatReservationRepr, SeatSupplyRepr,
    SliceRepr, SnapshotStoreRepr, SourceOperationContext, SourceParentEndpoint,
    SpeculativePickRepr, VerifyRunRepr, WorkspaceCapacityRepr, WorkspaceHandle,
    WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;

fn read<T: Copy>(pointer: *const T) -> Result<T, Status> {
    ffi::read_in(pointer).ok_or(Status::INVALID)
}

fn answer<T>(out: *mut T, value: T) -> Status {
    if ffi::write_out(out, value) {
        Status::OK
    } else {
        Status::INVALID
    }
}

fn finish<T>(out: *mut T, result: NvidiaResult<T>) -> Status {
    match result {
        Ok(value) => answer(out, value),
        Err(refusal) => refusal.cross(),
    }
}

fn finish_unit(result: NvidiaResult<()>) -> Status {
    match result {
        Ok(()) => Status::OK,
        Err(refusal) => refusal.cross(),
    }
}

fn answering<T>(out: *mut T, body: impl FnOnce() -> NvidiaResult<T>) -> Status {
    if !ffi::can_write(out) {
        return Status::INVALID;
    }
    finish(out, body())
}

/// The device a `DeviceHandle`-keyed word names.
fn device_of(
    device: tenta_device::plugin::repr::DeviceHandle,
    function: GroupFunction,
) -> NvidiaResult<ModelDevice> {
    executor::backend().model_device(device, function)
}

/// Refuses a call the lifecycle no longer admits.
pub(super) fn admitted(function: GroupFunction) -> NvidiaResult<()> {
    executor::backend().admit_function(function)
}

// ---- group 13 -------------------------------------------------------------------------------------

extern "C" fn install_source_parent(
    device: tenta_device::plugin::repr::DeviceHandle,
    endpoint: *const SourceParentEndpoint,
    context: *const SourceOperationContext,
) -> Status {
    crate::plugin::reason::word(|| {
        let (Ok(endpoint), Ok(context)) = (read(endpoint), read(context)) else {
            return Status::INVALID;
        };
        finish_unit(
            device_of(device, GroupFunction::InstallSourceParent)
                .and_then(|dev| models().install_source_parent(&dev, &endpoint, &context)),
        )
    })
}

extern "C" fn get_model_load_capability(
    device: tenta_device::plugin::repr::DeviceHandle,
    profile: *const ProfileRefRepr,
    source_context: *const SourceOperationContext,
    out: *mut ModelArtifactLoadCapabilityRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let (Ok(profile), Ok(context)) = (read(profile), read(source_context)) else {
            return Status::INVALID;
        };
        answering(out, || {
            let dev = device_of(device, GroupFunction::GetModelLoadCapability)?;
            models().model_load_capability(&dev, &profile, &context)
        })
    })
}

extern "C" fn begin_model_load(
    device: tenta_device::plugin::repr::DeviceHandle,
    context: *const ModelLoadContextRepr,
    artifact: *const ArtifactRepr,
    snapshot: *const ModelSnapshotRepr,
    policy: *const WorkspacePolicyRepr,
    out: *mut ModelLoadWorkspacePairRepr,
) -> Status {
    crate::plugin::reason::word(|| {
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
            let dev = device_of(device, GroupFunction::BeginModelLoad)?;
            models().begin_model_load(&dev, &context, manifest, artifact.hash, &snapshot, &policy)
        })
    })
}

extern "C" fn write_model_chunk(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    component: u32,
    offset: u64,
    source: SliceRepr<u8>,
    chunk_hash: ContentHashRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(context) = read(context) else {
            return Status::INVALID;
        };
        let ceiling =
            usize::try_from(ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES).unwrap_or(0);
        core_ffi::with_slice_bounded(GroupFunction::WriteModelChunk, source, ceiling, |bytes| {
            if graph::is_graph_handle(load.0.raw) {
                return Ok(graph::write_chunk(
                    load,
                    &context,
                    component,
                    offset,
                    bytes,
                    &chunk_hash,
                )
                .map_or_else(|refusal| refusal.cross(), |()| Status::OK));
            }
            let mut state = models();
            let result = admitted(GroupFunction::WriteModelChunk)
                .and_then(|()| state.device_of_load(load))
                .and_then(|dev| {
                    state.write_model_chunk(
                        &dev,
                        load,
                        &context,
                        (component, offset, bytes, chunk_hash),
                    )
                });
            Ok(finish_unit(result))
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
    crate::plugin::reason::word(|| {
        let Ok(context) = read(context) else {
            return Status::INVALID;
        };
        if graph::is_graph_handle(load.0.raw) {
            return if ffi::can_write(out) {
                match graph::seal(load, workspace, &context) {
                    Ok(model) => answer(out, model),
                    Err(refusal) => refusal.cross(),
                }
            } else {
                Status::INVALID
            };
        }
        answering(out, || {
            admitted(GroupFunction::SealModel)?;
            let mut state = models();
            let dev = state.device_of_load(load)?;
            let sealed = state.seal_model(&dev, load, workspace, &context);
            match &sealed {
                Ok(_) => crate::plugin::card::say_card_held(&dev.card, "seal"),
                Err(refusal) => eprintln!("tenta-backend-nvidia seal_model refused: {refusal}"),
            }
            sealed
        })
    })
}

extern "C" fn abort_model_load(
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    context: *const ModelLoadContextRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(context) = read(context) else {
            return Status::INVALID;
        };
        if graph::is_graph_handle(load.0.raw) {
            return graph::abort(load, workspace, &context)
                .map_or_else(|refusal| refusal.cross(), |()| Status::OK);
        }
        finish_unit((|| {
            admitted(GroupFunction::AbortModelLoad)?;
            let mut state = models();
            let dev = state.device_of_load(load)?;
            state.abort_model_load(&dev, load, workspace, &context)
        })())
    })
}

extern "C" fn release_model(model: ModelHandle, context: *const ModelLoadContextRepr) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(context) = read(context) else {
            return Status::INVALID;
        };
        if graph::is_graph_handle(model.0.raw) {
            return graph::release_model(model, &context)
                .map_or_else(|refusal| refusal.cross(), |()| Status::OK);
        }
        finish_unit((|| {
            admitted(GroupFunction::ReleaseModel)?;
            let retired = {
                let mut state = models();
                let dev = state.device_of_model(model)?;
                state.release_model(&dev, model, &context)?
            };
            if let Some(served) = retired {
                served.retire();
            }
            Ok(())
        })())
    })
}

extern "C" fn attach_workspace(
    model: ModelHandle,
    _context: *const ModelLoadContextRepr,
    _policy: *const WorkspacePolicyRepr,
    out: *mut WorkspaceHandle,
) -> Status {
    // ADR-0045: a graph has exactly the one workspace `begin_graph_load` opened.
    if graph::is_graph_handle(model.0.raw) {
        return Status::UNSUPPORTED;
    }
    crate::plugin::reason::word(|| answering(out, || models().attach_workspace()))
}

extern "C" fn get_workspace_capacity(
    workspace: WorkspaceHandle,
    context: *const ModelLoadContextRepr,
    out: *mut WorkspaceCapacityRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(context) = read(context) else {
            return Status::INVALID;
        };
        // ADR-0045: a graph workspace's size is its answered arena, and nothing else is reported.
        if graph::is_workspace(workspace) {
            return Status::UNSUPPORTED;
        }
        answering(out, || {
            admitted(GroupFunction::GetWorkspaceCapacity)?;
            let (mut capacity, sealed) = {
                let state = models();
                let dev = state.device_of_workspace(workspace)?;
                state.workspace_capacity(&dev, workspace, &context)?
            };
            // a sealed encoder answers the longest input its engine takes (one pass, or what its pool holds), so the host
            // refuses a longer one by name before the encode word
            if let Some(sealed) = sealed {
                let encodes = sealed.with_word(
                    crate::plugin::models::word_settle(GroupFunction::GetWorkspaceCapacity),
                    |served| Ok(served.encode_window().0),
                )?;
                capacity.served_window =
                    crate::plugin::models::served_window_of(capacity.served_window, encodes);
            }
            Ok(capacity)
        })
    })
}

extern "C" fn release_workspace(
    workspace: WorkspaceHandle,
    context: *const ModelLoadContextRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(context) = read(context) else {
            return Status::INVALID;
        };
        if graph::is_workspace(workspace) {
            return graph::release_workspace(workspace, &context)
                .map_or_else(|refusal| refusal.cross(), |()| Status::OK);
        }
        finish_unit((|| {
            admitted(GroupFunction::ReleaseWorkspace)?;
            let mut state = models();
            let dev = state.device_of_workspace(workspace)?;
            state.release_workspace(&dev, workspace, &context)
        })())
    })
}

/// The model artifact load group, complete: ten functions, none null.
#[must_use]
pub(crate) fn model_artifact_load_table() -> ModelArtifactLoadApi {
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

// ---- group 21 (ABI 18, ADR-0045; TF-P02-080 NV-2) ------------------------------------------------

extern "C" fn begin_graph_load(
    device: tenta_device::plugin::repr::DeviceHandle,
    context: *const ModelLoadContextRepr,
    artifact: *const ArtifactRepr,
    load: *const tenta_device::plugin::repr::GraphLoadRepr,
    out: *mut tenta_device::plugin::repr::GraphLoadAnswerRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let function = GroupFunction::BeginGraphLoad;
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
        let ports = |slice: SliceRepr<tenta_device::plugin::repr::GraphPortRepr>| {
            core_ffi::with_slice_bounded(function, slice, max, |ports| Ok(ports.to_vec()))
        };
        let (Ok(inputs), Ok(outputs)) = (ports(load.inputs), ports(load.outputs)) else {
            return Status::INVALID;
        };
        let dev = match device_of(device, function) {
            Ok(dev) => dev,
            Err(refusal) => return refusal.cross(),
        };
        match graph::begin(
            &dev,
            &context,
            &artifact.hash,
            bytes,
            &load,
            &inputs,
            &outputs,
        ) {
            Ok(value) => answer(out, value),
            Err(refusal) => refusal.cross(),
        }
    })
}

extern "C" fn run_graph(
    seat: *const SeatContextRepr,
    requests: SliceRepr<tenta_device::plugin::repr::GraphRequestRepr>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        if seat.admit(GroupFunction::RunGraph).is_err() || !ffi::can_write(out) {
            return Status::INVALID;
        }
        let mut claimed = match graph::claim(&seat) {
            Ok(claimed) => claimed,
            Err(refusal) => return refusal.cross(),
        };
        let max = claimed.max_requests() as usize;
        // The seat goes back whatever happens, a panic included; a batch whose completion was not proven fences the
        // load as it goes back.
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ffi::with_graph_requests(requests, max, |lent| {
                let mut ios: Vec<&mut graph::NvidiaRequestIo<'_>> =
                    lent.iter_mut().map(|request| &mut request.io).collect();
                let answers = graph::run(&mut claimed, &mut ios)?;
                for (request, rows) in lent.iter_mut().zip(&answers) {
                    if !request.answer(rows) {
                        return Err(graph::NvidiaGraphError::Invalid("answer"));
                    }
                }
                Ok(answers.len() as u64)
            })
        }));
        graph::unclaim(claimed);
        match outcome {
            Err(_) => Status::PANIC,
            Ok(None) => Status::INVALID,
            Ok(Some(Err(refusal))) => refusal.cross(),
            Ok(Some(Ok(count))) => answer(out, count),
        }
    })
}

/// **Group 47's enqueue** (ABI 67): the call is queued on its seats' streams and answered without a wait
/// ([`graph::enqueue`]). A refused call leaves nothing in flight.
extern "C" fn enqueue_graph(
    seat: *const SeatContextRepr,
    requests: SliceRepr<tenta_device::plugin::repr::GraphRequestRepr>,
    ticket: u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        if seat.admit(GroupFunction::EnqueueGraph).is_err() {
            return Status::INVALID;
        }
        let mut claimed = match graph::claim_for(&seat, GroupFunction::EnqueueGraph) {
            Ok(claimed) => claimed,
            Err(refusal) => return refusal.cross(),
        };
        let max = claimed.max_requests() as usize;
        // the seats go back whatever happens; a queue whose end was not proven fences the load as they go back
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ffi::with_graph_requests(requests, max, |lent| {
                let ios: Vec<&mut graph::NvidiaRequestIo<'_>> =
                    lent.iter_mut().map(|request| &mut request.io).collect();
                graph::enqueue(&mut claimed, ticket, &ios)
            })
        }));
        graph::unclaim(claimed);
        match outcome {
            Err(_) => Status::PANIC,
            Ok(None) => Status::INVALID,
            Ok(Some(Err(refusal))) => refusal.cross(),
            Ok(Some(Ok(()))) => Status::OK,
        }
    })
}

/// **Group 47's poll** (ABI 67): whether the call has finished, with no wait ([`graph::poll`]).
extern "C" fn poll_graph(
    seat: *const SeatContextRepr,
    ticket: u64,
    out: *mut tenta_device::plugin::repr::StepStateRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        if seat.admit(GroupFunction::PollGraph).is_err() || !ffi::can_write(out) {
            return Status::INVALID;
        }
        match graph::poll(&seat, ticket) {
            Ok(state) => answer(out, state),
            Err(refusal) => refusal.cross(),
        }
    })
}

/// **Group 47's collect** (ABI 67): waits for the call and writes its outputs as `run_graph` would ([`graph::collect`]); the ticket
/// is retired.
extern "C" fn collect_graph(
    seat: *const SeatContextRepr,
    ticket: u64,
    requests: SliceRepr<tenta_device::plugin::repr::GraphRequestRepr>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        if seat.admit(GroupFunction::CollectGraph).is_err() || !ffi::can_write(out) {
            return Status::INVALID;
        }
        let mut claimed = match graph::claim_for(&seat, GroupFunction::CollectGraph) {
            Ok(claimed) => claimed,
            Err(refusal) => return refusal.cross(),
        };
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ffi::with_graph_requests(
                requests,
                tenta_device::plugin::graph::GRAPH_MAX_REQUESTS as usize,
                |lent| {
                    let mut ios: Vec<&mut graph::NvidiaRequestIo<'_>> =
                        lent.iter_mut().map(|request| &mut request.io).collect();
                    let answers = graph::collect(&mut claimed, ticket, &mut ios)?;
                    for (request, rows) in lent.iter_mut().zip(&answers) {
                        if !request.answer(rows) {
                            return Err(graph::NvidiaGraphError::Invalid("answer"));
                        }
                    }
                    Ok(answers.len() as u64)
                },
            )
        }));
        graph::unclaim(claimed);
        match outcome {
            Err(_) => Status::PANIC,
            Ok(None) => Status::INVALID,
            Ok(Some(Err(refusal))) => refusal.cross(),
            Ok(Some(Ok(count))) => answer(out, count),
        }
    })
}

/// Group 47, graph calls in flight: present because [`crate::plugin::capability::nvidia_capabilities`] declares
/// `tensor_graph_async`.
#[must_use]
pub(crate) fn tensor_graph_async_table() -> tenta_device::plugin::api::TensorGraphAsyncApi {
    tenta_device::plugin::api::TensorGraphAsyncApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::TensorGraphAsyncApi>(),
        enqueue_graph: Some(enqueue_graph),
        poll_graph: Some(poll_graph),
        collect_graph: Some(collect_graph),
    }
}

/// Group 21, tensor graph: present because [`crate::plugin::capability::nvidia_capabilities`] declares
/// `tensor_graph`.
#[must_use]
pub(crate) fn tensor_graph_table() -> TensorGraphApi {
    TensorGraphApi {
        struct_size: std::mem::size_of::<TensorGraphApi>(),
        begin_graph_load: Some(begin_graph_load),
        run_graph: Some(run_graph),
    }
}

// ---- group 37 (ABI 39, ADR-0013 amendment of 2026-11-01) -----------------------------------------

extern "C" fn share_graph_weights(
    load: tenta_device::plugin::repr::ModelLoadHandle,
    from: tenta_device::plugin::repr::ModelHandle,
    context: *const ModelLoadContextRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(context) = read(context) else {
            return Status::INVALID;
        };
        graph::share_weights(load, from, &context)
            .map_or_else(|refusal| refusal.cross(), |()| Status::OK)
    })
}

/// Group 37, shared graph weights: present because [`crate::plugin::capability::nvidia_capabilities`] declares
/// `shared_graph_weights`.
#[must_use]
pub(crate) fn shared_graph_weights_table() -> SharedGraphWeightsApi {
    SharedGraphWeightsApi {
        struct_size: std::mem::size_of::<SharedGraphWeightsApi>(),
        share_graph_weights: Some(share_graph_weights),
    }
}

// ---- group 4 --------------------------------------------------------------------------------------

extern "C" fn compile_region(
    device: tenta_device::plugin::repr::DeviceHandle,
    source: *const ArtifactRepr,
    out: *mut ExecutableHandle,
) -> Status {
    crate::plugin::reason::word(|| {
        let Some(artifact) = ffi::read_in(source) else {
            return Status::INVALID;
        };
        answering(out, || {
            let dev = device_of(device, GroupFunction::CompileRegion)?;
            models().compile_region(&dev, artifact.hash == ContentHashRepr::ZERO, artifact.len)
        })
    })
}

extern "C" fn load_region(
    device: tenta_device::plugin::repr::DeviceHandle,
    source: *const ArtifactRepr,
    out: *mut ExecutableHandle,
) -> Status {
    compile_region(device, source, out)
}

/// Unloads an executable; a step in flight on its tickets is waited for and dropped, outside the map's lock.
fn unload(executable: ExecutableHandle) -> NvidiaResult<()> {
    let cells = {
        let mut state = models();
        let dev = state.device_of_executable(executable)?;
        state.unload_region(dev.generation, executable)?
    };
    for (key, cell) in cells {
        let _ = cell.with_unsettled(|served| {
            served.abandon_flight(key);
            Ok(())
        });
    }
    Ok(())
}

extern "C" fn unload_region(executable: ExecutableHandle) -> Status {
    crate::plugin::reason::word(|| {
        finish_unit((|| {
            admitted(GroupFunction::UnloadRegion)?;
            unload(executable)
        })())
    })
}

extern "C" fn get_binding_schema(
    executable: ExecutableHandle,
    out: *mut ContentHashRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        answering(out, || {
            use sha2::{Digest, Sha256};
            let state = models();
            state.device_of_executable(executable)?;
            let mut hasher = Sha256::new();
            hasher.update(executable.0.raw.to_le_bytes());
            hasher.update(b"nvidia-binding-schema");
            let mut address = ContentHashRepr::ZERO;
            address.digest = hasher.finalize().into();
            Ok(address)
        })
    })
}

extern "C" fn bind(executable: ExecutableHandle, info: *const BindInfoRepr) -> Status {
    crate::plugin::reason::word(|| {
        let Some(info) = ffi::read_in(info) else {
            return Status::INVALID;
        };
        let Ok(buffers) = core_ffi::read_slice(GroupFunction::Bind, info.allocations) else {
            return Status::INVALID;
        };
        finish_unit((|| {
            admitted(GroupFunction::Bind)?;
            let mut state = models();
            let dev = state.device_of_executable(executable)?;
            state.bind(dev.generation, executable, &info, &buffers, dev.security)
        })())
    })
}

extern "C" fn prepare_rebind(
    _executable: ExecutableHandle,
    _info: *const BindInfoRepr,
    _out: *mut ExecutableHandle,
) -> Status {
    Status::INVALID
}

extern "C" fn publish_rebind(
    _executable: ExecutableHandle,
    _candidate: ExecutableHandle,
) -> Status {
    Status::INVALID
}

extern "C" fn abort_rebind(_candidate: ExecutableHandle) -> Status {
    Status::INVALID
}

extern "C" fn invalidate_executable(executable: ExecutableHandle) -> Status {
    crate::plugin::reason::word(|| finish_unit(unload(executable)))
}

extern "C" fn execute(
    executable: ExecutableHandle,
    info: *const ExecuteInfoRepr,
    out: *mut ExecuteResultRepr,
) -> Status {
    crate::plugin::reason::word(|| {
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
        finish(
            out,
            run_execute(
                executable,
                &info,
                &preconditions,
                &contracts,
                &inputs,
                &outputs,
            ),
        )
    })
}

/// One `execute`: the payload read from the input window, the prefill run on the engine and the last row written
/// into the output window.
fn run_execute(
    executable: ExecutableHandle,
    info: &ExecuteInfoRepr,
    preconditions: &[tenta_device::plugin::repr::StateRepresentationRequirementRepr],
    contracts: &[ContentHashRepr],
    inputs: &[tenta_device::plugin::repr::ExecutionBufferRepr],
    outputs: &[tenta_device::plugin::repr::ExecutionBufferRepr],
) -> NvidiaResult<ExecuteResultRepr> {
    use tenta_device::plugin::repr::ExecutionBufferRepr;
    if preconditions.is_empty() || contracts.is_empty() {
        return Err(NvidiaRefusal::InvalidCall(
            "an execute without preconditions",
        ));
    }
    for buffer in inputs {
        if buffer.access != ExecutionBufferRepr::ACCESS_READ
            && buffer.access != ExecutionBufferRepr::ACCESS_READ_WRITE
        {
            return Err(NvidiaRefusal::MalformedStruct(
                "an input buffer that is not readable",
            ));
        }
    }
    let [output] = outputs else {
        return Err(NvidiaRefusal::InvalidCall("one output row"));
    };
    if output.access != ExecutionBufferRepr::ACCESS_WRITE
        && output.access != ExecutionBufferRepr::ACCESS_READ_WRITE
    {
        return Err(NvidiaRefusal::MalformedStruct(
            "an output buffer that is not writable",
        ));
    }
    let (dev, bound) = {
        let state = models();
        (
            state.device_of_executable(executable)?,
            state.binding_of(executable),
        )
    };
    let key = match executor::backend().begin_execution(dev.raw, &info.identity)? {
        ExecutionStart::Replay(event, written) => {
            return Ok(result_of(info, preconditions, event, written));
        }
        ExecutionStart::Fresh(key) => key,
    };
    let mut payload = Vec::new();
    {
        let backend = executor::backend();
        for buffer in inputs {
            payload.extend(backend.read_allocation_range(
                dev.raw,
                buffer.allocation,
                buffer.offset,
                usize::try_from(buffer.length).map_err(|_| NvidiaRefusal::TooLarge)?,
            )?);
        }
    }
    let output_bytes = usize::try_from(output.length).map_err(|_| NvidiaRefusal::TooLarge)?;
    let row = on_served(
        GroupFunction::Execute,
        |state| {
            let model = match bound {
                Some((model, _)) => model,
                None => state.the_one_model(dev.raw)?,
            };
            Ok((state.model_by_raw(model)?, ()))
        },
        |served, ()| served.execute_payload(bound.is_some(), &payload, output_bytes),
    )?;
    let bytes = f32_le_bytes(&row);
    let mut backend = executor::backend();
    backend.write_allocation_range(dev.raw, output.allocation, output.offset, &bytes)?;
    let event = backend.finish_execution(key, bytes.len() as u64);
    Ok(result_of(info, preconditions, event, bytes.len() as u64))
}

fn result_of(
    info: &ExecuteInfoRepr,
    preconditions: &[tenta_device::plugin::repr::StateRepresentationRequirementRepr],
    event: tenta_device::plugin::repr::EventHandle,
    written: u64,
) -> ExecuteResultRepr {
    ExecuteResultRepr {
        struct_size: std::mem::size_of::<ExecuteResultRepr>(),
        event,
        observed_submission_intent: info.identity.submission_intent,
        observed_precondition_digest: precondition_digest(preconditions),
        observed_security: info.identity.security,
        output_bytes_written: written,
    }
}

/// The digest of the preconditions an execute applied: SHA-256 over their fixed fields in order.
fn precondition_digest(
    preconditions: &[tenta_device::plugin::repr::StateRepresentationRequirementRepr],
) -> ContentHashRepr {
    tenta_device::plugin::conformance::precondition_digest(preconditions)
}

/// The executable group, complete: ten functions, none null (a rebind is refused).
#[must_use]
pub(crate) fn executable_table() -> ExecutableApi {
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

// ---- group 15 -------------------------------------------------------------------------------------

/// Resolves a seat context to its device, then runs `body` on the served model.
/// [`with_seat`] for a word that observes what the host's last collect left: a step in flight stays on the card.
fn with_seat_observing<T>(
    seat: &SeatContextRepr,
    function: GroupFunction,
    body: impl FnOnce(
        &mut crate::plugin::serving::ServedModel<crate::plugin::span::NvidiaResidentEngine>,
        &ModelDevice,
    ) -> NvidiaResult<T>,
) -> NvidiaResult<T> {
    admitted(function)?;
    on_served_observing(
        |state| {
            let dev = state.device_of_model(seat.model)?;
            Ok((state.served(&dev, seat, function)?, dev))
        },
        |served, dev| body(served, &dev),
    )
}

fn with_seat<T>(
    seat: &SeatContextRepr,
    function: GroupFunction,
    body: impl FnOnce(
        &mut crate::plugin::serving::ServedModel<crate::plugin::span::NvidiaResidentEngine>,
        &ModelDevice,
    ) -> NvidiaResult<T>,
) -> NvidiaResult<T> {
    admitted(function)?;
    let resolve = |state: &mut crate::plugin::models::Models| {
        let dev = state.device_of_model(seat.model)?;
        Ok((state.served(&dev, seat, function)?, dev))
    };
    on_served(function, resolve, |served, dev| body(served, &dev))
}

extern "C" fn bind_model(executable: ExecutableHandle, seat: *const SeatContextRepr) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        finish_unit((|| {
            admitted(GroupFunction::BindModel)?;
            let mut state = models();
            let dev = state.device_of_model(seat.model)?;
            state.bind_model(&dev, executable, &seat)
        })())
    })
}

extern "C" fn reserve_seat(
    seat: *const SeatContextRepr,
    positions: u64,
    out: *mut SeatReservationRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        answering(out, || {
            with_seat(&seat, GroupFunction::ReserveSeat, |served, _| {
                served.reserve_seat(seat.slot, positions)
            })
        })
    })
}

extern "C" fn truncate_seat(seat: *const SeatContextRepr, positions: u64, out: *mut u64) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        answering(out, || {
            with_seat(&seat, GroupFunction::TruncateSeat, |served, _| {
                served.truncate_seat(seat.slot, positions)
            })
        })
    })
}

extern "C" fn get_seat_capacity(
    seat: *const SeatContextRepr,
    capacity_out: *mut SeatCapacityRepr,
    placement_out: *mut PlacementReportRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        if !ffi::can_write(capacity_out) || !ffi::can_write(placement_out) {
            return Status::INVALID;
        }
        let pair = (|| {
            admitted(GroupFunction::GetSeatCapacity)?;
            on_served_observing(
                |state| {
                    let dev = state.device_of_model(seat.model)?;
                    let policy = state.policy_of(seat.workspace)?;
                    Ok((
                        state.served(&dev, &seat, GroupFunction::GetSeatCapacity)?,
                        policy,
                    ))
                },
                |served, policy| served.seat_capacity(seat.slot, &policy),
            )
        })();
        match pair {
            Ok((capacity, placement)) => {
                if !ffi::write_out(placement_out, placement) {
                    return Status::INVALID;
                }
                answer(capacity_out, capacity)
            }
            Err(refusal) => refusal.cross(),
        }
    })
}

/// One prefix word answering a miss: the seat admitted, zero answered.
fn prefix_miss<T: Default>(
    prefix: *const PrefixContextRepr,
    out: *mut T,
    function: GroupFunction,
) -> Status {
    let Ok(prefix) = read(prefix) else {
        return Status::INVALID;
    };
    answering(out, || {
        admitted(function)?;
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: prefix.security,
            device_incarnation: prefix.device_incarnation,
            model: prefix.model,
            workspace: prefix.workspace,
            slot: prefix.slot,
            waiting: 0,
        };
        on_served(
            function,
            |state| {
                let dev = state.device_of_model(prefix.model)?;
                Ok((state.served(&dev, &seat, function)?, ()))
            },
            |served, ()| served.prefix_miss(prefix.slot),
        )?;
        Ok(T::default())
    })
}

/// One group 16 word run against the model its prefix context names: the seat admitted, then `body` on the served
/// model, whose answer crosses through `out`.
fn prefix_word<T: Default>(
    prefix: *const PrefixContextRepr,
    out: *mut T,
    function: GroupFunction,
    body: impl FnOnce(
        &mut crate::plugin::serving::ServedModel<crate::plugin::span::NvidiaResidentEngine>,
        &PrefixContextRepr,
    ) -> NvidiaResult<T>,
) -> Status {
    let Ok(prefix) = read(prefix) else {
        return Status::INVALID;
    };
    answering(out, || {
        admitted(function)?;
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: prefix.security,
            device_incarnation: prefix.device_incarnation,
            model: prefix.model,
            workspace: prefix.workspace,
            slot: prefix.slot,
            waiting: 0,
        };
        on_served(
            function,
            |state| {
                let dev = state.device_of_model(prefix.model)?;
                Ok((state.served(&dev, &seat, function)?, ()))
            },
            |served, ()| body(served, &prefix),
        )
    })
}

/// **`park_prefix`**: the seat copied to host memory under the host's handle (ADR-0055); 1 landed, 0 a miss.
extern "C" fn park_prefix(prefix: *const PrefixContextRepr, out: *mut u32) -> Status {
    crate::plugin::reason::word(|| {
        prefix_word(prefix, out, GroupFunction::ParkPrefix, |served, prefix| {
            served
                .park_prefix(prefix.slot, prefix.positions, prefix.handle)
                .map(u32::from)
        })
    })
}

/// **`unpark_prefix`**: the copy written back into the empty seat; the positions it stands at, 0 a miss.
extern "C" fn unpark_prefix(prefix: *const PrefixContextRepr, out: *mut u64) -> Status {
    crate::plugin::reason::word(|| {
        prefix_word(
            prefix,
            out,
            GroupFunction::UnparkPrefix,
            |served, prefix| served.unpark_prefix(prefix.slot, prefix.handle),
        )
    })
}

/// **`drop_parked_prefix`**: the copy forgotten; 1 when this model held it.
extern "C" fn drop_parked_prefix(prefix: *const PrefixContextRepr, out: *mut u32) -> Status {
    crate::plugin::reason::word(|| {
        prefix_word(
            prefix,
            out,
            GroupFunction::DropParkedPrefix,
            |served, prefix| {
                served
                    .drop_parked_prefix(prefix.slot, prefix.handle)
                    .map(u32::from)
            },
        )
    })
}

extern "C" fn read_parked_prefix(
    prefix: *const PrefixContextRepr,
    _destination: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| prefix_miss(prefix, out, GroupFunction::ReadParkedPrefix))
}

extern "C" fn admit_parked_prefix(
    prefix: *const PrefixContextRepr,
    _bytes: SliceRepr<u8>,
    out: *mut u32,
) -> Status {
    crate::plugin::reason::word(|| prefix_miss(prefix, out, GroupFunction::AdmitParkedPrefix))
}

extern "C" fn restore_prefix_bytes(
    prefix: *const PrefixContextRepr,
    _bytes: SliceRepr<u8>,
    out: *mut u32,
) -> Status {
    crate::plugin::reason::word(|| prefix_miss(prefix, out, GroupFunction::RestorePrefixBytes))
}

extern "C" fn graft_prefix_bytes(
    prefix: *const PrefixContextRepr,
    _bytes: SliceRepr<u8>,
    out: *mut u32,
) -> Status {
    crate::plugin::reason::word(|| prefix_miss(prefix, out, GroupFunction::GraftPrefixBytes))
}

/// The little-endian bytes of `values`, written in one pass over a sized buffer (a logits row is a vocabulary of
/// `f32`; `flat_map(to_le_bytes).collect()` over a batch of them cost milliseconds a step).
fn f32_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = vec![0u8; values.len() * 4];
    for (chunk, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
        *chunk = value.to_le_bytes();
    }
    bytes
}

/// `body` over the served model of a batch, from the executable's binding and the seat's admission.
fn run_batch<T>(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    function: GroupFunction,
    body: impl FnOnce(
        &mut crate::plugin::serving::ServedModel<crate::plugin::span::NvidiaResidentEngine>,
    ) -> NvidiaResult<T>,
) -> NvidiaResult<T> {
    admitted(function)?;
    on_served(
        function,
        |state| {
            let dev = state.device_of_model(seat.model)?;
            state.admit_binding(executable, seat)?;
            Ok((state.served(&dev, seat, function)?, ()))
        },
        |served, ()| body(served),
    )
}

extern "C" fn decode_batched(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<BatchedStepRepr>,
    presence: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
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
            let result = (|| {
                let (dev, window) = {
                    let state = models();
                    let dev = state.device_of_executable(executable)?;
                    let window = state.output_window(dev.generation, executable)?;
                    (dev, window)
                };
                let length = usize::try_from(window.length).map_err(|_| NvidiaRefusal::TooLarge)?;
                let rows = run_batch(executable, &seat, GroupFunction::DecodeBatched, |served| {
                    served.decode_batched(&steps, marks, length)
                })?;
                let bytes = f32_le_bytes(&rows);
                executor::backend().write_allocation_range(
                    dev.raw,
                    window.allocation,
                    window.offset,
                    &bytes,
                )?;
                Ok(steps.len() as u64)
            })();
            finish(out, result)
        })
        .unwrap_or(Status::INVALID)
    })
}

extern "C" fn step_rows(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<BatchedStepRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    presence: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        let Ok(steps) = core_ffi::read_slice(GroupFunction::StepRows, steps) else {
            return Status::INVALID;
        };
        let Ok(destinations) = core_ffi::read_slice(GroupFunction::StepRows, rows) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(Some(status)) = ffi::with_out_rows(&destinations, |words| {
            ffi::with_out_slice(presence, |marks| {
                let result = (|| {
                    if words.len() != steps.len() {
                        return Err(NvidiaRefusal::InvalidCall("one destination a step"));
                    }
                    run_batch(executable, &seat, GroupFunction::StepRows, |served| {
                        served.decode_rows(&steps, marks, words)
                    })?;
                    Ok(steps.len() as u64)
                })();
                finish(out, result)
            })
        }) else {
            return Status::INVALID;
        };
        status
    })
}

extern "C" fn release_seat(seat: *const SeatContextRepr) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        finish_unit(with_seat(&seat, GroupFunction::ReleaseSeat, |served, _| {
            served.release_seat(seat.slot)
        }))
    })
}

/// The model execution state group, complete: thirteen functions, none null.
#[must_use]
pub(crate) fn model_execution_state_table() -> ModelExecutionStateApi {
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

// ---- group 50 -------------------------------------------------------------------------------------

/// **`stage_side_rows`** (ABI 78): the host's n-gram table rows of the next step word, read through the device crate's
/// one reader and kept by the stream engine; every other model refuses them.
extern "C" fn stage_side_rows(
    seat: *const SeatContextRepr,
    rows: *const tenta_device::plugin::repr::StepSideRowsRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        let Some(rows) = ffi::read_step_side_rows(rows) else {
            return Status::INVALID;
        };
        finish_unit(with_seat(
            &seat,
            GroupFunction::StageSideRows,
            |served, _| served.stage_side_rows(seat.slot, rows),
        ))
    })
}

/// **`stage_side_rows_behind`** (ABI 79): the side rows of the chained round of `ticket` that waits on the card for them,
/// staged on the model without settling it (a settle would wait on the very round the word releases).
extern "C" fn stage_side_rows_behind(
    seat: *const SeatContextRepr,
    ticket: u64,
    rows: *const tenta_device::plugin::repr::StepSideRowsRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        let Some(rows) = ffi::read_step_side_rows(rows) else {
            return Status::INVALID;
        };
        if seat.slot != 0 {
            return Status::INVALID;
        }
        finish_unit(with_seat_observing(
            &seat,
            GroupFunction::StageSideRowsBehind,
            |served, _| served.stage_side_rows_behind(ticket, &rows),
        ))
    })
}

/// The step side rows group (ABI 78, ABI 79): two words.
#[must_use]
pub(crate) fn step_side_rows_table() -> tenta_device::plugin::api::StepSideRowsApi {
    tenta_device::plugin::api::StepSideRowsApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::StepSideRowsApi>(),
        stage_side_rows: Some(stage_side_rows),
        stage_side_rows_behind: Some(stage_side_rows_behind),
    }
}

/// The step rows group: one word.
#[must_use]
pub(crate) fn model_step_rows_table() -> ModelStepRowsApi {
    ModelStepRowsApi {
        struct_size: std::mem::size_of::<ModelStepRowsApi>(),
        step_rows: Some(step_rows),
    }
}

// ---- group 16 -------------------------------------------------------------------------------------

extern "C" fn set_prefix_store_budget(seat: *const SeatContextRepr, bytes: u64) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        finish_unit(with_seat(
            &seat,
            GroupFunction::SetPrefixStoreBudget,
            |served, _| served.set_prefix_store_budget(seat.slot, bytes),
        ))
    })
}

extern "C" fn get_placement_ledger(
    seat: *const SeatContextRepr,
    out: *mut PlacementLedgerRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        answering(out, || {
            admitted(GroupFunction::GetPlacementLedger)?;
            let mut state = models();
            let dev = state.device_of_model(seat.model)?;
            let (shape, limits, weights, kv_e4m3, tower, state_bytes) =
                state.ledger_inputs(&dev, &seat)?;
            let report = crate::plugin::placement::report(
                &crate::plugin::card::CardFacts::of_card(&dev.card),
            )?;
            if state.runs_nano(&dev, &seat)? {
                // what its seats hold changes as they grow, so the engine answers
                drop(state);
                let ledger = with_seat(&seat, GroupFunction::GetPlacementLedger, |served, _| {
                    served.engine().rank_ledger(0)
                });
                return ledger?.ok_or(NvidiaRefusal::OutOfRange);
            }
            if tower {
                return crate::plugin::seats::tower_placement_ledger(
                    &shape,
                    &limits,
                    weights,
                    report.device_total,
                    report.device_free,
                );
            }
            crate::plugin::seats::placement_ledger_in(
                &shape,
                &limits,
                weights,
                report.device_total,
                report.device_free,
                kv_e4m3,
                state_bytes,
            )
        })
    })
}

extern "C" fn last_step_occupancy(seat: *const SeatContextRepr, out: *mut u64) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        answering(out, || {
            with_seat_observing(&seat, GroupFunction::LastStepOccupancy, |served, _| {
                served.last_step_occupancy(seat.slot)
            })
        })
    })
}

/// The serving support group, complete: three functions, none null.
#[must_use]
pub(crate) fn serving_support_table() -> ServingSupportApi {
    ServingSupportApi {
        struct_size: std::mem::size_of::<ServingSupportApi>(),
        set_prefix_store_budget: Some(set_prefix_store_budget),
        get_placement_ledger: Some(get_placement_ledger),
        last_step_occupancy: Some(last_step_occupancy),
    }
}

// ---- groups 28 and 29: prefix handles and their recurrent snapshots --------------------------------

/// The seat context a group 28 word's share names.
fn seat_of_share(share: &PrefixShareRepr) -> SeatContextRepr {
    SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: share.security,
        device_incarnation: share.device_incarnation,
        model: share.model,
        workspace: share.workspace,
        slot: share.slot,
        waiting: 0,
    }
}

/// Reads and admits a group 28 word's share.
fn share_in(
    share: *const PrefixShareRepr,
    function: GroupFunction,
) -> Result<PrefixShareRepr, Status> {
    let share = read(share)?;
    share.admit(function).map_err(|_| Status::INVALID)?;
    Ok(share)
}

extern "C" fn publish_prefix(share: *const PrefixShareRepr, out: *mut u32) -> Status {
    crate::plugin::reason::word(|| {
        let share = match share_in(share, GroupFunction::PublishPrefix) {
            Ok(share) => share,
            Err(status) => return status,
        };
        answering(out, || {
            with_seat(
                &seat_of_share(&share),
                GroupFunction::PublishPrefix,
                |served, _| served.publish_prefix(&share),
            )
        })
    })
}

extern "C" fn attach_prefix(share: *const PrefixShareRepr, out: *mut u64) -> Status {
    crate::plugin::reason::word(|| {
        let share = match share_in(share, GroupFunction::AttachPrefix) {
            Ok(share) => share,
            Err(status) => return status,
        };
        answering(out, || {
            with_seat(
                &seat_of_share(&share),
                GroupFunction::AttachPrefix,
                |served, _| served.attach_prefix(&share),
            )
        })
    })
}

extern "C" fn drop_prefix(share: *const PrefixShareRepr, out: *mut u32) -> Status {
    crate::plugin::reason::word(|| {
        let share = match share_in(share, GroupFunction::DropPrefix) {
            Ok(share) => share,
            Err(status) => return status,
        };
        answering(out, || {
            with_seat(
                &seat_of_share(&share),
                GroupFunction::DropPrefix,
                |served, _| served.drop_prefix(&share),
            )
        })
    })
}

extern "C" fn spill_prefix(share: *const PrefixShareRepr, blocks: u64, moved: *mut u64) -> Status {
    crate::plugin::reason::word(|| {
        let share = match share_in(share, GroupFunction::SpillPrefix) {
            Ok(share) => share,
            Err(status) => return status,
        };
        answering(moved, || {
            with_seat(
                &seat_of_share(&share),
                GroupFunction::SpillPrefix,
                |served, _| served.spill_prefix(&share, blocks),
            )
        })
    })
}

extern "C" fn get_prefix_holding(
    share: *const PrefixShareRepr,
    out: *mut PrefixHoldingRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let share = match share_in(share, GroupFunction::GetPrefixHolding) {
            Ok(share) => share,
            Err(status) => return status,
        };
        answering(out, || {
            with_seat_observing(
                &seat_of_share(&share),
                GroupFunction::GetPrefixHolding,
                |served, _| served.prefix_holding(&share),
            )
        })
    })
}

/// The cache sharing group, complete (ABI 26 group 28): four functions, none null.
#[must_use]
pub(crate) fn cache_sharing_table() -> CacheSharingApi {
    CacheSharingApi {
        struct_size: std::mem::size_of::<CacheSharingApi>(),
        publish_prefix: Some(publish_prefix),
        attach_prefix: Some(attach_prefix),
        drop_prefix: Some(drop_prefix),
        get_prefix_holding: Some(get_prefix_holding),
        spill_prefix: Some(spill_prefix),
    }
}

/// Reads and admits a group 30 word's transfer.
fn transfer_in(
    transfer: *const tenta_device::plugin::repr::PrefixTransferRepr,
    window: usize,
    function: GroupFunction,
) -> Result<tenta_device::plugin::repr::PrefixTransferRepr, Status> {
    let transfer = read(transfer)?;
    transfer
        .admit_window(function, window)
        .map_err(|_| Status::INVALID)?;
    Ok(transfer)
}

/// **ABI 28 group 30 `export_prefix`** (ADR-0054). A query's destination is empty, so it is lent as an empty slice
/// rather than through `ffi::with_out_slice`, which refuses an empty descriptor.
extern "C" fn export_prefix(
    transfer: *const tenta_device::plugin::repr::PrefixTransferRepr,
    destination: tenta_device::plugin::repr::MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let transfer = match transfer_in(transfer, destination.len, GroupFunction::ExportPrefix) {
            Ok(transfer) => transfer,
            Err(status) => return status,
        };
        // The answer's out-parameter is checked before the effect: a staging made and never reported is host
        // memory the caller was never told of.
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let seat = seat_of_share(&transfer.share);
        let run = |bytes: &mut [u8]| {
            finish(
                out,
                with_seat(&seat, GroupFunction::ExportPrefix, |served, _| {
                    served.export_prefix(&transfer, bytes)
                }),
            )
        };
        if destination.len == 0 {
            return run(&mut []);
        }
        ffi::with_out_slice(destination, run).unwrap_or(Status::INVALID)
    })
}

/// **ABI 28 group 30 `import_prefix`** (ADR-0054).
extern "C" fn import_prefix(
    transfer: *const tenta_device::plugin::repr::PrefixTransferRepr,
    source: tenta_device::plugin::repr::SliceRepr<u8>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let transfer = match transfer_in(transfer, source.len, GroupFunction::ImportPrefix) {
            Ok(transfer) => transfer,
            Err(status) => return status,
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let seat = seat_of_share(&transfer.share);
        ffi::with_in_slice(source, |bytes| {
            finish(
                out,
                with_seat(&seat, GroupFunction::ImportPrefix, |served, _| {
                    served.import_prefix(&transfer, bytes)
                }),
            )
        })
        .unwrap_or(Status::INVALID)
    })
}

/// The prefix-transfer group, complete (ABI 28 group 30): a published handle's transfer image read out in windows
/// and written back into an empty seat.
#[must_use]
pub(crate) fn prefix_transfer_table() -> tenta_device::plugin::api::PrefixTransferApi {
    tenta_device::plugin::api::PrefixTransferApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::PrefixTransferApi>(),
        export_prefix: Some(export_prefix),
        import_prefix: Some(import_prefix),
    }
}

// ---- group 43: seat images (ABI 49, ADR-0013 amendment of 2026-11-14) ---------------------------------------------

/// Reads and admits a group 43 transfer word.
fn seat_image_in(
    image: *const tenta_device::plugin::repr::SeatImageRepr,
    window: usize,
    function: GroupFunction,
) -> Result<tenta_device::plugin::repr::SeatImageRepr, Status> {
    let image = read(image)?;
    image
        .admit_window(function, window)
        .map_err(|_| Status::INVALID)?;
    Ok(image)
}

/// **ABI 49 group 43 `export_seat`**. A query's destination is empty, so it is lent as an empty slice rather than
/// through `ffi::with_out_slice`, which refuses an empty descriptor.
extern "C" fn export_seat(
    image: *const tenta_device::plugin::repr::SeatImageRepr,
    destination: tenta_device::plugin::repr::MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let image = match seat_image_in(image, destination.len, GroupFunction::ExportSeat) {
            Ok(image) => image,
            Err(status) => return status,
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let run = |bytes: &mut [u8]| {
            finish(
                out,
                with_seat(&image.seat, GroupFunction::ExportSeat, |served, _| {
                    served.export_seat(&image, bytes)
                }),
            )
        };
        if destination.len == 0 {
            return run(&mut []);
        }
        ffi::with_out_slice(destination, run).unwrap_or(Status::INVALID)
    })
}

/// **ABI 49 group 43 `import_seat`**.
extern "C" fn import_seat(
    image: *const tenta_device::plugin::repr::SeatImageRepr,
    source: tenta_device::plugin::repr::SliceRepr<u8>,
    out: *mut tenta_device::plugin::repr::SeatImageAnswerRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let image = match seat_image_in(image, source.len, GroupFunction::ImportSeat) {
            Ok(image) => image,
            Err(status) => return status,
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        ffi::with_in_slice(source, |bytes| {
            finish(
                out,
                with_seat(&image.seat, GroupFunction::ImportSeat, |served, _| {
                    served.import_seat(&image, bytes)
                }),
            )
        })
        .unwrap_or(Status::INVALID)
    })
}

/// **ABI 49 group 43 `get_seat_image_limits`**: the context names the workspace, `slot` zero.
extern "C" fn get_seat_image_limits(
    workspace: *const SeatContextRepr,
    out: *mut tenta_device::plugin::repr::SeatImageLimitsRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(workspace) else {
            return Status::INVALID;
        };
        if seat.slot != 0 {
            return Status::INVALID;
        }
        answering(out, || {
            with_seat_observing(&seat, GroupFunction::GetSeatImageLimits, |served, _| {
                served.seat_image_limits(seat.slot)
            })
        })
    })
}

/// The seat-image group, complete (ABI 49 group 43): a seat's context read out in windows and written back into a
/// seat standing at the range's start.
#[must_use]
pub(crate) fn seat_image_table() -> tenta_device::plugin::api::SeatImageApi {
    tenta_device::plugin::api::SeatImageApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::SeatImageApi>(),
        export_seat: Some(export_seat),
        import_seat: Some(import_seat),
        get_seat_image_limits: Some(get_seat_image_limits),
    }
}

// ---- group 44: asynchronous transfers (ABI 54, ADR-0069 step 3) ----------------------------------------------------

/// Reads a group 44 word's workspace (`slot` zero).
fn transfer_workspace(workspace: *const SeatContextRepr) -> Result<SeatContextRepr, Status> {
    let workspace = read(workspace)?;
    if workspace.slot != 0 {
        return Err(Status::INVALID);
    }
    Ok(workspace)
}

/// The segments a move names, bounded before a descriptor is copied.
type Segments =
    tenta_device::plugin::repr::SliceRepr<tenta_device::plugin::repr::TransferSegmentRepr>;

/// A move's segments, bounded before a descriptor is copied.
fn transfer_segments(
    function: GroupFunction,
    segments: Segments,
) -> Result<Vec<tenta_device::plugin::repr::TransferSegmentRepr>, Status> {
    const MOST: usize = tenta_device::plugin::repr::TRANSFER_MAX_SEGMENTS as usize;
    core_ffi::with_slice_bounded(function, segments, MOST, |borrowed| Ok(borrowed.to_vec()))
        .map_err(|_| Status::INVALID)
}

/// **Answers a poll's or a collect's value**, its group 39 record noted first (an import's miss or failure, handed
/// over once).
fn answer_with_record<T>(out: *mut T, result: NvidiaResult<(T, Option<NvidiaRefusal>)>) -> Status {
    finish(
        out,
        result.map(|(value, record)| {
            if let Some(record) = record {
                crate::plugin::reason::note(&record);
            }
            value
        }),
    )
}

/// **ABI 54 `register_region`**: the region is the host's memory, kept past the call until it is unregistered (the
/// group's region rule), so it is handed on as an admitted range rather than lent for the call.
extern "C" fn register_region(
    workspace: *const SeatContextRepr,
    region: tenta_device::plugin::repr::MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let workspace = match transfer_workspace(workspace) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let (address, bytes) = (region.ptr as u64, region.len as u64);
        let Some(range) = ffi::region_range(region) else {
            return Status::INVALID;
        };
        finish(
            out,
            with_seat(&workspace, GroupFunction::RegisterRegion, |served, _| {
                served.register_region((address, bytes, range))
            }),
        )
    })
}

/// **ABI 54 `unregister_region`**.
extern "C" fn unregister_region(workspace: *const SeatContextRepr, region: u64) -> Status {
    crate::plugin::reason::word(|| {
        let workspace = match transfer_workspace(workspace) {
            Ok(value) => value,
            Err(status) => return status,
        };
        finish_unit(with_seat(
            &workspace,
            GroupFunction::UnregisterRegion,
            |served, _| served.unregister_region(region),
        ))
    })
}

fn enqueue_prefix(
    function: GroupFunction,
    transfer: *const tenta_device::plugin::repr::PrefixTransferRepr,
    segments: Segments,
    ticket: u64,
) -> Status {
    let transfer = match read(transfer) {
        Ok(value) => value,
        Err(status) => return status,
    };
    let segments = match transfer_segments(function, segments) {
        Ok(value) => value,
        Err(status) => return status,
    };
    let seat = seat_of_share(&transfer.share);
    finish_unit(with_seat(&seat, function, |served, _| {
        if function == GroupFunction::EnqueueExportPrefix {
            served.enqueue_export_prefix(&transfer, &segments, ticket)
        } else {
            served.enqueue_import_prefix(&transfer, &segments, ticket)
        }
    }))
}

/// **ABI 54 `enqueue_export_prefix`**.
extern "C" fn enqueue_export_prefix(
    transfer: *const tenta_device::plugin::repr::PrefixTransferRepr,
    segments: Segments,
    ticket: u64,
) -> Status {
    crate::plugin::reason::word(|| {
        enqueue_prefix(
            GroupFunction::EnqueueExportPrefix,
            transfer,
            segments,
            ticket,
        )
    })
}

/// **ABI 54 `enqueue_import_prefix`**.
extern "C" fn enqueue_import_prefix(
    transfer: *const tenta_device::plugin::repr::PrefixTransferRepr,
    segments: Segments,
    ticket: u64,
) -> Status {
    crate::plugin::reason::word(|| {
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
    let image = match read(image) {
        Ok(value) => value,
        Err(status) => return status,
    };
    let segments = match transfer_segments(function, segments) {
        Ok(value) => value,
        Err(status) => return status,
    };
    finish_unit(with_seat(&image.seat, function, |served, _| {
        if function == GroupFunction::EnqueueExportSeat {
            served.enqueue_export_seat(&image, &segments, ticket)
        } else {
            served.enqueue_import_seat(&image, &segments, ticket)
        }
    }))
}

/// **ABI 54 `enqueue_export_seat`**.
extern "C" fn enqueue_export_seat(
    image: *const tenta_device::plugin::repr::SeatImageRepr,
    segments: Segments,
    ticket: u64,
) -> Status {
    crate::plugin::reason::word(|| {
        enqueue_seat(GroupFunction::EnqueueExportSeat, image, segments, ticket)
    })
}

/// **ABI 54 `enqueue_import_seat`**.
extern "C" fn enqueue_import_seat(
    image: *const tenta_device::plugin::repr::SeatImageRepr,
    segments: Segments,
    ticket: u64,
) -> Status {
    crate::plugin::reason::word(|| {
        enqueue_seat(GroupFunction::EnqueueImportSeat, image, segments, ticket)
    })
}

/// **ABI 54 `poll_transfer`**.
extern "C" fn poll_transfer(
    workspace: *const SeatContextRepr,
    ticket: u64,
    out: *mut tenta_device::plugin::repr::TransferStateRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let workspace = match transfer_workspace(workspace) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        answer_with_record(
            out,
            with_seat(&workspace, GroupFunction::PollTransfer, |served, _| {
                served.poll_transfer(ticket)
            }),
        )
    })
}

/// **ABI 54 `cancel_transfer`**.
extern "C" fn cancel_transfer(workspace: *const SeatContextRepr, ticket: u64) -> Status {
    crate::plugin::reason::word(|| {
        let workspace = match transfer_workspace(workspace) {
            Ok(value) => value,
            Err(status) => return status,
        };
        finish_unit(with_seat(
            &workspace,
            GroupFunction::CancelTransfer,
            |served, _| served.cancel_transfer(ticket),
        ))
    })
}

/// **ABI 54 `collect_transfer`**.
extern "C" fn collect_transfer(
    workspace: *const SeatContextRepr,
    ticket: u64,
    out: *mut tenta_device::plugin::repr::TransferAnswerRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let workspace = match transfer_workspace(workspace) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        answer_with_record(
            out,
            with_seat(&workspace, GroupFunction::CollectTransfer, |served, _| {
                served.collect_transfer(ticket)
            }),
        )
    })
}

/// **ABI 54 `get_transfer_async_limits`**.
extern "C" fn get_transfer_async_limits(
    workspace: *const SeatContextRepr,
    out: *mut tenta_device::plugin::repr::TransferAsyncLimitsRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let workspace = match transfer_workspace(workspace) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            with_seat_observing(
                &workspace,
                GroupFunction::GetTransferAsyncLimits,
                |served, _| Ok(served.transfer_async_limits()),
            )
        })
    })
}

/// The asynchronous transfer group, complete (ABI 54 group 44): images moved between the card and registered host
/// regions by the card's transfer stream, enqueued and collected.
#[must_use]
pub(crate) fn prefix_transfer_async_table() -> tenta_device::plugin::api::PrefixTransferAsyncApi {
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

extern "C" fn set_snapshot_budget(seat: *const SeatContextRepr, bytes: u64) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        finish_unit(with_seat(
            &seat,
            GroupFunction::SetSnapshotBudget,
            |served, _| served.set_snapshot_budget(seat.slot, bytes),
        ))
    })
}

extern "C" fn get_snapshot_store(
    seat: *const SeatContextRepr,
    out: *mut SnapshotStoreRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        answering(out, || {
            with_seat_observing(&seat, GroupFunction::GetSnapshotStore, |served, _| {
                served.snapshot_store(seat.slot)
            })
        })
    })
}

/// The recurrent snapshots group, complete (ABI 27 group 29): two functions, none null.
#[must_use]
pub(crate) fn recurrent_snapshots_table() -> RecurrentSnapshotsApi {
    RecurrentSnapshotsApi {
        struct_size: std::mem::size_of::<RecurrentSnapshotsApi>(),
        set_snapshot_budget: Some(set_snapshot_budget),
        get_snapshot_store: Some(get_snapshot_store),
    }
}

// ---- group 38: the seat lifecycle (ABI 41, ADR-0067) -----------------------------------------------

extern "C" fn acquire_seat(workspace: *const SeatContextRepr, out: *mut SeatAcquireRepr) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(workspace) else {
            return Status::INVALID;
        };
        if seat.slot != 0 {
            return Status::INVALID;
        }
        answering(out, || {
            with_seat(&seat, GroupFunction::AcquireSeat, |served, _| {
                served.acquire_seat()
            })
        })
    })
}

extern "C" fn retire_seat(seat: *const SeatContextRepr) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        finish_unit(with_seat(&seat, GroupFunction::RetireSeat, |served, _| {
            served.retire_seat(seat.slot)
        }))
    })
}

/// **ABI 53 group 38 `pin_seat`**: pins a seat (1) or lifts its pin (0); a pinned seat's blocks spill into the host store
/// only when no unpinned seat's can. Moves no bit; a word past 1 is refused.
extern "C" fn pin_seat(seat: *const SeatContextRepr, pinned: u32) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        if pinned > 1 {
            return Status::INVALID;
        }
        finish_unit(with_seat(&seat, GroupFunction::PinSeat, |served, _| {
            served.pin_seat(seat.slot, pinned == 1)
        }))
    })
}

/// **ABI 56 group 38 `spill_seat`**: spills at most `blocks` of the seat's oldest blocks into its model's host store on the
/// host's word, answering the blocks moved as room another workspace of the card can take ([`ServedModel::spill_seat`]).
extern "C" fn spill_seat(seat: *const SeatContextRepr, blocks: u64, moved: *mut u64) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        answering(moved, || {
            with_seat(&seat, GroupFunction::SpillSeat, |served, _| {
                served.spill_seat(seat.slot, blocks)
            })
        })
    })
}

extern "C" fn get_seat_supply(
    workspace: *const SeatContextRepr,
    out: *mut SeatSupplyRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(workspace) else {
            return Status::INVALID;
        };
        if seat.slot != 0 {
            return Status::INVALID;
        }
        answering(out, || {
            with_seat_observing(&seat, GroupFunction::GetSeatSupply, |served, _| {
                Ok(served.seat_supply())
            })
        })
    })
}

/// The seat-lifecycle group, complete (ABI 41 group 38): seats taken from the workspace's pools on demand and given back.
#[must_use]
pub(crate) fn seat_lifecycle_table() -> SeatLifecycleApi {
    SeatLifecycleApi {
        struct_size: std::mem::size_of::<SeatLifecycleApi>(),
        acquire_seat: Some(acquire_seat),
        retire_seat: Some(retire_seat),
        get_seat_supply: Some(get_seat_supply),
        pin_seat: Some(pin_seat),
        // ABI 56 `seat-spill`: a seat's blocks spilled on the host's word
        spill_seat: Some(spill_seat),
    }
}

// ---- group 39: the refusal reason (ABI 42, ADR-0013 amendment of 2026-11-04) ---------------------------------------

/// `get_refusal_reason`: why the last load, open or execution on the device was refused (`NONE` when nothing was).
extern "C" fn get_refusal_reason(
    device: tenta_device::plugin::repr::DeviceHandle,
    out: *mut RefusalReasonRepr,
) -> Status {
    core_ffi::guard(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        // **the word that reads the record sets nothing** (the one word outside `reason::word`): its own refusal (a handle it does not know, a stale
        // generation) answers its status without being noted, so asking never clears what is asked for
        let asked = device_of(device, GroupFunction::GetRefusalReason)
            .map(|dev| crate::plugin::reason::last(dev.raw));
        crate::plugin::reason::forget_current();
        match asked {
            Ok(record) => answer(out, record),
            Err(refusal) => refusal.status(),
        }
    })
}

/// The refusal-reason group (ABI 42 group 39): one word.
#[must_use]
pub(crate) fn refusal_reason_table() -> RefusalReasonApi {
    RefusalReasonApi {
        struct_size: std::mem::size_of::<RefusalReasonApi>(),
        get_refusal_reason: Some(get_refusal_reason),
    }
}

// ---- group 22: speculative verification ------------------------------------------------------------

extern "C" fn verify_rows(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    runs: SliceRepr<VerifyRunRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        let Ok(runs) = core_ffi::read_slice(GroupFunction::VerifyRows, runs) else {
            return Status::INVALID;
        };
        let Ok(destinations) = core_ffi::read_slice(GroupFunction::VerifyRows, rows) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(status) = ffi::with_out_rows(&destinations, |words| {
            let result = (|| {
                admitted(GroupFunction::VerifyRows)?;
                let mut inputs = Vec::with_capacity(runs.len());
                for run in &runs {
                    run.admit()
                        .map_err(|_| NvidiaRefusal::MalformedStruct("VerifyRunRepr"))?;
                    let tokens = core_ffi::read_slice(GroupFunction::VerifyRows, run.tokens)
                        .map_err(|_| NvidiaRefusal::MalformedStruct("a run's tokens"))?;
                    inputs.push(crate::plugin::serving::RunIn {
                        slot: run.slot,
                        first: run.first_position,
                        tokens,
                    });
                }
                let total: usize = inputs.iter().map(|run| run.tokens.len()).sum();
                if words.len() != total {
                    return Err(NvidiaRefusal::InvalidCall("one destination a token"));
                }
                let vocabulary = words.first().map_or(0, |row| row.len());
                if words.iter().any(|row| row.len() != vocabulary) {
                    return Err(NvidiaRefusal::InvalidCall(
                        "destinations of one vocabulary width",
                    ));
                }
                let all = on_served(
                    GroupFunction::VerifyRows,
                    |state| {
                        let dev = state.device_of_model(seat.model)?;
                        state.admit_binding(executable, &seat)?;
                        Ok((state.served(&dev, &seat, GroupFunction::VerifyRows)?, ()))
                    },
                    |served, ()| served.verify_rows(&inputs, vocabulary * 4 * total),
                )?;
                for (row, answer) in words.iter_mut().zip(all.chunks_exact(vocabulary)) {
                    row.copy_from_slice(answer);
                }
                Ok(total as u64)
            })();
            finish(out, result)
        }) else {
            return Status::INVALID;
        };
        status
    })
}

// ---- group 24: compute precision ---------------------------------------------------------------------

extern "C" fn get_precision_capabilities(
    device: tenta_device::plugin::repr::DeviceHandle,
    rows: MutSliceRepr<tenta_device::plugin::repr::PrecisionCapabilityRepr>,
    written: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        if !ffi::can_write(written) {
            return Status::INVALID;
        }
        let stream_waits = match device_of(device, GroupFunction::GetPrecisionCapabilities) {
            Ok(device) => device.card.stream_wait_gate().is_ok(),
            Err(refusal) => return refusal.cross(),
        };
        let answered = crate::plugin::precision::listed_rows(stream_waits);
        let Some(status) = ffi::with_out_values(rows, |into| {
            let Some(destination) = into.get_mut(..answered.len()) else {
                return Status::INVALID;
            };
            destination.copy_from_slice(&answered);
            answer(written, answered.len() as u64)
        }) else {
            return Status::INVALID;
        };
        status
    })
}

/// **ABI 22 group 24 `plan_working_set_bytes`**: the engine's working set under a plan. Beside the model's manifest (ABI
/// 57, verified against its address) `device_weight_bytes` is the weights as the engine uploads them
/// ([`crate::engine::weights_on_card_bytes`] over the manifest's tensors, the embedding's rows past the card where the
/// working set keeps the embedding in host memory); zero, the manifest's arena, without a manifest or for a profile that
/// rule does not price. Beside the resident metadata the manifest names (ABI 58, verified against its address and the
/// manifest's section, decoded for pricing by `ResidentMetadata::decode_named`) a whole-input encoder's working set is
/// its step buffers ([`crate::plugin::encoder_step_allocations`]) and the runtime overhead. Priced by the shared model
/// ([`crate::plugin::placement::NvidiaPricing`]).
extern "C" fn plan_working_set_bytes(
    device: tenta_device::plugin::repr::DeviceHandle,
    shape: *const tenta_device::plugin::repr::ModelShapeRepr,
    manifest: *const ArtifactRepr,
    metadata: *const ArtifactRepr,
    seats: u64,
    positions: u64,
    plan: SliceRepr<tenta_device::plugin::repr::PrecisionRoleRepr>,
    out: *mut tenta_device::plugin::repr::WorkingSetRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(shape) = read(shape) else {
            return Status::INVALID;
        };
        let Ok(artifact) = read(manifest) else {
            return Status::INVALID;
        };
        let Ok(resident) = read(metadata) else {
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
        let (manifest, metadata) = match asked {
            None => (None, None),
            Some((manifest, metadata)) => (Some(manifest), metadata.map(|(bytes, _)| bytes)),
        };
        let manifest = match manifest.map(tenta_execution_artifact::ExecutionManifest::decode) {
            None => None,
            Some(Ok(manifest)) => Some(manifest),
            Some(Err(_)) => return Status::INVALID,
        };
        // the resident metadata the manifest names, decoded for pricing (it grants nothing)
        let metadata = match (metadata, &manifest) {
            (Some(bytes), Some(manifest)) => {
                match tenta_execution_artifact::ResidentMetadata::decode_named(bytes, manifest) {
                    Ok(metadata) => Some(metadata),
                    Err(_) => return Status::INVALID,
                }
            }
            _ => None,
        };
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
        let (total, capability, flash_attention, integrated, stream_waits) =
            match device_of(device, GroupFunction::PlanWorkingSetBytes) {
                Ok(model_device) => (
                    model_device.card.info().total_memory,
                    model_device.card.info().compute_capability,
                    crate::plugin::precision::flash_attention(&model_device.card),
                    model_device.card.info().integrated,
                    model_device.card.stream_wait_gate().is_ok(),
                ),
                Err(refusal) => return refusal.cross(),
            };
        // NemoChonk Nano answers a plan by its own rule
        let state = if crate::plugin::nano::is_nano(&shape) {
            crate::plugin::nano::resolve_working_set(&plan, Some(capability), integrated)
                .map(|_| crate::emitter::kernels::recurrence::StateFormat::F32)
        } else {
            crate::plugin::precision::resolve(
                &plan,
                flash_attention,
                crate::plugin::precision::ActivationChoice::Priced,
            )
            .map(|(state, _)| state)
        };
        let state = match state {
            Ok(state) => state,
            Err(why) => return crate::plugin::error::NvidiaRefusal::NotComputed(why).cross(),
        };
        // the lanes the plan names (`verify-lanes`), else the default (a lane a seat, at most 32)
        let lanes = crate::plugin::precision::verify_lanes(&plan);
        // the plan's `pool-accounting` role is the only channel of the pool's accounting this word has (it runs before any
        // workspace): named, a sequence's records are the pool's and the answer has no slope in the seats (ABI 50)
        let one_budget = crate::plugin::precision::one_budget(&plan);
        let mode = if one_budget {
            tenta_cache::one_budget::PoolMode::OneBudget
        } else {
            tenta_cache::one_budget::PoolMode::Seats
        };
        let chunk = crate::plugin::precision::prompt_pass(&plan);
        // the host KV store the plan grants: its blocks past the pool (the pool is the host's to cut, so none here) and the
        // card bytes of the ring and the records of the engine's widest step; a disk tier below it (only under the one
        // budget, as the seal opens one) has its staging sets cut out of the same grant. A dense model takes a store
        // under the one budget alone and opens no disk tier below it (`span::stream_past_the_pool`): its grant outside the
        // budget prices nothing, and no staging set is cut for it; it opens the tier as its one-depth store as the hybrid
        // does (`engine::tier_store::open_store_as_the_tier_of`, one body), so its bounce and spill sets are priced alike
        let dense =
            crate::plugin::placement::engine_shape(&shape).is_ok_and(|engine| engine.is_dense());
        let tier_bytes = crate::plugin::precision::kv_disk_store_of(&plan).map(|(bytes, _)| bytes);
        let streamed =
            match crate::plugin::precision::kv_host_store(&plan).filter(|_| one_budget || !dense) {
                // **a store that is the tier** (one depth, the GB10 with no host store) prices its spare slot and bounce sets
                // where the seal opens one (a card that lists role 21)
                None => priced_tier_bytes(tier_bytes, one_budget, dense, false)
                    .filter(|_| {
                        crate::plugin::precision::lists_kv_disk_store(stream_waits)
                            && crate::engine::tier_store::store_is_the_tier_on(integrated, false)
                    })
                    .and_then(|bytes| {
                        crate::plugin::placement::planned_one_depth_cut(
                            &shape,
                            bytes,
                            (seats, positions, chunk),
                            lanes,
                            (total, capability),
                            crate::plugin::precision::kv_e4m3(&plan),
                        )
                    }),
                // a grant that holds no block past the store's spare prices no store, as the seal leaves it untaken
                Some(granted) => crate::plugin::placement::planned_streamed_cut(
                    &shape,
                    granted,
                    (seats, positions, chunk),
                    lanes,
                    (total, capability),
                    crate::plugin::precision::kv_e4m3(&plan),
                    priced_tier_bytes(tier_bytes, one_budget, dense, true),
                ),
            };
        use tenta_pool_runtime::Pricing as _;
        let beside = manifest.map(|manifest| crate::plugin::placement::PricedBeside {
            manifest,
            metadata,
            plan,
        });
        finish(
            out,
            crate::plugin::placement::NvidiaPricing.working_set(
                &shape,
                &crate::plugin::placement::NvidiaCardQuery {
                    mode,
                    seats,
                    positions,
                    chunk_tokens: chunk,
                    state_value_bytes: state.bytes(),
                    verify_lanes: lanes,
                    card_total: Some(total),
                    compute_capability: Some(capability),
                    streamed,
                    integrated,
                    beside,
                },
            ),
        )
    })
}

/// **ABI 56 group 23 `plan_stage_working_set`**: one working set a stage of a span by layers, before any load, the
/// question admitted whole before any figure is read and every answer written into the caller's destination of one a
/// stage. The `qwen4-exp` stream and NemoChonk Nano span by layers here (`placement::stage_working_sets`); a plan under the
/// one budget is refused, as the span's seal refuses it. The manifest and the resident metadata are verified against their
/// addresses, and Nano is priced from its manifest: a stage's weights are the host ledger's (`stage_weights`), its device
/// weights zero.
pub(crate) extern "C" fn plan_stage_working_set(
    device: tenta_device::plugin::repr::DeviceHandle,
    shape: *const tenta_device::plugin::repr::ModelShapeRepr,
    manifest: *const ArtifactRepr,
    metadata: *const ArtifactRepr,
    seats: u64,
    positions: u64,
    plan: SliceRepr<tenta_device::plugin::repr::PrecisionRoleRepr>,
    stages: SliceRepr<tenta_device::plugin::repr::DeviceStageRepr>,
    out: MutSliceRepr<tenta_device::plugin::repr::WorkingSetRepr>,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(shape) = read(shape) else {
            return Status::INVALID;
        };
        let Ok(artifact) = read(manifest) else {
            return Status::INVALID;
        };
        let Ok(resident) = read(metadata) else {
            return Status::INVALID;
        };
        let Ok(asked) = core_ffi::read_working_set_artifacts(
            GroupFunction::PlanStageWorkingSet,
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
        let manifest = asked.map(|(manifest, _)| manifest);
        let manifest = match manifest.map(tenta_execution_artifact::ExecutionManifest::decode) {
            None => None,
            Some(Ok(manifest)) => Some(manifest),
            Some(Err(_)) => return Status::INVALID,
        };
        let Ok(plan) = core_ffi::with_slice_bounded(
            GroupFunction::PlanStageWorkingSet,
            plan,
            tenta_device::plugin::repr::PRECISION_PLAN_MAX_ROLES,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        let Ok(stages) = core_ffi::with_slice_bounded(
            GroupFunction::PlanStageWorkingSet,
            stages,
            tenta_device::plugin::repr::DEVICE_SPAN_MAX_STAGES,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        if tenta_device::plugin::repr::admit_precision_plan(
            &plan,
            GroupFunction::PlanStageWorkingSet,
        )
        .is_err()
            || tenta_device::plugin::repr::admit_stage_working_set_question(
                device,
                shape.layers,
                &stages,
                out.len,
            )
            .is_err()
        {
            return Status::INVALID;
        }
        let (total, capability, flash_attention, integrated) =
            match device_of(device, GroupFunction::PlanStageWorkingSet) {
                Ok(model_device) => (
                    model_device.card.info().total_memory,
                    model_device.card.info().compute_capability,
                    crate::plugin::precision::flash_attention(&model_device.card),
                    model_device.card.info().integrated,
                ),
                Err(refusal) => return refusal.cross(),
            };
        // NemoChonk Nano answers a plan by its own rule
        let state = if crate::plugin::nano::is_nano(&shape) {
            crate::emitter::kernels::recurrence::StateFormat::F32
        } else {
            let Ok((state, _)) = crate::plugin::precision::resolve(
                &plan,
                flash_attention,
                crate::plugin::precision::ActivationChoice::Priced,
            ) else {
                return Status::UNSUPPORTED;
            };
            state
        };
        if crate::plugin::precision::one_budget(&plan) {
            return NvidiaRefusal::PlacementUnanswered(
                "a span by layers is priced outside the one budget",
            )
            .cross();
        }
        let mut start = 0_usize;
        let ranges: Vec<std::ops::Range<usize>> = stages
            .iter()
            .map(|stage| {
                let end = stage.layer_end as usize;
                let range = start..end;
                start = end;
                range
            })
            .collect();
        let query = crate::plugin::placement::NvidiaCardQuery {
            mode: tenta_cache::one_budget::PoolMode::Seats,
            seats,
            positions,
            chunk_tokens: crate::plugin::precision::prompt_pass(&plan),
            state_value_bytes: state.bytes(),
            verify_lanes: crate::plugin::precision::verify_lanes(&plan),
            card_total: Some(total),
            compute_capability: Some(capability),
            streamed: None,
            integrated,
            beside: manifest.map(|manifest| crate::plugin::placement::PricedBeside {
                manifest,
                metadata: None,
                plan: plan.clone(),
            }),
        };
        let answers =
            match crate::plugin::placement::stage_working_sets(&shape, &query, &plan, &ranges) {
                Ok(answers) => answers,
                Err(refusal) => return refusal.cross(),
            };
        ffi::with_out_values(out, |into| {
            if into.len() != answers.len() {
                return Status::INVALID;
            }
            into.copy_from_slice(&answers);
            Status::OK
        })
        .unwrap_or(Status::INVALID)
    })
}

extern "C" fn set_precision_plan(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    plan: SliceRepr<tenta_device::plugin::repr::PrecisionRoleRepr>,
    answer_to: MutSliceRepr<tenta_device::plugin::repr::PrecisionRoleRepr>,
    arena_out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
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
            || ffi::with_out_values(answer_to, |_| ()).is_none()
        {
            return Status::INVALID;
        }
        // a graph load answers the arena a seat takes under the plan (ABI 69), a decoder's load none
        let answered = if graph::is_graph_handle(load.0.raw) {
            match graph::set_precision_plan(load, &context, &plan) {
                Ok(answered) => Ok(answered),
                Err(refusal) => return refusal.cross(),
            }
        } else {
            (|| -> NvidiaResult<Result<(Vec<_>, u64), String>> {
                admitted(GroupFunction::SetPrecisionPlan)?;
                let mut state = models();
                let dev = state.device_of_load(load)?;
                Ok(state
                    .set_precision_plan(&dev, load, &context, &plan)?
                    .map(|answered| (answered, 0)))
            })()
        };
        let (answered, arena) = match answered {
            Ok(Ok(answered)) => answered,
            Ok(Err(why)) => {
                eprintln!("tenta-backend-nvidia precision plan refused: {why}");
                return Status::UNSUPPORTED;
            }
            Err(refusal) => return refusal.cross(),
        };
        ffi::with_out_values(answer_to, |into| {
            if into.len() != answered.len() {
                return Status::INVALID;
            }
            into.copy_from_slice(&answered);
            answer(arena_out, arena)
        })
        .unwrap_or(Status::INVALID)
    })
}

extern "C" fn get_precision_plan(
    seat: *const SeatContextRepr,
    out: MutSliceRepr<tenta_device::plugin::repr::PrecisionRoleRepr>,
    written: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        if !ffi::can_write(written) {
            return Status::INVALID;
        }
        let effective = (|| {
            admitted(GroupFunction::GetPrecisionPlan)?;
            let mut state = models();
            let dev = state.device_of_model(seat.model)?;
            state.precision_plan(&dev, &seat)
        })();
        let effective = match effective {
            Ok(effective) => effective,
            Err(refusal) => return refusal.cross(),
        };
        let Some(status) = ffi::with_out_values(out, |into| {
            let Some(destination) = into.get_mut(..effective.len()) else {
                return Status::INVALID;
            };
            destination.copy_from_slice(&effective);
            answer(written, effective.len() as u64)
        }) else {
            return Status::INVALID;
        };
        status
    })
}

/// The compute-precision group, complete (ABI 22 group 24, ADR-0050).
#[must_use]
pub(crate) fn compute_precision_table() -> tenta_device::plugin::api::ComputePrecisionApi {
    tenta_device::plugin::api::ComputePrecisionApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::ComputePrecisionApi>(),
        get_precision_capabilities: Some(get_precision_capabilities),
        plan_working_set_bytes: Some(plan_working_set_bytes),
        set_precision_plan: Some(set_precision_plan),
        get_precision_plan: Some(get_precision_plan),
    }
}

// ---- group 31: batched prefill ---------------------------------------------------------------------

/// **ABI 30 group 31 `prefill_rows`** (ADR-0058): every chunk admitted and read before the engine runs any, its
/// deciding rows written into the caller's destinations, complete on return.
extern "C" fn prefill_rows(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    chunks: SliceRepr<tenta_device::plugin::repr::PrefillChunkRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let function = GroupFunction::PrefillRows;
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        // bounded before a descriptor is copied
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
        // The call's own rules, the ones the host held it to.
        if tenta_device::plugin::repr::admit_prefill_rows(&chunks, &widths, None).is_err() {
            return Status::INVALID;
        }
        let mut planned = Vec::with_capacity(chunks.len());
        for chunk in &chunks {
            let Ok(tokens) = core_ffi::read_slice(function, chunk.tokens) else {
                return Status::INVALID;
            };
            planned.push(crate::plugin::serving::PrefillChunkIn {
                slot: chunk.slot,
                decides: chunk.deciding(),
                decode_row: chunk.decode_row(),
                first: chunk.first_position,
                tokens,
                prompt_end: chunk.prompt_end,
            });
        }
        // the call's cut budget (ABI 80): every prompt chunk of a call carries the same, a decode row none
        let cut_ms = chunks
            .iter()
            .find(|chunk| !chunk.decode_row())
            .map_or(0, tenta_device::plugin::repr::PrefillChunkRepr::cut_ms);
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let run = |words: &mut [&mut [f32]]| {
            finish(
                out,
                (|| {
                    admitted(function)?;
                    on_served(
                        function,
                        |state| {
                            let dev = state.device_of_model(seat.model)?;
                            state.admit_binding(executable, &seat)?;
                            Ok((state.served(&dev, &seat, function)?, ()))
                        },
                        |served, ()| served.prefill_rows_cut(&planned, words, cut_ms),
                    )
                })(),
            )
        };
        if destinations.is_empty() {
            return run(&mut []);
        }
        ffi::with_out_rows(&destinations, run).unwrap_or(Status::INVALID)
    })
}

// ---- group 48: prompt chunk run --------------------------------------------------------------------

/// **ABI 72 group 48 `prefill_chunk_run`** (the ADR-0013 amendments of 2026-12-04 and 2026-12-08): one seat's consecutive
/// prompt chunks in one word, each bit for bit the `prefill_rows` call of that one chunk after the ones before it; the
/// Stream engine joins them into wide passes ([`crate::plugin::serving`]'s `chunk_run`). Admitted whole before any chunk
/// moves; past admission the count of chunks written whole is written on every answer, the stopping refusal's own status
/// beside it (`PARTIAL` where the seat stands where nothing can say).
extern "C" fn prefill_chunk_run(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    chunks: SliceRepr<tenta_device::plugin::repr::PrefillChunkRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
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
        // the run's cut budget (ABI 93), one figure on every chunk
        let cut_ms = chunks
            .first()
            .map_or(0, tenta_device::plugin::repr::PrefillChunkRepr::cut_ms);
        let mut planned = Vec::with_capacity(chunks.len());
        for chunk in &chunks {
            let Ok(tokens) = core_ffi::read_slice(function, chunk.tokens) else {
                return Status::INVALID;
            };
            planned.push(crate::plugin::serving::PrefillChunkIn {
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
        let run = |words: &mut [&mut [f32]]| {
            let answered = (|| {
                admitted(function)?;
                on_served(
                    function,
                    |state| {
                        let dev = state.device_of_model(seat.model)?;
                        state.admit_binding(executable, &seat)?;
                        Ok((state.served(&dev, &seat, function)?, ()))
                    },
                    |served, ()| Ok(served.prefill_chunk_run_cut(&planned, words, cut_ms)),
                )
            })();
            match answered {
                Ok((completed, None)) => answer(out, completed),
                Ok((completed, Some(refusal))) => {
                    if !ffi::write_out(out, completed) {
                        return Status::INVALID;
                    }
                    refusal.cross()
                }
                Err(refusal) => {
                    if !ffi::write_out(out, 0_u64) {
                        return Status::INVALID;
                    }
                    refusal.cross()
                }
            }
        };
        // (a run whose last chunk decides nothing has no destination)
        if destinations.is_empty() {
            return run(&mut []);
        }
        ffi::with_out_rows(&destinations, run).unwrap_or(Status::INVALID)
    })
}

/// The prompt chunk run group (ABI 72 group 48): one seat's chunks in one word, joined into wide passes by the Stream
/// engine.
#[must_use]
pub(crate) fn prompt_chunk_run_table() -> tenta_device::plugin::api::PromptChunkRunApi {
    tenta_device::plugin::api::PromptChunkRunApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::PromptChunkRunApi>(),
        prefill_chunk_run: Some(prefill_chunk_run),
    }
}

/// The batched-prefill group (ABI 30 group 31, ADR-0058): one prompt chunk on each of several seats in one call.
#[must_use]
pub(crate) fn batched_prefill_table() -> tenta_device::plugin::api::BatchedPrefillApi {
    tenta_device::plugin::api::BatchedPrefillApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::BatchedPrefillApi>(),
        prefill_rows: Some(prefill_rows),
    }
}

// ---- group 33: greedy rows -------------------------------------------------------------------------

/// **ABI 32 group 33 `step_greedy`** (ADR-0063): `step_rows` with a flag a step. A step flagged `1` answers the
/// greedy pick of its row into the next record and its row never crosses (on a card that makes the pick there).
extern "C" fn step_greedy(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<BatchedStepRepr>,
    picks: SliceRepr<u8>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    answers: MutSliceRepr<tenta_device::plugin::repr::GreedyPickRepr>,
    presence: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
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
        let destinations = if rows.len == 0 {
            Vec::new()
        } else {
            let Ok(destinations) = core_ffi::read_slice(function, rows) else {
                return Status::INVALID;
            };
            destinations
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
        let run = |words: &mut [&mut [f32]]| {
            ffi::with_out_values(answers, |records| {
                ffi::with_out_slice(presence, |marks| {
                    let result = (|| {
                        run_batch(executable, &seat, function, |served| {
                            served.decode_greedy_rows(&steps, &flags, words, records, marks)
                        })?;
                        Ok(steps.len() as u64)
                    })();
                    finish(out, result)
                })
            })
            .flatten()
            .unwrap_or(Status::INVALID)
        };
        if destinations.is_empty() {
            return run(&mut []);
        }
        ffi::with_out_rows(&destinations, run).unwrap_or(Status::INVALID)
    })
}

/// **ABI 32 group 33 `prefill_greedy`** (ADR-0063): `prefill_rows` with a flag a chunk.
extern "C" fn prefill_greedy(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    chunks: SliceRepr<tenta_device::plugin::repr::PrefillChunkRepr>,
    picks: SliceRepr<u8>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    answers: MutSliceRepr<tenta_device::plugin::repr::GreedyPickRepr>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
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
            planned.push(crate::plugin::serving::PrefillChunkIn {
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
        let run = |words: &mut [&mut [f32]]| {
            ffi::with_out_values(answers, |records| {
                finish(
                    out,
                    (|| {
                        admitted(function)?;
                        on_served(
                            function,
                            |state| {
                                let dev = state.device_of_model(seat.model)?;
                                state.admit_binding(executable, &seat)?;
                                Ok((state.served(&dev, &seat, function)?, ()))
                            },
                            |served, ()| {
                                served.prefill_greedy_rows(&planned, &flags, words, records)
                            },
                        )
                    })(),
                )
            })
            .unwrap_or(Status::INVALID)
        };
        if destinations.is_empty() {
            return run(&mut []);
        }
        ffi::with_out_rows(&destinations, run).unwrap_or(Status::INVALID)
    })
}

/// **ABI 33 group 33 `verify_greedy`** (ADR-0063): `verify_rows` with a flag a run. Every row of a run flagged `1`
/// answers its greedy pick into the next record and never crosses; the other runs' rows go to the destinations in
/// order, and every seat moves as `verify_rows` moves it.
extern "C" fn verify_greedy(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    runs: SliceRepr<VerifyRunRepr>,
    picks: SliceRepr<u8>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    answers: MutSliceRepr<tenta_device::plugin::repr::GreedyPickRepr>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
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
        let destinations = if rows.len == 0 {
            Vec::new()
        } else {
            let Ok(destinations) = core_ffi::read_slice(function, rows) else {
                return Status::INVALID;
            };
            destinations
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        let run = |words: &mut [&mut [f32]]| {
            ffi::with_out_values(answers, |records| {
                let result = (|| {
                    admitted(function)?;
                    let mut inputs = Vec::with_capacity(runs.len());
                    for run in &runs {
                        run.admit()
                            .map_err(|_| NvidiaRefusal::MalformedStruct("VerifyRunRepr"))?;
                        let tokens = core_ffi::read_slice(function, run.tokens)
                            .map_err(|_| NvidiaRefusal::MalformedStruct("a run's tokens"))?;
                        inputs.push(crate::plugin::serving::RunIn {
                            slot: run.slot,
                            first: run.first_position,
                            tokens,
                        });
                    }
                    let total: usize = inputs.iter().map(|run| run.tokens.len()).sum();
                    let flagged: usize = inputs
                        .iter()
                        .zip(&flags)
                        .filter(|(_, flag)| **flag == 1)
                        .map(|(run, _)| run.tokens.len())
                        .sum();
                    let vocabulary = widths.first().copied().unwrap_or(0);
                    if flags.len() != inputs.len()
                        || flags.iter().any(|flag| *flag > 1)
                        || words.len() != total - flagged
                        || records.len() != flagged
                        || widths.iter().any(|width| *width != vocabulary)
                    {
                        return Err(NvidiaRefusal::InvalidCall(
                            "a flag a run, a row an unflagged token, a record a flagged one",
                        ));
                    }
                    let (carried, picked) = on_served(
                        function,
                        |state| {
                            let dev = state.device_of_model(seat.model)?;
                            state.admit_binding(executable, &seat)?;
                            Ok((state.served(&dev, &seat, function)?, ()))
                        },
                        |served, ()| {
                            let room = if vocabulary == 0 {
                                served.row_bytes().saturating_mul(total - flagged)
                            } else {
                                vocabulary * 4 * (total - flagged)
                            };
                            served.verify_greedy(&inputs, &flags, room)
                        },
                    )?;
                    if vocabulary != 0 {
                        for (row, answer) in words.iter_mut().zip(carried.chunks_exact(vocabulary))
                        {
                            row.copy_from_slice(answer);
                        }
                    }
                    for (record, pick) in records.iter_mut().zip(picked) {
                        *record = pick;
                    }
                    Ok(total as u64)
                })();
                finish(out, result)
            })
            .unwrap_or(Status::INVALID)
        };
        if destinations.is_empty() {
            return run(&mut []);
        }
        ffi::with_out_rows(&destinations, run).unwrap_or(Status::INVALID)
    })
}

/// The greedy rows group (ABI 32 group 33, ADR-0063): the batched decode and the batched prefill with a flag an
/// entry.
#[must_use]
pub(crate) fn greedy_rows_table() -> tenta_device::plugin::api::GreedyRowsApi {
    tenta_device::plugin::api::GreedyRowsApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::GreedyRowsApi>(),
        step_greedy: Some(step_greedy),
        prefill_greedy: Some(prefill_greedy),
        verify_greedy: Some(verify_greedy),
    }
}

// ---- group 42: sampled rows ---------------------------------------------------------------------

/// **ABI 45 group 42 `step_sampled`** (ADR-0013 amendment of 2026-11-10): `step_greedy` with a kind a step. A step of
/// kind `2` answers its sampled pick (`SampledPickRepr::of_row` under its parameters) into the next sampled record and
/// its row never crosses (on a card that draws there).
#[allow(clippy::too_many_arguments)]
extern "C" fn step_sampled(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<BatchedStepRepr>,
    kinds: SliceRepr<u8>,
    params: SliceRepr<SamplingParamsRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    greedy: MutSliceRepr<GreedyPickRepr>,
    sampled: MutSliceRepr<SampledPickRepr>,
    presence: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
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
        let destinations = if rows.len == 0 {
            Vec::new()
        } else {
            let Ok(destinations) = core_ffi::read_slice(function, rows) else {
                return Status::INVALID;
            };
            destinations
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
        let run = |words: &mut [&mut [f32]]| {
            ffi::with_out_values(greedy, |records| {
                ffi::with_out_values(sampled, |drawn| {
                    ffi::with_out_slice(presence, |marks| {
                        let result = (|| {
                            run_batch(executable, &seat, function, |served| {
                                served.decode_sampled_rows(
                                    &steps, &kinds, &params, words, records, drawn, marks,
                                )
                            })?;
                            Ok(steps.len() as u64)
                        })();
                        finish(out, result)
                    })
                })
            })
            .flatten()
            .flatten()
            .unwrap_or(Status::INVALID)
        };
        if destinations.is_empty() {
            return run(&mut []);
        }
        ffi::with_out_rows(&destinations, run).unwrap_or(Status::INVALID)
    })
}

/// **ABI 45 group 42 `verify_sampled`**: `verify_greedy` with a kind a run. Every row of a run of kind `2` answers its
/// sampled pick under the run's parameters, the generator counter moved on by the row's index in the run, and never
/// crosses; every seat moves as `verify_rows` moves it.
#[allow(clippy::too_many_arguments)]
extern "C" fn verify_sampled(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    runs: SliceRepr<VerifyRunRepr>,
    kinds: SliceRepr<u8>,
    params: SliceRepr<SamplingParamsRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    greedy: MutSliceRepr<GreedyPickRepr>,
    sampled: MutSliceRepr<SampledPickRepr>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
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
        let destinations = if rows.len == 0 {
            Vec::new()
        } else {
            let Ok(destinations) = core_ffi::read_slice(function, rows) else {
                return Status::INVALID;
            };
            destinations
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        if tenta_device::plugin::repr::admit_verify_sampled(
            &runs,
            &kinds,
            &params,
            &widths,
            greedy.len,
            sampled.len,
            None,
            tenta_device::plugin::repr::SPECULATIVE_VERIFY_MOST_ROWS,
        )
        .is_err()
        {
            return Status::INVALID;
        }
        let run = |words: &mut [&mut [f32]]| {
            ffi::with_out_values(greedy, |records| {
                ffi::with_out_values(sampled, |drawn| {
                    let result = (|| {
                        admitted(function)?;
                        let mut inputs = Vec::with_capacity(runs.len());
                        for run in &runs {
                            run.admit()
                                .map_err(|_| NvidiaRefusal::MalformedStruct("VerifyRunRepr"))?;
                            let tokens = core_ffi::read_slice(function, run.tokens)
                                .map_err(|_| NvidiaRefusal::MalformedStruct("a run's tokens"))?;
                            inputs.push(crate::plugin::serving::RunIn {
                                slot: run.slot,
                                first: run.first_position,
                                tokens,
                            });
                        }
                        let total: usize = inputs.iter().map(|run| run.tokens.len()).sum();
                        let vocabulary = widths.first().copied().unwrap_or(0);
                        if words.len() != widths.len()
                            || widths.iter().any(|width| *width != vocabulary)
                        {
                            return Err(NvidiaRefusal::InvalidCall(
                                "a row an unflagged token, each of one width",
                            ));
                        }
                        let (carried, picked, draws) = on_served(
                            function,
                            |state| {
                                let dev = state.device_of_model(seat.model)?;
                                state.admit_binding(executable, &seat)?;
                                Ok((state.served(&dev, &seat, function)?, ()))
                            },
                            |served, ()| {
                                let room = if vocabulary == 0 {
                                    let carried = kinds
                                        .iter()
                                        .zip(&inputs)
                                        .filter(|(kind, _)| **kind == 0)
                                        .map(|(_, run)| run.tokens.len())
                                        .sum::<usize>();
                                    served.row_bytes().saturating_mul(carried)
                                } else {
                                    vocabulary * 4 * words.len()
                                };
                                served.verify_sampled(&inputs, &kinds, &params, room)
                            },
                        )?;
                        if vocabulary != 0 {
                            for (row, answer) in
                                words.iter_mut().zip(carried.chunks_exact(vocabulary))
                            {
                                row.copy_from_slice(answer);
                            }
                        }
                        for (record, pick) in records.iter_mut().zip(picked) {
                            *record = pick;
                        }
                        for (record, pick) in drawn.iter_mut().zip(draws) {
                            *record = pick;
                        }
                        Ok(total as u64)
                    })();
                    finish(out, result)
                })
            })
            .flatten()
            .unwrap_or(Status::INVALID)
        };
        if destinations.is_empty() {
            return run(&mut []);
        }
        ffi::with_out_rows(&destinations, run).unwrap_or(Status::INVALID)
    })
}

/// **ABI 46 group 42 `verify_speculative`**: `verify_sampled` with runs of kind `3`, whose rows answer
/// `SpeculativePickRepr::of_row` judging the token after them by the next record of `proposals`.
#[allow(clippy::too_many_arguments)]
extern "C" fn verify_speculative(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    runs: SliceRepr<VerifyRunRepr>,
    kinds: SliceRepr<u8>,
    params: SliceRepr<SamplingParamsRepr>,
    proposals: SliceRepr<DraftProposalRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    greedy: MutSliceRepr<GreedyPickRepr>,
    sampled: MutSliceRepr<SampledPickRepr>,
    speculative: MutSliceRepr<SpeculativePickRepr>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let function = GroupFunction::VerifySpeculative;
        let read_words = || {
            Some((
                read(seat).ok()?,
                core_ffi::read_slice(function, runs).ok()?,
                core_ffi::read_slice(function, kinds).ok()?,
                core_ffi::read_slice(function, params).ok()?,
                lent_list(function, proposals)?,
                lent_list(function, rows)?,
            ))
        };
        let Some((seat, runs, kinds, params, proposals, destinations)) = read_words() else {
            return Status::INVALID;
        };
        let mut inputs = Vec::with_capacity(runs.len());
        for run in &runs {
            let (Ok(_), Ok(tokens)) = (run.admit(), core_ffi::read_slice(function, run.tokens))
            else {
                return Status::INVALID;
            };
            inputs.push(crate::plugin::serving::RunIn {
                slot: run.slot,
                first: run.first_position,
                tokens,
            });
        }
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        let tokens: Vec<&[u32]> = inputs.iter().map(|run| run.tokens.as_slice()).collect();
        if !ffi::can_write(out)
            || tenta_device::plugin::repr::admit_speculative_kinds(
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
        {
            return Status::INVALID;
        }
        let vocabulary = widths.first().copied().unwrap_or(0);
        let run = |words: &mut [&mut [f32]]| {
            with_out_list(greedy, |records| {
                with_out_list(sampled, |drawn| {
                    with_out_list(speculative, |judged| {
                        let result = (|| {
                            admitted(function)?;
                            if words.len() != widths.len()
                                || widths.iter().any(|width| *width != vocabulary)
                            {
                                return Err(NvidiaRefusal::InvalidCall(
                                    "a row an unflagged token, each of one width",
                                ));
                            }
                            let answer = on_served(
                                function,
                                |state| {
                                    let dev = state.device_of_model(seat.model)?;
                                    state.admit_binding(executable, &seat)?;
                                    Ok((state.served(&dev, &seat, function)?, ()))
                                },
                                |served, ()| {
                                    let room = vocabulary * 4 * words.len();
                                    served.verify_speculative(
                                        &inputs, &kinds, &params, &proposals, room,
                                    )
                                },
                            )?;
                            for (row, computed) in
                                words.iter_mut().zip(answer.rows.chunks(vocabulary.max(1)))
                            {
                                row.copy_from_slice(computed);
                            }
                            fill(records, answer.greedy);
                            fill(drawn, answer.sampled);
                            fill(judged, answer.speculative);
                            Ok(tokens.iter().map(|run| run.len()).sum::<usize>() as u64)
                        })();
                        finish(out, result)
                    })
                })
            })
            .flatten()
            .flatten()
            .unwrap_or(Status::INVALID)
        };
        if destinations.is_empty() {
            return run(&mut []);
        }
        ffi::with_out_rows(&destinations, run).unwrap_or(Status::INVALID)
    })
}

/// A list the host lends, empty where it lends none; `None` for one that cannot be read.
fn lent_list<T: Copy>(function: GroupFunction, list: SliceRepr<T>) -> Option<Vec<T>> {
    if list.len == 0 {
        return Some(Vec::new());
    }
    core_ffi::read_slice(function, list).ok()
}

/// A record list the host lends (empty where it lends none).
fn with_out_list<T: Copy, R>(list: MutSliceRepr<T>, body: impl FnOnce(&mut [T]) -> R) -> Option<R> {
    if list.len == 0 {
        return Some(body(&mut []));
    }
    ffi::with_out_values(list, body)
}

fn fill<T>(records: &mut [T], answers: Vec<T>) {
    for (record, answer) in records.iter_mut().zip(answers) {
        *record = answer;
    }
}

/// **ABI 46 group 42 `draft_sampled`**: `draft` under a draw, each proposal record holding the drafter's candidates and the
/// token drawn from them.
extern "C" fn draft_sampled(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    last_token: u32,
    params: *const SamplingParamsRepr,
    proposals: MutSliceRepr<DraftProposalRepr>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let function = GroupFunction::DraftSampled;
        let (Ok(seat), Some(params)) = (read(seat), ffi::read_in(params)) else {
            return Status::INVALID;
        };
        if tenta_device::plugin::repr::admit_draft_sampled(&params, proposals.len).is_err()
            || !ffi::can_write(out)
        {
            return Status::INVALID;
        }
        ffi::with_out_values(proposals, |into| {
            let result = (|| {
                admitted(function)?;
                on_served(
                    function,
                    |state| {
                        let dev = state.device_of_model(seat.model)?;
                        state.admit_binding(executable, &seat)?;
                        Ok((state.served(&dev, &seat, function)?, ()))
                    },
                    |served, ()| served.draft_sampled(seat.slot, last_token, &params, into),
                )
            })();
            finish(out, result)
        })
        .unwrap_or(Status::INVALID)
    })
}

/// The sampled rows group (ABI 45 group 42, ADR-0013 amendment of 2026-11-10): the greedy words with a kind an entry
/// and the sampling parameters of a kind-2 entry, and ABI 46's speculative words.
#[must_use]
pub(crate) fn sampled_rows_table() -> tenta_device::plugin::api::SampledRowsApi {
    tenta_device::plugin::api::SampledRowsApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::SampledRowsApi>(),
        step_sampled: Some(step_sampled),
        verify_sampled: Some(verify_sampled),
        verify_speculative: Some(verify_speculative),
        draft_sampled: Some(draft_sampled),
    }
}

extern "C" fn commit_verified(
    seat: *const SeatContextRepr,
    commits: SliceRepr<CommitVerifiedRepr>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        let Ok(commits) = core_ffi::read_slice(GroupFunction::CommitVerified, commits) else {
            return Status::INVALID;
        };
        answering(out, || {
            let mut pairs = Vec::with_capacity(commits.len());
            for commit in &commits {
                commit
                    .admit()
                    .map_err(|_| NvidiaRefusal::MalformedStruct("CommitVerifiedRepr"))?;
                pairs.push((commit.slot, commit.kept));
            }
            with_seat(&seat, GroupFunction::CommitVerified, |served, _| {
                served.commit_verified(&pairs)
            })
        })
    })
}

extern "C" fn attach_drafter(
    target: *const SeatContextRepr,
    drafter: *const SeatContextRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let (Ok(target), Ok(drafter)) = (read(target), read(drafter)) else {
            return Status::INVALID;
        };
        finish_unit((|| {
            admitted(GroupFunction::AttachDrafter)?;
            crate::plugin::models::attach_drafter(&target, &drafter)?;
            if let Ok(dev) = models().device_of_model(target.model) {
                crate::plugin::card::say_card_held(&dev.card, "attach");
            }
            Ok(())
        })())
    })
}

extern "C" fn attach_tower(text: *const SeatContextRepr, tower: *const SeatContextRepr) -> Status {
    crate::plugin::reason::word(|| {
        let (Ok(text), Ok(tower)) = (read(text), read(tower)) else {
            return Status::INVALID;
        };
        finish_unit((|| {
            admitted(GroupFunction::AttachTower)?;
            crate::plugin::models::attach_tower(&text, &tower)
        })())
    })
}

/// The tower-attachment group (ABI 38): its one word.
pub(crate) fn tower_attachment_table() -> tenta_device::plugin::api::TowerAttachmentApi {
    tenta_device::plugin::api::TowerAttachmentApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::TowerAttachmentApi>(),
        attach_tower: Some(attach_tower),
    }
}

extern "C" fn draft(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    last_token: u32,
    tokens: MutSliceRepr<u32>,
    out: *mut u64,
) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        match ffi::with_out_tokens(tokens, |into| {
            admitted(GroupFunction::Draft)?;
            on_served(
                GroupFunction::Draft,
                |state| {
                    let dev = state.device_of_model(seat.model)?;
                    state.admit_binding(executable, &seat)?;
                    Ok((state.served(&dev, &seat, GroupFunction::Draft)?, ()))
                },
                |served, ()| served.draft(seat.slot, last_token, into),
            )
        }) {
            Some(result) => finish(out, result),
            None => Status::INVALID,
        }
    })
}

/// The speculative verification group: `verify_rows`, `commit_verified`, and the drafter's `attach_drafter` and `draft`.
#[must_use]
pub(crate) fn speculative_verify_table() -> SpeculativeVerifyApi {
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

/// **ABI 92 `hold_drafting`**: the seat's drafts give way to a waiting request, or are promised again (`ServedModel::hold_drafting`).
extern "C" fn hold_drafting(seat: *const SeatContextRepr, held: u32, out: *mut u64) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        if held > 1 || !ffi::can_write(out) {
            return Status::INVALID;
        }
        finish(
            out,
            with_seat(&seat, GroupFunction::HoldDrafting, |served, _| {
                served.hold_drafting(seat.slot, held == 1)
            }),
        )
    })
}

/// **ABI 86 `let_go_drafting`**: the host's gate let the seat's request go for good. The seat is admitted as every group
/// 22 word's, then the model's drafters let it go now (`ServedModel::let_go_drafting`): Gemma 4's (one card, every rank
/// of the dense group, the Stream engine's shared drafter) through the shared `DraftContexts::let_go_for_good`, the
/// hybrid's (one card, every rank of its group) by giving its ring back. `OK` with no effect where no drafter is attached.
extern "C" fn let_go_drafting(seat: *const SeatContextRepr) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(seat) else {
            return Status::INVALID;
        };
        finish_unit(with_seat(
            &seat,
            GroupFunction::LetGoDrafting,
            |served, _| served.let_go_drafting(seat.slot),
        ))
    })
}

/// **The rows one verify call of the model takes** (ABI 84, group 22): zero, the default, but on Gemma 4's dense program
/// on one card ([`crate::plugin::span::DENSE_GEMMA4_VERIFY_CALL_ROWS`]).
extern "C" fn verify_call_rows(workspace: *const SeatContextRepr, out: *mut u64) -> Status {
    crate::plugin::reason::word(|| {
        let Ok(seat) = read(workspace) else {
            return Status::INVALID;
        };
        if seat.slot != 0 {
            return Status::INVALID;
        }
        answering(out, || {
            with_seat_observing(&seat, GroupFunction::VerifyCallRows, |served, _| {
                Ok(served.verify_call_rows_answer())
            })
        })
    })
}

extern "C" fn set_disk_directory(
    load: tenta_device::plugin::repr::ModelLoadHandle,
    context: *const tenta_device::plugin::repr::ModelLoadContextRepr,
    directory: *const tenta_device::plugin::repr::DiskDirectoryRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let (Some(context), Some(directory)) = (ffi::read_in(context), ffi::read_in(directory))
        else {
            return Status::INVALID;
        };
        if directory.admit().is_err() {
            return Status::INVALID;
        }
        let Ok(path) = directory.directory().map(std::path::PathBuf::from) else {
            return Status::INVALID;
        };
        finish_unit((|| {
            let mut state = models();
            let dev = state.device_of_load(load)?;
            state.set_disk_directory(&dev, load, &context, path)
        })())
    })
}

/// **The disk tier's bytes a working set prices** (role 21's `tier`): only under the one budget (the seal opens a tier
/// there alone); as the one-depth store (no host store, `below_a_host_store` false) for the hybrid and the dense engine
/// alike, which open it by one body (`engine::tier_store::open_store_as_the_tier_of`); below a host store for the hybrid
/// alone, since a dense model opens no disk tier below its store (`span::stream_past_the_pool`).
pub(crate) const fn priced_tier_bytes(
    tier: Option<u64>,
    one_budget: bool,
    dense: bool,
    below_a_host_store: bool,
) -> Option<u64> {
    match tier {
        Some(bytes) if one_budget && !(dense && below_a_host_store) => Some(bytes),
        _ => None,
    }
}

/// **The disk-directory group (ABI 66, group 46).** Present because [`crate::plugin::capability`] declares it.
#[must_use]
pub(crate) fn disk_directory_table() -> tenta_device::plugin::api::DiskDirectoryApi {
    tenta_device::plugin::api::DiskDirectoryApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::DiskDirectoryApi>(),
        set_disk_directory: Some(set_disk_directory),
    }
}
