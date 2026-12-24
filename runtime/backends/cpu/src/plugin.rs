// =============================================================================
// File: plugin.rs
// Description: The `extern "C"` surface: fifty-eight functions, each one a guard, a pointer check
//              and a call into the executor. Nothing here decides anything.
// Example: let tables = plugin::tables();
// =============================================================================

//! This is the whole of the plugin's C surface. Three rules shape every function in it and none of
//! them is stated twice:
//!
//! - **a panic does not cross.** Every body runs inside [`tenta_device::plugin::ffi::guard`], which
//!   turns an unwind into `Status::PANIC`. That is the plugin's own half of the rule; the core has
//!   the other half.
//! - **a pointer is checked before it is read.** [`crate::ffi`] is the only place that dereferences
//!   one, and a pointer it will not read becomes `Status::INVALID`.
//! - **a refusal is a status and never a default.** Every arm maps a [`crate::error::CpuRefusal`]
//!   through [`crate::error::CpuRefusal::status`], and that function has no arm that can produce
//!   `Status::UNSUPPORTED`.
//!
//! Two function pointers in the telemetry table are deliberately null. `device_metrics` and
//! `utilization` are the two functions chapter 34 allows a present group to leave empty — "optional
//! metrics may be empty, health may not" — and this backend publishes neither, so it says so with
//! a null rather than with a fabricated number. `health` is not among them and is implemented.

use crate::capability;
use crate::error::CpuRefusal;
use crate::executor::{self, CoreCompletionCallback};
use crate::ffi;
use tenta_device::plugin::api::{
    AsyncStateResultRepr, BackendApi, BackendCreateInfo, BindInfoRepr, BlockRangeRepr,
    CapabilityBlobRepr, DeviceEntryRepr, DeviceListRepr, ExecutableApi, ExecuteInfoRepr,
    ExecuteResultRepr, HealthRepr, MaintenanceCommitInfoRepr, MemoryApi, ModelArtifactLoadApi,
    OptionalApiTable, PlacementCapabilitiesApi, PluginTables, QueuesEventsApi,
    SharedGraphWeightsApi, StateApi, TelemetryHealthApi, TensorGraphApi,
    WrongAnswerDeclarationRepr,
};
use tenta_device::plugin::ffi as core_ffi;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::hosting::ExecutionBuffers;
use tenta_device::plugin::lifecycle::LifecyclePhase;
use tenta_device::plugin::refusal::DeviceRefusalRecord;
use tenta_device::plugin::repr::{
    ArtifactRepr, BackendHandle, BackendSubmitIdentity, ContentHashRepr, DeviceHandle, EventHandle,
    ExecutableHandle, KvBlockBytesRepr, ModelShapeRepr, MutSliceRepr, PlacementCapabilitiesRepr,
    QueueHandle, RefusalReasonRepr, SecurityEnvelope, SliceRepr, StateHandle,
    StateRepresentationRequirementRepr, WorkingSetRepr,
};
use tenta_device::plugin::status::Status;

/// Writes an answer, or says the out-parameter could not be written.
fn answer<T>(out: *mut T, value: T) -> Status {
    if ffi::write_out(out, value) {
        Status::OK
    } else {
        Status::INVALID
    }
}

/// Turns a result into the status it crosses as, the refusal noted on the device's record by the shared rule.
fn finish<T>(out: *mut T, result: Result<T, CpuRefusal>) -> Status {
    match result {
        Ok(value) => answer(out, value),
        Err(refusal) => recorded(refusal),
    }
}

/// Runs `body` only when its answer can be delivered.
///
/// The order is the whole point. An out-parameter that cannot be written is a caller condition this
/// crate checks rather than assumes, and it used to be checked *after* the executor had already
/// run: the effect was published and the call answered `INVALID`, with nothing to roll it back. So
/// the check happens here, before `body` is called at all, and it is one function rather than a
/// line at each call site because a line at each call site is only as complete as whoever last
/// added one. `no_offered_function_publishes_an_effect_it_cannot_answer` drives the four worst
/// cases through a null out-parameter and reads the state back.
fn answering<T>(out: *mut T, body: impl FnOnce() -> Result<T, CpuRefusal>) -> Status {
    if !ffi::can_write(out) {
        return Status::INVALID;
    }
    finish(out, body())
}

/// Turns a result with no answer into the status it crosses as, the refusal noted on the device's record.
fn finish_unit(result: Result<(), CpuRefusal>) -> Status {
    match result {
        Ok(()) => Status::OK,
        Err(refusal) => recorded(refusal),
    }
}

thread_local! {
    /// Whether the word running on this thread has set the device's record ([`on_record`]).
    static WORD_NOTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// **A plugin word: its body, and the shared rule held for it** (ADR-0069 step 1; group 39: a refused word always
/// sets the device's record, its own or `NONE`). The body runs behind the boundary's panic guard; where it answers a
/// refusal and set no record itself (a bare status: an argument that cannot be read, an answer that cannot be
/// written, a row the word's own admission refuses), the record is set to `NONE`, so the record after a refused
/// word is that word's and never an earlier word's sentence. A word that noted its refusal keeps what it wrote, and
/// one that deliberately kept the standing record keeps that. `PARTIAL` is an answer, not a refusal.
///
/// Every word of this backend runs through it but `get_refusal_reason`, which reads the record and sets nothing.
/// The CPU is one device, so its one record is the device's: a status answered before any handle is resolved sets
/// `NONE` too.
pub(crate) fn word(body: impl FnOnce() -> Status) -> Status {
    WORD_NOTED.with(|noted| noted.set(false));
    let status = core_ffi::guard(body);
    let noted = WORD_NOTED.with(std::cell::Cell::take);
    if !noted && status != Status::OK && status != Status::PARTIAL {
        on_record(DeviceRefusalRecord::clear);
    }
    status
}

// ---- core ---------------------------------------------------------------------------------------

extern "C" fn create(info: *const BackendCreateInfo, out: *mut BackendHandle) -> Status {
    word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(info) = ffi::read_in(info) else {
            return Status::INVALID;
        };
        let mut state = executor::backend();
        match state.create(&info) {
            // The fault-injected shape: the call succeeds and writes nothing. The core's witness is
            // what turns that into a refusal, which is the property being probed.
            Ok(None) => Status::OK,
            Ok(Some(handle)) => answer(out, handle),
            Err(refusal) => refusal.status(),
        }
    })
}

extern "C" fn destroy(backend: BackendHandle) -> Status {
    word(|| finish_unit(executor::backend().destroy(backend)))
}

extern "C" fn probe(backend: BackendHandle, out: *mut DeviceListRepr) -> Status {
    word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let mut state = executor::backend();
        match state.probe(backend) {
            Ok(devices) => {
                // The descriptor is over a buffer this plugin owns and never resizes, so it stays
                // valid until `free_device_list` says the caller is done with it.
                let list = DeviceListRepr {
                    devices: SliceRepr::of(devices),
                };
                answer(out, list)
            }
            Err(refusal) => refusal.status(),
        }
    })
}

extern "C" fn free_device_list(backend: BackendHandle, _list: DeviceListRepr) -> Status {
    word(|| finish_unit(executor::backend().free_device_list(backend)))
}

extern "C" fn get_descriptor(device: DeviceHandle, out: *mut DeviceEntryRepr) -> Status {
    word(|| answering(out, || executor::backend().descriptor(device)))
}

extern "C" fn get_capabilities(device: DeviceHandle, out: *mut CapabilityBlobRepr) -> Status {
    word(|| {
        // What is reported is what the tables cover, computed from the tables. A number written
        // beside them could say more than they carry, and that is the false support the first row
        // of the conformance matrix is about.
        let predicates = capability::declared_predicates().bits();
        let scopes = capability::cpu_scopes().flags().bits();
        answering(out, || {
            executor::backend().capabilities(device, predicates, scopes)
        })
    })
}

extern "C" fn open_device(
    backend: BackendHandle,
    physical: u64,
    security: *const SecurityEnvelope,
    out: *mut DeviceHandle,
) -> Status {
    word(|| {
        let Some(security) = ffi::read_in(security) else {
            return Status::INVALID;
        };
        // the CPU is one device with a handle a registration: it has refused nothing when its FIRST handle opens,
        // and a further handle's open leaves the record of what it refused meanwhile
        let first = executor::backend().open_devices() == 0;
        let status = answering(out, || {
            executor::backend().open_device(backend, physical, security)
        });
        if first && status == Status::OK {
            on_record(DeviceRefusalRecord::clear);
        }
        status
    })
}

extern "C" fn close_device(device: DeviceHandle) -> Status {
    word(|| {
        let closed = executor::backend().close_device(device);
        // the device closes with its last handle
        if closed.is_ok() && executor::backend().open_devices() == 0 {
            on_record(DeviceRefusalRecord::clear);
        }
        finish_unit(closed)
    })
}

/// Moves this backend to the phase the core named.
///
/// The phase crosses as a `u32` because an enum's layout is not a C contract; a number this build
/// does not define is `INVALID` rather than a default phase.
extern "C" fn set_lifecycle_phase(backend: BackendHandle, phase: u32) -> Status {
    word(|| {
        let Some(phase) = LifecyclePhase::from_repr(phase) else {
            return Status::INVALID;
        };
        finish_unit(executor::backend().set_lifecycle_phase(backend, phase))
    })
}

// ---- memory -------------------------------------------------------------------------------------

extern "C" fn alloc(device: DeviceHandle, bytes: u64, out: *mut u64) -> Status {
    word(|| answering(out, || executor::backend().alloc(device, bytes)))
}

extern "C" fn free(device: DeviceHandle, allocation: u64) -> Status {
    word(|| finish_unit(executor::backend().free(device, allocation)))
}

extern "C" fn copy(
    device: DeviceHandle,
    from: u64,
    to: u64,
    bytes: u64,
    out: *mut EventHandle,
) -> Status {
    word(|| answering(out, || executor::backend().copy(device, from, to, bytes)))
}

extern "C" fn residency(
    device: DeviceHandle,
    allocation: u64,
    _mode: u32,
    out: *mut EventHandle,
) -> Status {
    word(|| answering(out, || executor::backend().residency(device, allocation)))
}

extern "C" fn import_external_memory(device: DeviceHandle, external: u64, out: *mut u64) -> Status {
    word(|| {
        answering(out, || {
            executor::backend().import_external_memory(device, external)
        })
    })
}

/// Copies host bytes into a device allocation.
///
/// One of the two functions in this ABI that move bytes between the host and a device. The slice is
/// read inside the call and copied; nothing about the caller's memory is kept.
extern "C" fn copy_from_host(
    device: DeviceHandle,
    allocation: u64,
    offset: u64,
    source: SliceRepr<u8>,
    out: *mut EventHandle,
) -> Status {
    word(|| {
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

/// Copies bytes out of a device allocation into host memory the caller owns.
extern "C" fn copy_to_host(
    device: DeviceHandle,
    allocation: u64,
    offset: u64,
    destination: MutSliceRepr<u8>,
    out: *mut EventHandle,
) -> Status {
    word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let answered = ffi::with_out_slice(destination, |slot| {
            executor::backend().copy_to_host(device, allocation, offset, slot)
        });
        match answered {
            Some(result) => finish(out, result),
            None => Status::INVALID,
        }
    })
}

// ---- queues and events --------------------------------------------------------------------------

extern "C" fn create_queue(device: DeviceHandle, kind: u32, out: *mut QueueHandle) -> Status {
    word(|| answering(out, || executor::backend().create_queue(device, kind)))
}

extern "C" fn destroy_queue(queue: QueueHandle) -> Status {
    word(|| finish_unit(executor::backend().destroy_queue(queue)))
}

extern "C" fn submit(
    queue: QueueHandle,
    identity: *const BackendSubmitIdentity,
    out: *mut EventHandle,
) -> Status {
    word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(value) = ffi::read_in(identity) else {
            return Status::INVALID;
        };
        // The leases the core pinned are read here. A submission whose lease descriptor cannot be
        // read is refused rather than run without the leases it claimed to hold.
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
    word(|| answering(out, || executor::backend().query_event(event)))
}

extern "C" fn wait_event(event: EventHandle, _timeout: u64) -> Status {
    word(|| finish_unit(executor::backend().wait_event(event)))
}

extern "C" fn cancel_event(event: EventHandle) -> Status {
    word(|| finish_unit(executor::backend().cancel_event(event)))
}

extern "C" fn register_callback(
    device: DeviceHandle,
    callback: CoreCompletionCallback,
    context: u64,
) -> Status {
    word(|| finish_unit(executor::backend().register_callback(device, callback, context)))
}

extern "C" fn unregister_callback(device: DeviceHandle, _context: u64) -> Status {
    word(|| {
        let mut state = executor::backend();
        if state.device_is_open(device).is_err() {
            return Status::INVALID;
        }
        state.unregister_callback();
        Status::OK
    })
}

/// Calls the core's callback, outside this plugin's lock, and records what it answered.
///
/// The core's handler runs on this thread. It answers with a status and it may not unwind; the
/// core's own guard is what makes that true. The status is read rather than dropped:
/// [`executor::CpuBackend::record_callback_status`] retires a handler that answered
/// `Status::PANIC`, because a handler that unwound once may not be given the next completion.
fn deliver(pending: Option<(CoreCompletionCallback, u32)>, identity: *const BackendSubmitIdentity) {
    if let Some((callback, context)) = pending {
        let answered = callback(identity, context);
        executor::backend().record_callback_status(answered);
    }
}

// ---- executable ---------------------------------------------------------------------------------

extern "C" fn compile_region(
    device: DeviceHandle,
    source: *const ArtifactRepr,
    out: *mut ExecutableHandle,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::CompileRegion) {
            return status;
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(artifact) = ffi::read_in(source) else {
            return Status::INVALID;
        };
        let mut backend = executor::backend();
        if artifact.hash == ContentHashRepr::ZERO && artifact.len == 0 {
            return match encoder_runtime::compile(&mut backend, device) {
                Ok(handle) => answer(out, handle),
                Err(e) => resident_refusal(e),
            };
        }
        finish(out, backend.compile_region(device, &artifact))
    })
}

extern "C" fn load_region(
    device: DeviceHandle,
    source: *const ArtifactRepr,
    out: *mut ExecutableHandle,
) -> Status {
    // A region of this backend is a program named by its own content address, so loading one and
    // compiling one are the same act. Two code paths that had to agree would be the pair this tree
    // has been bitten by; one function reached through two pointers cannot disagree with itself.
    compile_region(device, source, out)
}

extern "C" fn unload_region(executable: ExecutableHandle) -> Status {
    word(|| {
        let mut backend = executor::backend();
        if backend
            .residents()
            .executables
            .contains_key(&executable.0.raw)
        {
            if let Err(e) = encoder_runtime::executable(&backend, executable) {
                return e.status();
            }
            let model = backend.residents().executables[&executable.0.raw].model;
            if model
                .and_then(|(model, _)| backend.residents().models.get(&model))
                .and_then(|load| backend.residents().loads.get(load))
                .is_some_and(|record| record.claimed.iter().any(|claimed| *claimed))
            {
                return resident_refusal(encoder_load::CpuResidentError::busy(
                    "CPU encoder executable is in flight",
                ));
            }
            backend
                .residents_mut()
                .executables
                .remove(&executable.0.raw);
            return encoder_load::collect_released(&mut backend)
                .map_or_else(resident_refusal, |_| Status::OK);
        }
        finish_unit(backend.unload_region(executable))
    })
}

extern "C" fn get_binding_schema(
    executable: ExecutableHandle,
    out: *mut ContentHashRepr,
) -> Status {
    word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let backend = executor::backend();
        if backend
            .residents()
            .executables
            .contains_key(&executable.0.raw)
        {
            return match encoder_runtime::executable(&backend, executable) {
                Ok(row) => answer(out, row.schema),
                Err(e) => resident_refusal(e),
            };
        }
        finish(out, backend.binding_schema(executable))
    })
}

extern "C" fn bind(executable: ExecutableHandle, info: *const BindInfoRepr) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::Bind) {
            return status;
        }
        let Some(info) = ffi::read_in(info) else {
            return Status::INVALID;
        };
        let Ok(allocations) = core_ffi::read_slice(GroupFunction::Bind, info.allocations) else {
            return Status::INVALID;
        };
        let mut backend = executor::backend();
        if backend
            .residents()
            .executables
            .contains_key(&executable.0.raw)
        {
            return encoder_runtime::bind(&mut backend, executable, &info, &allocations)
                .map_or_else(resident_refusal, |_| Status::OK);
        }
        finish_unit(backend.bind(executable, &info, &allocations))
    })
}

extern "C" fn prepare_rebind(
    executable: ExecutableHandle,
    info: *const BindInfoRepr,
    out: *mut ExecutableHandle,
) -> Status {
    word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(info) = ffi::read_in(info) else {
            return Status::INVALID;
        };
        answering(out, || {
            executor::backend().prepare_rebind(executable, &info)
        })
    })
}

extern "C" fn publish_rebind(executable: ExecutableHandle, candidate: ExecutableHandle) -> Status {
    word(|| finish_unit(executor::backend().publish_rebind(executable, candidate)))
}

extern "C" fn abort_rebind(candidate: ExecutableHandle) -> Status {
    word(|| finish_unit(executor::backend().abort_rebind(candidate)))
}

extern "C" fn execute(
    executable: ExecutableHandle,
    info: *const ExecuteInfoRepr,
    out: *mut ExecuteResultRepr,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::Execute) {
            return status;
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(info) = ffi::read_in(info) else {
            return Status::INVALID;
        };
        if executor::backend()
            .residents()
            .executables
            .contains_key(&executable.0.raw)
        {
            // A hybrid's step (TF-P02-104 slice 3) and a speech model's decoder step (TF-P02-118):
            // the TFS2 payload in the one input buffer, the last token's logits row into the one
            // output buffer.
            let hybrid =
                crate::hybrid_words::is_hybrid_executable(&executor::backend(), executable)
                    || crate::dense_words::is_dense_executable(&executor::backend(), executable);
            if hybrid
                || crate::whisper_resident::is_speech_executable(&executor::backend(), executable)
            {
                if info.struct_size != std::mem::size_of::<ExecuteInfoRepr>() {
                    return Status::INVALID;
                }
                let Ok(preconditions) =
                    core_ffi::read_slice(GroupFunction::Execute, info.exact_preconditions)
                else {
                    return Status::INVALID;
                };
                let Ok(contracts) =
                    core_ffi::read_slice(GroupFunction::Execute, info.publication_contracts)
                else {
                    return Status::INVALID;
                };
                let Ok(inputs) = core_ffi::read_slice(GroupFunction::Execute, info.inputs) else {
                    return Status::INVALID;
                };
                let Ok(outputs) = core_ffi::read_slice(GroupFunction::Execute, info.outputs) else {
                    return Status::INVALID;
                };
                let step = if hybrid {
                    crate::hybrid_words::execute
                } else {
                    crate::whisper_resident::execute
                };
                let stepped = step(
                    executable,
                    &info.identity,
                    &preconditions,
                    contracts.len(),
                    &inputs,
                    &outputs,
                );
                return match stepped {
                    Ok(value) => answer(out, value),
                    Err(error) => resident_refusal(error),
                };
            }
            return resident_refusal(encoder_runtime::generation_refusal(
                &executor::backend(),
                executable,
            ));
        }
        if info.struct_size != std::mem::size_of::<ExecuteInfoRepr>() {
            return Status::INVALID;
        }
        let Ok(preconditions) =
            core_ffi::read_slice(GroupFunction::Execute, info.exact_preconditions)
        else {
            return Status::INVALID;
        };
        let Ok(contracts) =
            core_ffi::read_slice(GroupFunction::Execute, info.publication_contracts)
        else {
            return Status::INVALID;
        };
        let Ok(inputs) = core_ffi::read_slice(GroupFunction::Execute, info.inputs) else {
            return Status::INVALID;
        };
        let Ok(outputs) = core_ffi::read_slice(GroupFunction::Execute, info.outputs) else {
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
    word(|| {
        let mut backend = executor::backend();
        if backend
            .residents()
            .executables
            .contains_key(&executable.0.raw)
        {
            if let Err(error) = encoder_runtime::executable(&backend, executable) {
                return resident_refusal(error);
            }
            let Some(row) = backend
                .residents_mut()
                .executables
                .get_mut(&executable.0.raw)
            else {
                return Status::INVALID;
            };
            row.invalidated = true;
            return Status::OK;
        }
        finish_unit(backend.invalidate(executable))
    })
}

// ---- state --------------------------------------------------------------------------------------

extern "C" fn materialize_state(
    device: DeviceHandle,
    requirement: *const StateRepresentationRequirementRepr,
    out: *mut StateHandle,
) -> Status {
    word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(requirement) = ffi::read_in(requirement) else {
            return Status::INVALID;
        };
        answering(out, || {
            executor::backend().materialize_state(device, &requirement)
        })
    })
}

extern "C" fn bind_state(state: StateHandle, executable: ExecutableHandle) -> Status {
    word(|| finish_unit(executor::backend().bind_state(state, executable)))
}

extern "C" fn fork_state(state: StateHandle, out: *mut StateHandle) -> Status {
    word(|| answering(out, || executor::backend().fork_state(state)))
}

extern "C" fn append_state(
    state: StateHandle,
    range: *const BlockRangeRepr,
    out: *mut AsyncStateResultRepr,
) -> Status {
    word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(range) = ffi::read_in(range) else {
            return Status::INVALID;
        };
        let mut backend = executor::backend();
        let (event, representation) = match backend.append_state(state, &range) {
            Ok(answer) => answer,
            Err(refusal) => return refusal.status(),
        };
        async_answer(&backend, state, event, representation, out)
    })
}

extern "C" fn checkpoint_state(state: StateHandle, out: *mut ContentHashRepr) -> Status {
    word(|| answering(out, || executor::backend().checkpoint_state(state)))
}

extern "C" fn export_state(state: StateHandle, out: *mut AsyncStateResultRepr) -> Status {
    word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let mut backend = executor::backend();
        let (event, representation) = match backend.export_state(state) {
            Ok(answer) => answer,
            Err(refusal) => return refusal.status(),
        };
        async_answer(&backend, state, event, representation, out)
    })
}

extern "C" fn import_state(
    device: DeviceHandle,
    source: *const ContentHashRepr,
    out: *mut AsyncStateResultRepr,
) -> Status {
    word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(address) = ffi::read_in(source) else {
            return Status::INVALID;
        };
        // The refusal is the answer, and the answer is the report: this out-parameter carries an
        // event and its leases and no `StateHandle`, so a representation this call materialised
        // would be one nothing could address and nothing could release.
        // [`executor::CpuBackend::import_state`] says the rest, and
        // `evidence/TF-P02-028/abi-gaps.md` G7 is the entry it is reported under.
        finish_unit(executor::backend().import_state(device, &address))
    })
}

extern "C" fn release_state(state: StateHandle) -> Status {
    word(|| finish_unit(executor::backend().release_state(state)))
}

extern "C" fn maintenance_commit(
    state: StateHandle,
    info: *const MaintenanceCommitInfoRepr,
    out: *mut EventHandle,
) -> Status {
    word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(info) = ffi::read_in(info) else {
            return Status::INVALID;
        };
        if info.struct_size != std::mem::size_of::<MaintenanceCommitInfoRepr>() {
            return Status::INVALID;
        }
        let Ok(transitions) =
            core_ffi::read_slice(GroupFunction::MaintenanceCommit, info.transitions)
        else {
            return Status::INVALID;
        };
        answering(out, || {
            executor::backend().maintenance_commit(state, &info.safe_point, &transitions)
        })
    })
}

/// Writes an asynchronous state answer, with the leases that hold the object set together.
fn async_answer(
    backend: &executor::CpuBackend,
    state: StateHandle,
    event: EventHandle,
    representation_generation_lease: u64,
    out: *mut AsyncStateResultRepr,
) -> Status {
    let Ok(leases) = backend.async_leases(state) else {
        return Status::INVALID;
    };
    let result = AsyncStateResultRepr {
        struct_size: std::mem::size_of::<AsyncStateResultRepr>(),
        event,
        // The descriptor points into this state object's own buffer, which is replaced only by the
        // next asynchronous call on the same state. The core copies out of it before it returns,
        // which is the ownership rule of chapter 34 kept by construction.
        block_replica_leases: SliceRepr::of(leases),
        representation_generation_lease,
    };
    answer(out, result)
}

// ---- telemetry and health -----------------------------------------------------------------------

extern "C" fn health(device: DeviceHandle, out: *mut HealthRepr) -> Status {
    word(|| answering(out, || executor::backend().health(device)))
}

/// Says what this backend was told to do to its own answers: nothing, and it says so.
extern "C" fn wrong_answer_probes(
    device: DeviceHandle,
    names: MutSliceRepr<u8>,
    out: *mut WrongAnswerDeclarationRepr,
) -> Status {
    word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let (declared, probes) = match executor::backend().wrong_answer_declaration(device) {
            Ok(answer) => answer,
            Err(refusal) => return refusal.status(),
        };
        let text = probes.join(",");
        let bytes = text.as_bytes();
        if bytes.len() > names.len {
            let report = WrongAnswerDeclarationRepr {
                struct_size: std::mem::size_of::<WrongAnswerDeclarationRepr>(),
                declared: u32::from(declared),
                probe_count: probes.len() as u32,
                name_bytes: 0,
                required_name_bytes: bytes.len(),
            };
            return answer(out, report);
        }
        if !bytes.is_empty()
            && ffi::with_out_slice(names, |into| into[..bytes.len()].copy_from_slice(bytes))
                .is_none()
        {
            return Status::INVALID;
        }
        let report = WrongAnswerDeclarationRepr {
            struct_size: std::mem::size_of::<WrongAnswerDeclarationRepr>(),
            declared: u32::from(declared),
            probe_count: probes.len() as u32,
            name_bytes: bytes.len(),
            required_name_bytes: bytes.len(),
        };
        answer(out, report)
    })
}

extern "C" fn subscribe_events(
    device: DeviceHandle,
    _callback: extern "C" fn(u32, u64) -> Status,
    _context: u64,
) -> Status {
    word(|| {
        // This backend publishes no lifecycle events of its own: everything it does completes
        // inside the call that asked for it, so a subscriber would never be woken. The
        // subscription is accepted for a device that exists, refused for one that does not, and
        // refused while draining — the ABI classes `subscribe_events` as new work, and a
        // subscription is a callback. That this ABI gives a backend which publishes no events no
        // way to say so is a gap, and it is reported rather than answered with a fabricated `OK`.
        finish_unit(executor::backend().subscribe_events(device))
    })
}

// ---- placement capabilities (ADR-0039, ABI 14 group 18)
// ------------------------------------------

extern "C" fn get_placement_capabilities(
    device: DeviceHandle,
    out: *mut PlacementCapabilitiesRepr,
) -> Status {
    word(|| answering(out, || executor::backend().placement_capabilities(device)))
}

/// Native encoder cache storage is the declared FP16/FP16 pair.
extern "C" fn get_cache_encodings(
    device: DeviceHandle,
    out: *mut tenta_device::plugin::repr::CacheEncodingRowRepr,
) -> Status {
    word(|| answering(out, || executor::backend().cache_encodings(device)))
}

extern "C" fn get_kv_block_bytes(
    device: DeviceHandle,
    shape: *const ModelShapeRepr,
    key: u32,
    value: u32,
    out: *mut KvBlockBytesRepr,
) -> Status {
    word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(shape) = ffi::read_in(shape) else {
            return Status::INVALID;
        };
        if let Err(e) = executor::backend().device_is_open(device) {
            return e.status();
        }
        // a qwen35-hybrid's shape is the hybrid engine's, a closed Bielik shape the dense decoder's (TF-P02-104), every other the encoders'
        let sized = if shape.recurrence_present == 1 {
            crate::hybrid_resident::kv_block(&shape, key, value)
        } else if crate::dense_resident::is_dense_shape(&shape) {
            crate::dense_resident::kv_block(&shape, key, value)
        } else {
            crate::encoder_sizing::kv(&shape, key, value)
        };
        match sized {
            Ok(value) => answer(out, value),
            Err(e) => resident_refusal(e),
        }
    })
}
extern "C" fn working_set_bytes(
    device: DeviceHandle,
    shape: *const ModelShapeRepr,
    seats: u64,
    positions: u64,
    chunk: u64,
    out: *mut WorkingSetRepr,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::WorkingSetBytes) {
            return status;
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(shape) = ffi::read_in(shape) else {
            return Status::INVALID;
        };
        if let Err(e) = executor::backend().device_is_open(device) {
            return e.status();
        }
        let page = crate::placement::page_bytes();
        let mode = crate::placement::PoolMode::Seats;
        // a text encoder's working set is priced in the compute mode a load takes before its plan says otherwise
        let sized = if shape.recurrence_present == 1 {
            crate::hybrid_resident::working_set(mode, &shape, seats, positions, chunk, page)
        } else if crate::dense_resident::is_dense_shape(&shape) {
            crate::dense_resident::working_set(mode, &shape, seats, positions, chunk, page)
        } else {
            crate::encoder_sizing::working(
                mode,
                crate::encoder_int::Compute::of_load(None),
                &shape,
                seats,
                positions,
                chunk,
                page,
            )
        };
        match sized {
            Ok(value) => answer(out, value),
            // **A placement question's refusal is its answer**, printed by nobody here: a host
            // deriving its slot count asks past the seats the memory holds (ADR-0067) and
            // reads the refusal as the model's limit
            Err(e) => e.status(),
        }
    })
}

// ---- compute precision (ADR-0050, ABI 22 group 24) ------------------------------------------------

/// The rows this backend computes, written into the caller's destination, and their count.
extern "C" fn get_precision_capabilities(
    device: DeviceHandle,
    rows: MutSliceRepr<tenta_device::plugin::repr::PrecisionCapabilityRepr>,
    written: *mut u64,
) -> Status {
    word(|| {
        if !ffi::can_write(written) {
            return Status::INVALID;
        }
        if let Err(e) = executor::backend().device_is_open(device) {
            return e.status();
        }
        let answered = crate::precision::capability_rows();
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

/// **A model's working set under a plan** (group 24), priced from what the word is asked beside: only `pool-accounting`
/// (ABI 50) changes a figure of this backend's accounting (the one-budget accounting: no seat priced, every seat a record
/// of `P`, the answer growing with the ids by the id-bound tables alone), and a required entry it does not compute is
/// `UNSUPPORTED`. The manifest and the resident metadata it is asked beside (ABI 57 and 58) are verified against their
/// addresses, the metadata against the manifest's section too, then decoded for pricing ([`planned_working_set`]): a
/// text encoder's working set is its sealed program's, Whisper's and the vision tower's their manifest's geometry, and
/// `device_weight_bytes` the model charge a sealed load holds; a manifest or metadata that does not decode is `INVALID`.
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
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::PlanWorkingSetBytes) {
            return status;
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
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
        {
            return Status::INVALID;
        }
        if let Err(e) = executor::backend().device_is_open(device) {
            return e.status();
        }
        // the manifest and the resident metadata it names, decoded for pricing (they grant nothing)
        let (manifest_bytes, metadata_bytes) = match asked {
            None => (None, None),
            Some((manifest, metadata)) => (Some(manifest), metadata.map(|(bytes, _)| bytes)),
        };
        let manifest = match manifest_bytes.map(tenta_execution_artifact::ExecutionManifest::decode)
        {
            None => None,
            Some(Ok(manifest)) => Some(manifest),
            Some(Err(_)) => return Status::INVALID,
        };
        let metadata = match (metadata_bytes, &manifest) {
            (Some(bytes), Some(manifest)) => {
                match tenta_execution_artifact::ResidentMetadata::decode_named(bytes, manifest) {
                    Ok(metadata) => Some(metadata),
                    Err(_) => return Status::INVALID,
                }
            }
            _ => None,
        };
        // **The plan is the accounting's only channel** (ABI 50): no workspace exists yet, so
        // `pool-accounting` alone says one budget, and nothing here is refused for it
        // resolved as the model's load resolves it: a decoder whose decode is a mode of its own names its prompt's
        // product here and is not refused for a decode in the other
        let family = crate::precision::PlanFamily::priced(
            manifest
                .as_ref()
                .and_then(crate::encoder_load::manifest_profile_kind),
            shape.recurrence_present == 1,
        );
        let (mode, compute, disk_bytes) = match family.resolve(&plan) {
            Ok(chosen) => (
                chosen.pool_mode(),
                crate::encoder_int::Compute::of_load(chosen.compute),
                chosen.disk_bytes,
            ),
            // named as the load would name it: this word is asked first, so its answer is the one the operator reads
            Err(reason) => return priced_plan_refusal(reason),
        };
        let model = manifest
            .as_ref()
            .zip(manifest_bytes)
            .map(|(manifest, bytes)| Manifested {
                manifest,
                encoded: bytes.len() as u64,
                metadata: metadata.as_ref(),
            });
        let page = crate::placement::page_bytes();
        match planned_working_set((mode, compute), &shape, model, (seats, positions), page)
            .and_then(|sized| with_kv_tier(sized, &shape, disk_bytes, page))
            .and_then(|sized| with_parts(sized, &shape, positions, disk_bytes > 0, page))
        {
            Ok(value) => answer(out, value),
            Err(e) => e.status(),
        }
    })
}

/// **A working set with the key/value disk tier the plan names** (role 21's `bytes`, zero for none): for a model that
/// takes the role (the hybrid and the dense decoder: `encoder_load::disk_store_refusal`), what the tier holds in host memory
/// (`kv_tier::TierFigures`: the store's seals and scratch, the stream window, the copy buffer), page charged as the seal
/// charges it, one pass-scratch part of four allocations (the seals, the scratch block, the window's two planes; the
/// copy buffer is the copy thread's, made a copy at a time and counted with them). A plan without the role is answered
/// unchanged, and so is a model with no pool (its load refuses the role).
///
/// # Errors
///
/// `INVALID` where the shape is not the family's or a figure is past a word.
pub(crate) fn with_kv_tier(
    mut sized: WorkingSetRepr,
    shape: &ModelShapeRepr,
    disk_bytes: u64,
    page: u64,
) -> Result<WorkingSetRepr, crate::encoder_load::CpuResidentError> {
    use crate::encoder_load::CpuResidentError;
    if disk_bytes == 0 {
        return Ok(sized);
    }
    let (layers, row) = if shape.recurrence_present == 1 {
        let (widths, _, attention_layers) = crate::hybrid_resident::declared_shape(shape)?;
        (attention_layers, widths.kv())
    } else if crate::dense_resident::is_dense_shape(shape) {
        // (every layer of a dense decoder attends, its row the cache's: `DenseProgram::kv_pool`)
        let widths = crate::dense_resident::declared_shape(shape)?;
        let word = |figure: u64| {
            usize::try_from(figure)
                .map_err(|_| CpuResidentError::invalid("a dense shape's figure is past a word"))
        };
        (word(widths.layers)?, word(widths.kv_elements)?)
    } else {
        return Ok(sized);
    };
    let past =
        || CpuResidentError::invalid("the working set with the key/value disk tier overflows");
    let tier = crate::kv_tier::TierFigures::planned(layers, row, disk_bytes)
        .ok_or_else(past)?
        .resident_bytes()?;
    let tier = crate::memory_budget::charge(tier, page).map_err(|_| past())?;
    sized.bytes = sized.bytes.checked_add(tier).ok_or_else(past)?;
    sized.budgeted = sized.budgeted.checked_add(tier).ok_or_else(past)?;
    sized.pass_scratch_bytes = sized
        .pass_scratch_bytes
        .checked_add(tier)
        .ok_or_else(past)?;
    sized.allocations = sized.allocations.checked_add(4).ok_or_else(past)?;
    Ok(sized)
}

/// **A working set with the load's parts scratch** (`HybridProgram::parts`, `DenseProgram::parts`): the scores and sums
/// of a row group attended part by part, one buffer a load, priced where a pass of the load reads a context in parts
/// (`hybrid_engine::reads_in_parts`: the plan names the disk tier, or the window's keys reach the in-memory
/// threshold), by the figure the seal charges
/// (`encoder_load::charge_parts`); one pass-scratch part of one allocation. Any other model and a shorter window are
/// answered unchanged.
///
/// # Errors
///
/// `INVALID` where the shape is not the family's or a figure is past a word.
pub(crate) fn with_parts(
    mut sized: WorkingSetRepr,
    shape: &ModelShapeRepr,
    positions: u64,
    tiered: bool,
    page: u64,
) -> Result<WorkingSetRepr, crate::encoder_load::CpuResidentError> {
    use crate::encoder_load::CpuResidentError;
    let past = || CpuResidentError::invalid("the working set with the parts scratch overflows");
    let (widths, tiered) = if shape.recurrence_present == 1 {
        let (widths, _, _) = crate::hybrid_resident::declared_shape(shape)?;
        (widths.parts(), tiered)
    } else if crate::dense_resident::is_dense_shape(shape) {
        let widths = crate::dense_resident::declared_shape(shape)?;
        (widths.parts().ok_or_else(past)?, tiered)
    } else {
        return Ok(sized);
    };
    let positions = usize::try_from(positions).map_err(|_| past())?;
    let parts = crate::hybrid_engine::parts_bytes(widths, positions, tiered).ok_or_else(past)?;
    if parts == 0 {
        return Ok(sized);
    }
    let parts = crate::memory_budget::charge(parts, page).map_err(|_| past())?;
    sized.bytes = sized.bytes.checked_add(parts).ok_or_else(past)?;
    sized.budgeted = sized.budgeted.checked_add(parts).ok_or_else(past)?;
    sized.pass_scratch_bytes = sized
        .pass_scratch_bytes
        .checked_add(parts)
        .ok_or_else(past)?;
    sized.allocations = sized.allocations.checked_add(1).ok_or_else(past)?;
    Ok(sized)
}

/// **What the working-set word is asked beside**, decoded for pricing: the model's manifest, the length of its encoding,
/// and the resident metadata it names where the word carries it.
#[derive(Clone, Copy)]
pub(crate) struct Manifested<'a> {
    pub manifest: &'a tenta_execution_artifact::ExecutionManifest,
    pub encoded: u64,
    pub metadata: Option<&'a tenta_execution_artifact::ResidentMetadata>,
}

/// **The working set group 24 answers** for `shape` under the plan's pool kind and compute mode, at `seats` seats (ids
/// under one budget) of `positions` positions, beside `model` where the word carries the manifest:
///
/// - a text encoder beside its resident metadata: its sealed program's running requests
///   ([`crate::encoder::sealed_request_widths`] through [`crate::encoder_sizing::program_working`]), what the seal
///   re-cuts the reservation to (the owner's decision of 2026-11-16), less the caches, which are the pool's;
/// - Whisper beside its manifest: its begin's workspace over the manifest's geometry
///   ([`crate::whisper_resident::working_set`]);
/// - the vision tower beside its manifest: its one pool and working window ([`crate::vision_resident::workspace_of`]);
/// - everything else, and every model without a manifest, from the shape as before (the hybrid's and the dense
///   decoder's sizing, a Whisper release's one-budget tables, the encoders' sizing).
///
/// Beside a manifest of a profile the CPU loads, `device_weight_bytes` is the model charge its sealed load holds
/// ([`crate::encoder_load::model_charge`]'s `sealed`: the weights span, the bookkeeping promise less the constants' map;
/// every family's begin and seal charge the model alike), Whisper's 8-bit encoder planes beside it under the integer
/// product; the text encoders' optional prepared tiles (`weights_prepared`) apart, and zero (the arena) for a figure past
/// the machine's `MemTotal`, which the begin refuses by name.
///
/// # Errors
///
/// `INVALID` where the geometry is not one the family's begin admits or the figures overflow.
pub(crate) fn planned_working_set(
    (mode, compute): (crate::placement::PoolMode, crate::encoder_int::Compute),
    shape: &ModelShapeRepr,
    model: Option<Manifested<'_>>,
    (seats, positions): (u64, u64),
    page: u64,
) -> Result<WorkingSetRepr, crate::encoder_load::CpuResidentError> {
    use crate::encoder_load::CpuResidentError;
    use tenta_execution_artifact::ResidentProfileKind as Kind;
    let kind = model.and_then(|model| crate::encoder_load::manifest_profile_kind(model.manifest));
    // the chunk is the backend's own: the figures do not depend on a plan
    let chunk = tenta_device::plugin::repr::BATCHED_PREFILL_MAX_CHUNK_TOKENS.min(positions.max(1));
    let mut sized = match (kind, model) {
        (
            Some(kind @ (Kind::Qwen3Dense | Kind::LlamaBidirectional | Kind::GemmaEmbedding2)),
            Some(Manifested {
                metadata: Some(metadata),
                ..
            }),
        ) => {
            let widths = crate::encoder::sealed_request_widths(kind, metadata, compute)
                .map_err(|e| CpuResidentError::invalid(e.to_string()))?;
            let mut working = crate::encoder_sizing::program_working(
                mode,
                &widths,
                shape,
                (seats, positions, chunk),
                page,
            )?;
            // **the prepared Q8 tiles the model wants** (ABI 51's `weights_prepared_bytes`, a second layout of the weights
            // outside the attributed parts; the coordinator's ruling of 2026-11-22: on the CPU they are part of its weights,
            // so the host places them before it cuts `P`, and the begin's room, held to the device ceiling's, keeps them)
            if let Some(Manifested { manifest, .. }) = model {
                working.weights_prepared_bytes =
                    crate::encoder_sizing::prepared_tiles(manifest, page)?;
            }
            working
        }
        (Some(Kind::WhisperEncoderDecoder), Some(model)) => crate::whisper_resident::working_set(
            &crate::whisper_resident::ManifestGeometry::of(model.manifest)?,
            mode,
            seats,
            positions,
            page,
        )?,
        (Some(Kind::QwenVisionTower), Some(model)) => {
            let bytes = crate::vision_resident::workspace_of(
                model.manifest,
                shape,
                seats,
                positions,
                page,
            )?;
            // ABI 51: the one pool of image rows and the one working window are the tower's pass buffers, the same for
            // any number of seats (C1.3), each one allocation
            crate::memory_budget::priced(&tenta_pool_runtime::WorkingParts {
                pass_scratch: vec![bytes],
                allocations: Some(2),
                ..tenta_pool_runtime::WorkingParts::default()
            })?
        }
        // a post-norm encoder's workspace is one encode's working rows at the window, the same for any number of seats,
        // as its begin reserves it (`post_norm_resident::begin_workspace`): one pass buffer, one charge
        (Some(Kind::PostNormEncoder), Some(_)) => {
            let bytes = crate::post_norm_resident::workspace_charge(
                shape,
                positions.min(crate::capability::ENCODER_WINDOW),
                page,
            )?;
            crate::memory_budget::priced(&tenta_pool_runtime::WorkingParts {
                pass_scratch: vec![bytes],
                allocations: Some(1),
                ..tenta_pool_runtime::WorkingParts::default()
            })?
        }
        _ => shape_working_set((mode, compute), shape, (seats, positions, chunk), page)?,
    };
    if let (Some(kind), Some(model)) = (kind, model) {
        let mut weights = sealed_model_charge(model, page)?;
        // Whisper's 8-bit encoder planes are a second layout the model holds whenever the plan keeps the integer product
        // (its begin promises them with the model's charge and its seal backs them; this word cannot leave them to
        // `weights_prepared`, which this word answers zero)
        if kind == Kind::WhisperEncoderDecoder && compute == crate::encoder_int::Compute::Int {
            let planes = crate::whisper_resident::plane_charge(
                &crate::whisper_resident::ManifestGeometry::of(model.manifest)?,
                page,
            )?;
            weights = weights
                .checked_add(planes)
                .ok_or_else(|| CpuResidentError::invalid("CPU model charge"))?;
        }
        // a model past the machine's memory is the begin's to refuse by name: the word answers the manifest's arena (zero),
        // never a figure past the device's total, which the adapter fences
        let total = crate::placement::PlacementFigures::read()
            .total
            .unwrap_or(u64::MAX);
        sized.device_weight_bytes = if weights > total { 0 } else { weights };
    }
    Ok(sized)
}

/// **The model charge a sealed load of the manifest holds** ([`crate::encoder_load::model_charge`]): its weights and
/// constants spans, its encoding's and its resident metadata section's lengths, as the begin reads them.
fn sealed_model_charge(
    model: Manifested<'_>,
    page: u64,
) -> Result<u64, crate::encoder_load::CpuResidentError> {
    use crate::encoder_load::CpuResidentError;
    let span = |ordinal: u32| {
        model
            .manifest
            .spans
            .iter()
            .find(|span| span.ordinal == ordinal)
            .map(|span| span.length)
            .ok_or_else(|| CpuResidentError::invalid("CPU manifest spans"))
    };
    let metadata = model
        .manifest
        .sections
        .iter()
        .find(|section| section.kind == 1)
        .map(|section| section.length)
        .ok_or_else(|| CpuResidentError::invalid("CPU metadata section"))?;
    Ok(
        crate::encoder_load::model_charge(span(0)?, span(1)?, model.encoded, metadata, page)?
            .sealed,
    )
}

/// **The working set the shape alone says** (group 24 without a manifest, or for a family the manifest does not price): a
/// Whisper release's one-budget tables, the hybrid's and the dense decoder's sizing, else the encoders'.
fn shape_working_set(
    (mode, compute): (crate::placement::PoolMode, crate::encoder_int::Compute),
    shape: &ModelShapeRepr,
    (seats, positions, chunk): (u64, u64, u64),
    page: u64,
) -> Result<WorkingSetRepr, crate::encoder_load::CpuResidentError> {
    // **a Whisper release under one budget is what its begin reserves for the workspace** (the
    // id-bound tables, no seat: `whisper_resident::one_budget_working_set`; its encoder planes are
    // the model's, `weights_prepared` zero, ABI 51); every other pool kind's answer for it is the
    // encoders' sizing, as before
    if mode == crate::placement::PoolMode::OneBudget
        && let Some(sized) =
            crate::whisper_resident::one_budget_working_set(shape, seats, positions, page)
    {
        return sized;
    }
    if shape.recurrence_present == 1 {
        crate::hybrid_resident::working_set(mode, shape, seats, positions, chunk, page)
    } else if crate::dense_resident::is_dense_shape(shape) {
        crate::dense_resident::working_set(mode, shape, seats, positions, chunk, page)
    } else {
        crate::encoder_sizing::working(mode, compute, shape, seats, positions, chunk, page)
    }
}

/// A load's plan, admitted whole before the backend reads it, and the answer written into the
/// caller's destination of the plan's length. A required entry this backend does not compute is
/// `UNSUPPORTED`, with nothing changed. The arena the answer carries (ABI 69) is zero: the plan
/// reaches a resident load alone (a graph load is refused), and a resident load has no graph arena.
extern "C" fn set_precision_plan(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    plan: SliceRepr<tenta_device::plugin::repr::PrecisionRoleRepr>,
    answer_to: MutSliceRepr<tenta_device::plugin::repr::PrecisionRoleRepr>,
    arena_out: *mut u64,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::SetPrecisionPlan) {
            return status;
        }
        if !ffi::can_write(arena_out) {
            return Status::INVALID;
        }
        let Some(context) = ffi::read_in(context) else {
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
        let answered =
            match encoder_load::set_precision_plan(&mut executor::backend(), load, &context, &plan)
            {
                Ok(answered) => answered,
                Err(e) => return resident_refusal(e),
            };
        ffi::with_out_values(answer_to, |into| {
            if into.len() != answered.len() {
                return Status::INVALID;
            }
            into.copy_from_slice(&answered);
            if ffi::write_out(arena_out, 0) {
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
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::GetPrecisionPlan) {
            return status;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        if !ffi::can_write(written) {
            return Status::INVALID;
        }
        let effective = match encoder_load::get_precision_plan(&executor::backend(), &seat) {
            Ok(effective) => effective,
            Err(e) => return resident_refusal(e),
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

/// **The compute-precision group (ADR-0050, group 24)**: the activation format of the dense
/// encoders' products, and the native path for every other role.
#[must_use]
pub fn compute_precision_table() -> tenta_device::plugin::api::ComputePrecisionApi {
    tenta_device::plugin::api::ComputePrecisionApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::ComputePrecisionApi>(),
        get_precision_capabilities: Some(get_precision_capabilities),
        plan_working_set_bytes: Some(plan_working_set_bytes),
        set_precision_plan: Some(set_precision_plan),
        get_precision_plan: Some(get_precision_plan),
    }
}

// ---- seat lifecycle (ABI 41 group 38, ADR-0067 step 3) -------------------------------------------

/// The lowest seat id nobody holds, with its memory, or `OK` with the pool that could not give.
extern "C" fn acquire_seat(
    workspace: *const SeatContextRepr,
    out: *mut tenta_device::plugin::repr::SeatAcquireRepr,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::AcquireSeat) {
            return status;
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(context) = ffi::read_in(workspace) else {
            return Status::INVALID;
        };
        match crate::seat_lifecycle::acquire(&mut executor::backend(), &context) {
            Ok(value) => answer(out, value),
            Err(e) => resident_refusal(e),
        }
    })
}

/// Gives an acquired seat and its memory back; `INVALID` for one nobody acquired, `BUSY` while it
/// is in use or holds positions.
extern "C" fn retire_seat(seat: *const SeatContextRepr) -> Status {
    word(|| {
        // giving a seat back is draining's own business: it is not new work and is served
        let Some(context) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        resident_status(crate::seat_lifecycle::retire(
            &mut executor::backend(),
            &context,
        ))
    })
}

/// How many more seats `acquire_seat` could take, the id range's bound and a seat's cost (advisory).
extern "C" fn get_seat_supply(
    workspace: *const SeatContextRepr,
    out: *mut tenta_device::plugin::repr::SeatSupplyRepr,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::GetSeatSupply) {
            return status;
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(context) = ffi::read_in(workspace) else {
            return Status::INVALID;
        };
        match crate::seat_lifecycle::supply(&executor::backend(), &context) {
            Ok(value) => answer(out, value),
            Err(e) => resident_refusal(e),
        }
    })
}

/// **The seat-lifecycle group (ABI 41, group 38)**.
#[must_use]
pub fn seat_lifecycle_table() -> tenta_device::plugin::api::SeatLifecycleApi {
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

// ---- greedy rows (ABI 32 group 33, ADR-0063) -------------------------------------------------------

/// The rows of a greedy call as the caller handed them (the entries flagged `0`), possibly none.
fn with_greedy_rows<R>(
    destinations: &[MutSliceRepr<f32>],
    body: impl FnOnce(&mut [&mut [f32]]) -> R,
) -> Option<R> {
    if destinations.is_empty() {
        return Some(body(&mut []));
    }
    ffi::with_out_rows(destinations, body)
}

/// The records of a greedy call (the entries flagged `1`), possibly none.
fn with_greedy_answers<R>(
    answers: MutSliceRepr<tenta_device::plugin::repr::GreedyPickRepr>,
    body: impl FnOnce(&mut [tenta_device::plugin::repr::GreedyPickRepr]) -> R,
) -> Option<R> {
    if answers.len == 0 {
        return Some(body(&mut []));
    }
    ffi::with_out_values(answers, body)
}

/// **`step_greedy`**: `step_rows` with a flag a step; a flagged step answers its greedy pick.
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
    word(|| {
        let function = GroupFunction::StepGreedy;
        if let Some(status) = drain_gate(function) {
            return status;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        let (Ok(steps), Ok(picks)) = (
            core_ffi::read_slice(function, steps),
            core_ffi::read_slice(function, picks),
        ) else {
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
        {
            let backend = executor::backend();
            if let Err(error) = encoder_runtime::seat_load(&backend, &seat, function) {
                return resident_refusal(error);
            }
            if !crate::hybrid_words::is_hybrid_seat(&backend, &seat)
                && !crate::dense_words::is_dense_seat(&backend, &seat)
                && !crate::whisper_resident::is_speech_seat(&backend, &seat)
            {
                return resident_refusal(encoder_runtime::generation_refusal(&backend, executable));
            }
        }
        let Some(Some(Some(status))) = with_greedy_rows(&destinations, |words| {
            with_greedy_answers(answers, |records| {
                ffi::with_out_slice(presence, |marks| {
                    match crate::greedy_rows::step_greedy(
                        executable, &seat, &steps, &picks, words, records, marks,
                    ) {
                        Ok(written) => answer(out, written),
                        Err(error) => resident_refusal(error),
                    }
                })
            })
        }) else {
            return Status::INVALID;
        };
        status
    })
}

/// **`prefill_greedy`**: `prefill_rows` with a flag a chunk; a flagged deciding chunk answers its
/// greedy pick.
extern "C" fn prefill_greedy(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    chunks: SliceRepr<tenta_device::plugin::repr::PrefillChunkRepr>,
    picks: SliceRepr<u8>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    answers: MutSliceRepr<tenta_device::plugin::repr::GreedyPickRepr>,
    out: *mut u64,
) -> Status {
    word(|| {
        let function = GroupFunction::PrefillGreedy;
        if let Some(status) = drain_gate(function) {
            return status;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        const MOST_CHUNKS: usize = tenta_device::plugin::repr::BATCHED_PREFILL_MAX_CHUNKS as usize;
        let Ok(chunks) = core_ffi::with_slice_bounded(function, chunks, MOST_CHUNKS, |borrowed| {
            Ok(borrowed.to_vec())
        }) else {
            return Status::INVALID;
        };
        let Ok(picks) = core_ffi::read_slice(function, picks) else {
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
        let mut owned = Vec::with_capacity(chunks.len());
        for chunk in &chunks {
            let Ok(tokens) = core_ffi::read_slice(function, chunk.tokens) else {
                return Status::INVALID;
            };
            owned.push((
                chunk.slot,
                chunk.deciding(),
                chunk.first_position,
                chunk.prompt_end,
                tokens,
            ));
        }
        let planned: Vec<tenta_device::plugin::repr::PrefillChunkInput<'_>> = owned
            .iter()
            .map(|(slot, decides, first, prompt_end, tokens)| {
                tenta_device::plugin::repr::PrefillChunkInput {
                    slot: *slot,
                    decides: *decides,
                    decode_row: false,
                    first_position: *first,
                    tokens,
                    prompt_end: *prompt_end,
                }
            })
            .collect();
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        {
            let backend = executor::backend();
            if let Err(error) = encoder_runtime::seat_load(&backend, &seat, function) {
                return resident_refusal(error);
            }
            if !crate::hybrid_words::is_hybrid_seat(&backend, &seat)
                && !crate::dense_words::is_dense_seat(&backend, &seat)
                && !crate::whisper_resident::is_speech_seat(&backend, &seat)
            {
                return resident_refusal(encoder_runtime::generation_refusal(&backend, executable));
            }
        }
        let Some(Some(status)) = with_greedy_rows(&destinations, |words| {
            with_greedy_answers(answers, |records| match crate::greedy_rows::prefill_greedy(
                executable, &seat, &planned, &picks, words, records,
            ) {
                Ok(written) => answer(out, written),
                Err(error) => resident_refusal(error),
            })
        }) else {
            return Status::INVALID;
        };
        status
    })
}

/// **The greedy-rows group (ABI 32, group 33)**: `verify_greedy` is null, the group having no
/// speculative verify beside it on this backend.
#[must_use]
pub fn greedy_rows_table() -> tenta_device::plugin::api::GreedyRowsApi {
    tenta_device::plugin::api::GreedyRowsApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::GreedyRowsApi>(),
        step_greedy: Some(step_greedy),
        prefill_greedy: Some(prefill_greedy),
        verify_greedy: None,
    }
}

// ---- cache sharing and recurrent snapshots (ABI 26 group 28, ABI 27 group 29; ADR-0052, ADR-0053) ----

/// The seat a group 28 word names, with the word's own admission.
fn share_seat_of(
    share: *const tenta_device::plugin::repr::PrefixShareRepr,
    function: GroupFunction,
) -> Result<(tenta_device::plugin::repr::PrefixShareRepr, SeatContextRepr), Status> {
    let p = ffi::read_in(share).ok_or(Status::INVALID)?;
    p.admit(function).map_err(|_| Status::INVALID)?;
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: p.security,
        device_incarnation: p.device_incarnation,
        model: p.model,
        workspace: p.workspace,
        slot: p.slot,
        reserved: 0,
    };
    encoder_runtime::seat_load(&executor::backend(), &seat, function).map_err(|e| e.status())?;
    Ok((p, seat))
}

/// `publish_prefix`: on a hybrid seat a copy of the seat at the handle's positions, on every other seat a miss.
extern "C" fn publish_prefix(
    share: *const tenta_device::plugin::repr::PrefixShareRepr,
    out: *mut u32,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::PublishPrefix) {
            return status;
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let (share, seat) = match share_seat_of(share, GroupFunction::PublishPrefix) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut backend = executor::backend();
        if !crate::hybrid_words::is_hybrid_seat(&backend, &seat) {
            drop(backend);
            return answer(out, 0);
        }
        match crate::hybrid_words::publish(&mut backend, &share) {
            Ok(value) => {
                drop(backend);
                answer(out, value)
            }
            Err(error) => resident_refusal(error),
        }
    })
}

/// `attach_prefix`: the handle's copy into an empty hybrid seat; `0` for anything else.
extern "C" fn attach_prefix(
    share: *const tenta_device::plugin::repr::PrefixShareRepr,
    out: *mut u64,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::AttachPrefix) {
            return status;
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let (share, seat) = match share_seat_of(share, GroupFunction::AttachPrefix) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut backend = executor::backend();
        if !crate::hybrid_words::is_hybrid_seat(&backend, &seat) {
            drop(backend);
            return answer(out, 0);
        }
        match crate::hybrid_words::attach(&mut backend, &share) {
            Ok(value) => {
                drop(backend);
                answer(out, value)
            }
            Err(error) => resident_refusal(error),
        }
    })
}

/// `drop_prefix`: the handle's copy given back.
extern "C" fn drop_prefix(
    share: *const tenta_device::plugin::repr::PrefixShareRepr,
    out: *mut u32,
) -> Status {
    word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let (share, seat) = match share_seat_of(share, GroupFunction::DropPrefix) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut backend = executor::backend();
        if !crate::hybrid_words::is_hybrid_seat(&backend, &seat) {
            drop(backend);
            return answer(out, 0);
        }
        match crate::hybrid_words::drop_published(&mut backend, &share) {
            Ok(value) => {
                drop(backend);
                answer(out, value)
            }
            Err(error) => resident_refusal(error),
        }
    })
}

/// `get_prefix_holding`: what a drop and a cut to nothing would free.
extern "C" fn get_prefix_holding(
    share: *const tenta_device::plugin::repr::PrefixShareRepr,
    out: *mut tenta_device::plugin::repr::PrefixHoldingRepr,
) -> Status {
    word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let (share, seat) = match share_seat_of(share, GroupFunction::GetPrefixHolding) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let backend = executor::backend();
        let holding = if crate::hybrid_words::is_hybrid_seat(&backend, &seat) {
            crate::hybrid_words::holding(&backend, &share)
        } else {
            Ok(tenta_device::plugin::repr::PrefixHoldingRepr {
                struct_size: std::mem::size_of::<tenta_device::plugin::repr::PrefixHoldingRepr>(),
                handle_freeable: 0,
                seat_freeable: 0,
            })
        };
        drop(backend);
        match holding {
            Ok(value) => answer(out, value),
            Err(error) => resident_refusal(error),
        }
    })
}

/// **The cache-sharing group (ABI 26, group 28)**.
#[must_use]
pub fn cache_sharing_table() -> tenta_device::plugin::api::CacheSharingApi {
    tenta_device::plugin::api::CacheSharingApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::CacheSharingApi>(),
        publish_prefix: Some(publish_prefix),
        attach_prefix: Some(attach_prefix),
        drop_prefix: Some(drop_prefix),
        get_prefix_holding: Some(get_prefix_holding),
        // ABI 59: null, no host key/value store to spill a cached prefix into
        spill_prefix: None,
    }
}

/// `set_snapshot_budget`: the host bytes the published copies may hold.
extern "C" fn set_snapshot_budget(seat: *const SeatContextRepr, bytes: u64) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::SetSnapshotBudget) {
            return status;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        let mut backend = executor::backend();
        if let Err(error) =
            encoder_runtime::seat_load(&backend, &seat, GroupFunction::SetSnapshotBudget)
        {
            return resident_refusal(error);
        }
        if !crate::hybrid_words::is_hybrid_seat(&backend, &seat) {
            return Status::OK;
        }
        resident_status(crate::hybrid_words::set_snapshot_budget(
            &mut backend,
            &seat,
            bytes,
        ))
    })
}

/// `get_snapshot_store`: the shape of the store, from the load alone.
extern "C" fn get_snapshot_store(
    seat: *const SeatContextRepr,
    out: *mut tenta_device::plugin::repr::SnapshotStoreRepr,
) -> Status {
    word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        let backend = executor::backend();
        if let Err(error) =
            encoder_runtime::seat_load(&backend, &seat, GroupFunction::GetSnapshotStore)
        {
            return resident_refusal(error);
        }
        let store = if crate::hybrid_words::is_hybrid_seat(&backend, &seat) {
            crate::hybrid_words::snapshot_store(&backend, &seat)
        } else {
            Ok(tenta_device::plugin::repr::SnapshotStoreRepr {
                struct_size: std::mem::size_of::<tenta_device::plugin::repr::SnapshotStoreRepr>(),
                page_bytes: 0,
                pages: 0,
                held: 0,
                grid_positions: 1,
                residence: tenta_device::plugin::repr::SnapshotStoreRepr::RESIDENCE_HOST,
                flags: 0,
            })
        };
        drop(backend);
        match store {
            Ok(value) => answer(out, value),
            Err(error) => resident_refusal(error),
        }
    })
}

/// **The recurrent-snapshots group (ABI 27, group 29)**.
#[must_use]
pub fn recurrent_snapshots_table() -> tenta_device::plugin::api::RecurrentSnapshotsApi {
    tenta_device::plugin::api::RecurrentSnapshotsApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::RecurrentSnapshotsApi>(),
        set_snapshot_budget: Some(set_snapshot_budget),
        get_snapshot_store: Some(get_snapshot_store),
    }
}

// ---- asynchronous steps (ABI 36 group 35, ADR-0064), completed inside the enqueue --------------------

/// `enqueue_step_rows`: the steps run now, their rows kept under the host's ticket.
extern "C" fn enqueue_step_rows(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<BatchedStepRepr>,
    ticket: u64,
) -> Status {
    word(|| {
        let function = GroupFunction::EnqueueStepRows;
        if let Some(status) = drain_gate(function) {
            return status;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        let Ok(steps) = core_ffi::read_slice(function, steps) else {
            return Status::INVALID;
        };
        if steps.is_empty() {
            return Status::INVALID;
        }
        {
            let backend = executor::backend();
            if let Err(error) = encoder_runtime::seat_load(&backend, &seat, function) {
                return resident_refusal(error);
            }
            if !crate::hybrid_words::is_hybrid_seat(&backend, &seat)
                && !crate::dense_words::is_dense_seat(&backend, &seat)
                && !crate::whisper_resident::is_speech_seat(&backend, &seat)
            {
                return resident_refusal(encoder_runtime::generation_refusal(&backend, executable));
            }
        }
        match crate::async_step::enqueue_step(executable, &seat, &steps, ticket) {
            Ok(()) => Status::OK,
            Err(error) => recorded(error),
        }
    })
}

/// `enqueue_encode_features`: the window encoded now, its cross positions kept under the host's ticket.
extern "C" fn enqueue_encode_features(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    window: *const tenta_device::plugin::repr::FeatureWindowRepr,
    ticket: u64,
) -> Status {
    word(|| {
        let function = GroupFunction::EnqueueEncodeFeatures;
        if let Some(status) = drain_gate(function) {
            return status;
        }
        let (Some(seat), Some(window)) = (ffi::read_in(seat), ffi::read_in(window)) else {
            return Status::INVALID;
        };
        if window.admit().is_err() {
            return Status::INVALID;
        }
        let vision = crate::vision_resident::is_vision_seat(&executor::backend(), &seat);
        // a queued window carries no cut budget (ABI 91)
        if (!vision && window.flags != 0) || window.cut_ms() != 0 {
            return Status::INVALID;
        }
        let Ok(values) = core_ffi::read_slice(function, window.frames_data) else {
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
        match crate::async_step::enqueue_encode(executable, &seat, &input, vision, ticket) {
            Ok(()) => Status::OK,
            Err(error) => recorded(error),
        }
    })
}

/// `poll_step`: `DONE` (or `FAILED`) at once; never retires the ticket.
extern "C" fn poll_step(
    executable: ExecutableHandle,
    ticket: u64,
    out: *mut tenta_device::plugin::repr::StepStateRepr,
) -> Status {
    word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        match crate::async_step::poll(executable, ticket) {
            Ok(state) => answer(out, state),
            Err(status) => status,
        }
    })
}

/// `collect_step`: the ticket's rows and presence bytes (or its encode's positions), and the ticket retired.
extern "C" fn collect_step(
    executable: ExecutableHandle,
    ticket: u64,
    rows: SliceRepr<MutSliceRepr<f32>>,
    presence: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    word(|| {
        let function = GroupFunction::CollectStep;
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let destinations = if rows.len == 0 {
            Vec::new()
        } else {
            let Ok(destinations) = core_ffi::read_slice(function, rows) else {
                return Status::INVALID;
            };
            destinations
        };
        let collected = |words: &mut [&mut [f32]]| {
            let mut into = |marks: &mut [u8]| match crate::async_step::collect(
                executable, ticket, words, marks,
            ) {
                Ok(written) => answer(out, written),
                Err(status) => status,
            };
            if presence.len == 0 {
                into(&mut [])
            } else {
                ffi::with_out_slice(presence, into).unwrap_or(Status::INVALID)
            }
        };
        if destinations.is_empty() {
            return collected(&mut []);
        }
        ffi::with_out_rows(&destinations, collected).unwrap_or(Status::INVALID)
    })
}

/// **The asynchronous-step group (ABI 36, group 35)**: completed inside the enqueue (`async_step` module).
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

/// The telemetry group. Two optional metrics this device does not have are null; health is not.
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

/// The queues and events group, complete — and, since ABI version 5, offered.
///
/// **It was implemented and unofferable for a year of this card's life.** Chapter 34 gated the
/// group on `MemoryAndCopy` **and** event capabilities, and `predicates_of` read the second half as
/// `async_copy || interop`. This backend has neither: [`crate::executor::CpuBackend::copy`] copies
/// inside the call and [`crate::executor::CpuBackend::import_external_memory`] refuses. So a
/// backend that confirms the whole of `MemoryAndCopy` — which chapter 11.1 defines as including
/// queues and events — could not offer the only ABI functions that observe an event, while
/// `execute`, `copy` and `residency` went on handing events out.
///
/// `evidence/TF-P02-028/abi-gaps.md` G11 recorded that and left the choice to the ABI's own card.
/// `TF-P02-072` took it: the fence, the one part of the group's stated scope that needs interop, is
/// gated where it lives — the distributed/interop group — and what remains rests on
/// `MemoryAndCopy`. Nothing here needs asynchrony: this backend's events are complete when they are
/// handed out, [`query_event`] says so, and [`cancel_event`] refuses because there is never a
/// window in which one of its operations is in flight. Both answers are true.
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

/// The executable group, complete.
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

/// The state group, complete.
#[must_use]
pub fn state_table() -> StateApi {
    StateApi {
        struct_size: std::mem::size_of::<StateApi>(),
        materialize_state: Some(materialize_state),
        bind_state: Some(bind_state),
        fork_state: Some(fork_state),
        append_state: Some(append_state),
        checkpoint_state: Some(checkpoint_state),
        export_state: Some(export_state),
        import_state: Some(import_state),
        release_state: Some(release_state),
        maintenance_commit: Some(maintenance_commit),
    }
}

/// The placement-capabilities group: one OS-measured tier, native FP16 cache and exact
/// supported encoder scratch lists; unsupported shapes and encodings are refused.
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

// ---- graph loads: groups 13 and 21 (TF-P02-080 S3, contract section 6) ------------------------

use crate::graph::{self, CpuGraphError};
use tenta_device::plugin::repr::{
    GraphLoadAnswerRepr, GraphLoadRepr, GraphPortRepr, GraphRequestRepr,
    ModelArtifactLoadCapabilityRepr, ModelHandle, ModelLoadContextRepr, ModelLoadHandle,
    ModelLoadWorkspacePairRepr, ModelSnapshotRepr, ProfileRefRepr, SeatContextRepr,
    SourceOperationContext, SourceParentEndpoint, WorkspaceCapacityRepr, WorkspaceHandle,
    WorkspacePolicyRepr,
};

/// The lifecycle's word first: a draining backend refuses new work before it reads a pointer, as
/// every other word of this plugin does.
pub(crate) fn drain_gate(function: GroupFunction) -> Option<Status> {
    executor::backend()
        .admit_graph_call(function)
        .err()
        .map(|refusal| refusal.status())
}

fn graph_status(result: Result<(), CpuGraphError>) -> Status {
    result.map_or_else(graph_refusal, |()| Status::OK)
}

/// **A graph word's refusal noted in the device's group 39 record and answered** (ADR-0069 step 1).
fn graph_refusal(refusal: CpuGraphError) -> Status {
    on_record(|record| {
        record.note(&refusal);
    });
    refusal.status()
}

fn load_context(
    context: *const ModelLoadContextRepr,
    function: GroupFunction,
) -> Option<ModelLoadContextRepr> {
    let value = ffi::read_in(context)?;
    value.admit(function).ok()?;
    Some(value)
}

extern "C" fn get_model_load_capability(
    device: DeviceHandle,
    profile: *const ProfileRefRepr,
    source: *const SourceOperationContext,
    out: *mut ModelArtifactLoadCapabilityRepr,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::GetModelLoadCapability) {
            return status;
        }
        let function = GroupFunction::GetModelLoadCapability;
        let (Some(source), Some(profile)) = (ffi::read_in(source), ffi::read_in(profile)) else {
            return Status::INVALID;
        };
        if source.admit_operation(function).is_err() || !ffi::can_write(out) {
            return Status::INVALID;
        }
        let backend = executor::backend();
        if graph::capability(&backend, device, &profile).is_ok() {
            return match graph::capability(&backend, device, &profile) {
                Ok(row) => answer(out, row),
                Err(e) => e.status(),
            };
        }
        if backend.device_raw_for_graph(device).is_err() {
            return Status::INVALID;
        }
        match encoder_load::capability(&profile) {
            Ok(row) => answer(out, row),
            Err(e) => resident_refusal(e),
        }
    })
}

extern "C" fn begin_model_load(
    device: DeviceHandle,
    context: *const ModelLoadContextRepr,
    artifact: *const ArtifactRepr,
    snapshot: *const ModelSnapshotRepr,
    policy: *const WorkspacePolicyRepr,
    out: *mut ModelLoadWorkspacePairRepr,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::BeginModelLoad) {
            return status;
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let (Some(context), Some(artifact), Some(snapshot), Some(policy)) = (
            ffi::read_in(context),
            ffi::read_in(artifact),
            ffi::read_in(snapshot),
            ffi::read_in(policy),
        ) else {
            return Status::INVALID;
        };
        let Ok(bytes) = core_ffi::read_artifact_bytes(GroupFunction::BeginModelLoad, &artifact)
        else {
            return Status::INVALID;
        };
        match encoder_load::begin(
            &mut executor::backend(),
            device,
            &context,
            &snapshot,
            &policy,
            &artifact.hash,
            bytes,
        ) {
            Ok(value) => answer(out, value),
            Err(e) => resident_refusal(e),
        }
    })
}

extern "C" fn write_model_chunk(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    component: u32,
    offset: u64,
    bytes: SliceRepr<u8>,
    hash: ContentHashRepr,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::WriteModelChunk) {
            return status;
        }
        let function = GroupFunction::WriteModelChunk;
        let Some(context) = load_context(context, function) else {
            return Status::INVALID;
        };
        let written = core_ffi::with_slice_bounded(function, bytes, usize::MAX, |bytes| {
            let mut backend = executor::backend();
            Ok(
                if backend.residents().loads.contains_key(&load.0.raw)
                    || backend.residents().retired.contains_key(&load.0.raw)
                {
                    encoder_load::write(
                        &mut backend,
                        load,
                        &context,
                        component,
                        offset,
                        bytes,
                        &hash,
                    )
                    .map_or_else(|e| e.status(), |_| Status::OK)
                } else {
                    graph::write_chunk(
                        &mut backend,
                        load,
                        &context,
                        component,
                        offset,
                        bytes,
                        &hash,
                    )
                    .map_or_else(graph_refusal, |_| Status::OK)
                },
            )
        });
        match written {
            Ok(result) => result,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn seal_model(
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    context: *const ModelLoadContextRepr,
    out: *mut ModelHandle,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::SealModel) {
            return status;
        }
        let Some(context) = load_context(context, GroupFunction::SealModel) else {
            return Status::INVALID;
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let mut backend = executor::backend();
        if backend.residents().loads.contains_key(&load.0.raw)
            || backend.residents().retired.contains_key(&load.0.raw)
        {
            return match encoder_load::seal(&mut backend, load, workspace, &context) {
                Ok(model) => answer(out, model),
                Err(e) => resident_refusal(e),
            };
        }
        match graph::seal(&mut backend, load, workspace, &context) {
            Ok(model) => answer(out, model),
            Err(refusal) => graph_refusal(refusal),
        }
    })
}

extern "C" fn abort_model_load(
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    context: *const ModelLoadContextRepr,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::AbortModelLoad) {
            return status;
        }
        let Some(context) = load_context(context, GroupFunction::AbortModelLoad) else {
            return Status::INVALID;
        };
        let mut backend = executor::backend();
        if backend.residents().loads.contains_key(&load.0.raw)
            || backend.residents().retired.contains_key(&load.0.raw)
        {
            return encoder_load::abort(&mut backend, load, workspace, &context)
                .map_or_else(|e| e.status(), |_| Status::OK);
        }
        graph_status(graph::abort(&mut backend, load, workspace, &context))
    })
}

extern "C" fn release_model(model: ModelHandle, context: *const ModelLoadContextRepr) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::ReleaseModel) {
            return status;
        }
        let Some(context) = load_context(context, GroupFunction::ReleaseModel) else {
            return Status::INVALID;
        };
        let mut backend = executor::backend();
        if backend.residents().models.contains_key(&model.0.raw) {
            return encoder_load::release(
                &mut backend,
                model.0.raw,
                &context,
                false,
                model.generation(),
            )
            .map_or_else(|e| e.status(), |_| Status::OK);
        }
        graph_status(graph::release_model(&mut backend, model, &context))
    })
}

/// Each current CPU consumer opens its workspace together with the model load.
extern "C" fn attach_workspace(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    policy: *const WorkspacePolicyRepr,
    out: *mut WorkspaceHandle,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::AttachWorkspace) {
            return status;
        }
        let backend = executor::backend();
        if !backend.residents().models.contains_key(&model.0.raw) {
            return Status::UNSUPPORTED;
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(context) = load_context(context, GroupFunction::AttachWorkspace) else {
            return Status::INVALID;
        };
        let Some(policy) = ffi::read_in(policy) else {
            return Status::INVALID;
        };
        if policy.admit().is_err() {
            return Status::INVALID;
        }
        let load = backend.residents().models[&model.0.raw];
        if let Err(error) = encoder_load::load_of(
            &backend,
            ModelLoadHandle::new(load, model.generation()),
            &context,
            GroupFunction::AttachWorkspace,
        ) {
            return resident_refusal(error);
        }
        resident_refusal(encoder_load::CpuResidentError::unsupported(
            "CPU resident profile opens one atomic workspace; post-seal attachment is unsupported",
        ))
    })
}

extern "C" fn get_workspace_capacity(
    workspace: WorkspaceHandle,
    context: *const ModelLoadContextRepr,
    out: *mut WorkspaceCapacityRepr,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::GetWorkspaceCapacity) {
            return status;
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(context) = load_context(context, GroupFunction::GetWorkspaceCapacity) else {
            return Status::INVALID;
        };
        let backend = executor::backend();
        if !backend
            .residents()
            .workspaces
            .contains_key(&workspace.0.raw)
        {
            return Status::UNSUPPORTED;
        }
        match encoder_load::capacity(&backend, workspace, &context) {
            Ok(value) => answer(out, value),
            Err(e) => resident_refusal(e),
        }
    })
}

extern "C" fn release_workspace(
    workspace: WorkspaceHandle,
    context: *const ModelLoadContextRepr,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::ReleaseWorkspace) {
            return status;
        }
        let Some(context) = load_context(context, GroupFunction::ReleaseWorkspace) else {
            return Status::INVALID;
        };
        let mut backend = executor::backend();
        if backend
            .residents()
            .workspaces
            .contains_key(&workspace.0.raw)
        {
            return encoder_load::release(
                &mut backend,
                workspace.0.raw,
                &context,
                true,
                workspace.generation(),
            )
            .map_or_else(|e| e.status(), |_| Status::OK);
        }
        graph_status(graph::release_workspace(&mut backend, workspace, &context))
    })
}

extern "C" fn install_source_parent(
    device: DeviceHandle,
    endpoint: *const SourceParentEndpoint,
    source: *const SourceOperationContext,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::InstallSourceParent) {
            return status;
        }
        let (Some(endpoint), Some(source)) = (ffi::read_in(endpoint), ffi::read_in(source)) else {
            return Status::INVALID;
        };
        let mut backend = executor::backend();
        if let Err(e) = backend.admit_graph_call(GroupFunction::InstallSourceParent) {
            return e.status();
        }
        let Ok(raw) = backend.device_raw_for_graph(device) else {
            return Status::INVALID;
        };
        if endpoint
            .admit_for_installation(&source, GroupFunction::InstallSourceParent)
            .is_err()
        {
            return Status::INVALID;
        }
        if backend.residents().installations.contains_key(&raw) {
            return Status::BUSY;
        }
        backend.residents_mut().installations.insert(raw, source);
        Status::OK
    })
}

extern "C" fn begin_graph_load(
    device: DeviceHandle,
    context: *const ModelLoadContextRepr,
    artifact: *const ArtifactRepr,
    load: *const GraphLoadRepr,
    out: *mut GraphLoadAnswerRepr,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::BeginGraphLoad) {
            return status;
        }
        let function = GroupFunction::BeginGraphLoad;
        let Some(context) = load_context(context, function) else {
            return Status::INVALID;
        };
        let (Some(artifact), Some(load)) = (ffi::read_in(artifact), ffi::read_in(load)) else {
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
        let page = crate::placement::page_bytes();
        let mut backend = executor::backend();
        match graph::begin(
            &mut backend,
            device,
            &context,
            &artifact.hash,
            bytes,
            &load,
            &inputs,
            &outputs,
            page,
        ) {
            Ok(answer_value) => answer(out, answer_value),
            Err(refusal) => graph_refusal(refusal),
        }
    })
}

extern "C" fn run_graph(
    seat: *const SeatContextRepr,
    requests: SliceRepr<GraphRequestRepr>,
    out: *mut u64,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::RunGraph) {
            return status;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        if seat.admit(GroupFunction::RunGraph).is_err() || !ffi::can_write(out) {
            return Status::INVALID;
        }
        let mut claimed = {
            let mut backend = executor::backend();
            match graph::claim(&mut backend, &seat) {
                Ok(claimed) => claimed,
                Err(refusal) => return graph_refusal(refusal),
            }
        };
        let max = claimed.max_requests();
        // The slot goes back whatever happens, a panic included: the guard below would otherwise
        // leave it claimed for good.
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ffi::with_graph_requests(requests, max, |lent| {
                let mut ios: Vec<&mut graph::RequestIo<'_>> =
                    lent.iter_mut().map(|request| &mut request.io).collect();
                let answers = graph::run(&mut claimed, &mut ios)?;
                for (request, answer_rows) in lent.iter_mut().zip(&answers) {
                    if !request.answer(answer_rows) {
                        return Err(CpuGraphError::Invalid("answer"));
                    }
                }
                Ok(answers.len() as u64)
            })
        }));
        graph::unclaim(&mut executor::backend(), claimed);
        match outcome {
            Err(_) => Status::PANIC,
            Ok(None) => Status::INVALID,
            Ok(Some(Err(refusal))) => graph_refusal(refusal),
            Ok(Some(Ok(count))) => answer(out, count),
        }
    })
}

/// **A graph call the CPU ran at its enqueue** (ABI 67, group 47): what each request answered of each output, and the
/// bytes it wrote, which the collect copies into the destinations it is given.
struct CpuGraphTicket {
    outputs: Vec<Vec<(graph::OutputAnswer, Vec<u8>)>>,
}

/// The calls in flight, by `(workspace raw, workspace generation, ticket)`: at most
/// [`tenta_device::plugin::graph::GRAPH_MAX_IN_FLIGHT`]. A key is taken under the lock before its call runs (`None`
/// while it runs), so two enqueues can never pass the bound together.
static GRAPH_TICKETS: std::sync::Mutex<
    std::collections::BTreeMap<(u64, u64, u64), Option<CpuGraphTicket>>,
> = std::sync::Mutex::new(std::collections::BTreeMap::new());

fn graph_tickets() -> std::sync::MutexGuard<
    'static,
    std::collections::BTreeMap<(u64, u64, u64), Option<CpuGraphTicket>>,
> {
    GRAPH_TICKETS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Forgets every call in flight (the test host's reset).
pub(crate) fn forget_graph_tickets() {
    graph_tickets().clear();
}

/// **Group 47's enqueue** (ABI 67): the CPU runs the call at once, as `run_graph` runs it, into storage of its own of the
/// capacities named, and keeps the answers under the ticket. A refused run is refused here and leaves nothing in
/// flight; a third call is the ordinary `BUSY`; a ticket already in flight is `INVALID`.
extern "C" fn enqueue_graph(
    seat: *const SeatContextRepr,
    requests: SliceRepr<GraphRequestRepr>,
    ticket: u64,
) -> Status {
    word(|| {
        let function = GroupFunction::EnqueueGraph;
        if let Some(status) = drain_gate(function) {
            return status;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        if seat.admit(function).is_err() {
            return Status::INVALID;
        }
        let key = (seat.workspace.0.raw, seat.workspace.0.generation, ticket);
        {
            let mut tickets = graph_tickets();
            if tickets.contains_key(&key) {
                return Status::INVALID;
            }
            if tickets.len() >= tenta_device::plugin::graph::GRAPH_MAX_IN_FLIGHT {
                return Status::BUSY;
            }
            tickets.insert(key, None);
        }
        let status = enqueue_claimed(&seat, requests, key);
        if status != Status::OK {
            graph_tickets().remove(&key);
        }
        status
    })
}

/// [`enqueue_graph`]'s run, on a key already taken: the call's answers kept under it.
fn enqueue_claimed(
    seat: &SeatContextRepr,
    requests: SliceRepr<GraphRequestRepr>,
    key: (u64, u64, u64),
) -> Status {
    {
        let mut claimed = {
            let mut backend = executor::backend();
            match graph::claim(&mut backend, seat) {
                Ok(claimed) => claimed,
                Err(refusal) => return graph_refusal(refusal),
            }
        };
        let max = claimed.max_requests();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ffi::with_graph_requests(requests, max, |lent| {
                let mut storage: Vec<Vec<Vec<u8>>> = lent
                    .iter()
                    .map(|request| {
                        request
                            .io
                            .outputs
                            .iter()
                            .map(|(_, bytes)| vec![0_u8; bytes.len()])
                            .collect()
                    })
                    .collect();
                let answers = {
                    let mut owned: Vec<graph::RequestIo<'_>> = lent
                        .iter()
                        .zip(storage.iter_mut())
                        .map(|(request, storage)| graph::RequestIo {
                            inputs: request.io.inputs.clone(),
                            outputs: request
                                .io
                                .outputs
                                .iter()
                                .map(|(descriptor, _)| *descriptor)
                                .zip(storage.iter_mut())
                                .map(|(descriptor, bytes)| (descriptor, bytes.as_mut_slice()))
                                .collect(),
                        })
                        .collect();
                    let mut ios: Vec<&mut graph::RequestIo<'_>> = owned.iter_mut().collect();
                    graph::run(&mut claimed, &mut ios)?
                };
                Ok(answers
                    .into_iter()
                    .zip(storage)
                    .map(|(answers, storage)| {
                        answers
                            .into_iter()
                            .zip(storage)
                            .map(|(answer, mut bytes)| {
                                bytes.truncate(usize::try_from(answer.2).unwrap_or(0));
                                (answer, bytes)
                            })
                            .collect()
                    })
                    .collect::<Vec<Vec<_>>>())
            })
        }));
        graph::unclaim(&mut executor::backend(), claimed);
        match outcome {
            Err(_) => Status::PANIC,
            Ok(None) => Status::INVALID,
            Ok(Some(Err(refusal))) => graph_refusal(refusal),
            Ok(Some(Ok(outputs))) => {
                graph_tickets().insert(key, Some(CpuGraphTicket { outputs }));
                Status::OK
            }
        }
    }
}

/// **Group 47's poll** (ABI 67): a call the CPU holds was run at its enqueue, so it is done.
extern "C" fn poll_graph(
    seat: *const SeatContextRepr,
    ticket: u64,
    out: *mut tenta_device::plugin::repr::StepStateRepr,
) -> Status {
    word(|| {
        let function = GroupFunction::PollGraph;
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        if seat.admit(function).is_err() || !ffi::can_write(out) {
            return Status::INVALID;
        }
        let key = (seat.workspace.0.raw, seat.workspace.0.generation, ticket);
        if !matches!(graph_tickets().get(&key), Some(Some(_))) {
            return Status::INVALID;
        }
        answer(out, tenta_device::plugin::repr::StepStateRepr::done())
    })
}

/// **Group 47's collect** (ABI 67): the outputs the enqueue computed, copied into the destinations given, their extents
/// answered, and the ticket retired. Destinations that cannot hold them are `INVALID` and keep the ticket in flight.
extern "C" fn collect_graph(
    seat: *const SeatContextRepr,
    ticket: u64,
    requests: SliceRepr<GraphRequestRepr>,
    out: *mut u64,
) -> Status {
    word(|| {
        let function = GroupFunction::CollectGraph;
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        if seat.admit(function).is_err() || !ffi::can_write(out) {
            return Status::INVALID;
        }
        let key = (seat.workspace.0.raw, seat.workspace.0.generation, ticket);
        let mut tickets = graph_tickets();
        let Some(Some(live)) = tickets.get(&key) else {
            return Status::INVALID;
        };
        let max = tenta_device::plugin::graph::GRAPH_MAX_REQUESTS as usize;
        let written = ffi::with_graph_requests(requests, max, |lent| {
            if lent.len() != live.outputs.len() {
                return false;
            }
            for (request, answers) in lent.iter_mut().zip(&live.outputs) {
                if request.io.outputs.len() != answers.len()
                    || request
                        .io
                        .outputs
                        .iter()
                        .zip(answers)
                        .any(|((_, into), (_, bytes))| into.len() < bytes.len())
                {
                    return false;
                }
            }
            for (request, answers) in lent.iter_mut().zip(&live.outputs) {
                for ((_, into), (_, bytes)) in request.io.outputs.iter_mut().zip(answers) {
                    if let Some(into) = into.get_mut(..bytes.len()) {
                        into.copy_from_slice(bytes);
                    }
                }
                let rows: Vec<graph::OutputAnswer> =
                    answers.iter().map(|(answer, _)| *answer).collect();
                if !request.answer(&rows) {
                    return false;
                }
            }
            true
        });
        if written != Some(true) {
            return Status::INVALID;
        }
        let count = live.outputs.len() as u64;
        tickets.remove(&key);
        drop(tickets);
        answer(out, count)
    })
}

/// Group 47, graph calls in flight (ABI 67).
#[must_use]
pub fn tensor_graph_async_table() -> tenta_device::plugin::api::TensorGraphAsyncApi {
    tenta_device::plugin::api::TensorGraphAsyncApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::TensorGraphAsyncApi>(),
        enqueue_graph: Some(enqueue_graph),
        poll_graph: Some(poll_graph),
        collect_graph: Some(collect_graph),
    }
}

/// Group 13 loads specialized ONNX graph heads and verified native kind4/kind6 encoders through
/// their distinct grammar and ownership paths.
#[must_use]
pub fn model_artifact_load_table() -> ModelArtifactLoadApi {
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

extern "C" fn share_graph_weights(
    load: ModelLoadHandle,
    from: ModelHandle,
    context: *const ModelLoadContextRepr,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::ShareGraphWeights) {
            return status;
        }
        let Some(context) = load_context(context, GroupFunction::ShareGraphWeights) else {
            return Status::INVALID;
        };
        let mut backend = executor::backend();
        graph::share_weights(&mut backend, load, from, &context)
            .map_or_else(graph_refusal, |()| Status::OK)
    })
}

extern "C" fn set_disk_directory(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    directory: *const tenta_device::plugin::repr::DiskDirectoryRepr,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::SetDiskDirectory) {
            return status;
        }
        let (Some(context), Some(directory)) = (ffi::read_in(context), ffi::read_in(directory))
        else {
            return Status::INVALID;
        };
        // both sides admit the value before any effect (ADR-0013 amendment of 2026-11-22)
        if directory.admit().is_err() {
            return Status::INVALID;
        }
        encoder_load::set_disk_directory(&mut executor::backend(), load, &context, &directory)
            .map_or_else(resident_refusal, |()| Status::OK)
    })
}

/// Group 46, the load's own disk directory (ABI 66, ADR-0013 amendment of 2026-11-22): where the key/value disk tier's
/// unnamed file is made (plan role 21, `kv_tier`).
#[must_use]
pub fn disk_directory_table() -> tenta_device::plugin::api::DiskDirectoryApi {
    tenta_device::plugin::api::DiskDirectoryApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::DiskDirectoryApi>(),
        set_disk_directory: Some(set_disk_directory),
    }
}

/// Group 37, shared graph weights (ABI 39, ADR-0013 amendment of 2026-11-01).
#[must_use]
pub fn shared_graph_weights_table() -> SharedGraphWeightsApi {
    SharedGraphWeightsApi {
        struct_size: std::mem::size_of::<SharedGraphWeightsApi>(),
        share_graph_weights: Some(share_graph_weights),
    }
}

/// Group 21, tensor graph (ADR-0045).
#[must_use]
pub fn tensor_graph_table() -> TensorGraphApi {
    TensorGraphApi {
        struct_size: std::mem::size_of::<TensorGraphApi>(),
        begin_graph_load: Some(begin_graph_load),
        run_graph: Some(run_graph),
    }
}

/// Everything this plugin offers.
///
/// Seventeen groups: core and telemetry/health, plus memory, queues/events, executable, state,
/// placement capabilities, model-artifact load, tensor graph, shared graph weights, model execution
/// state, serving support, model step rows (group 17) and batched prefill (group 31) for the
/// qwen35-hybrid and the Whisper decoder, model encode, speech window (ABI 31 group 32) and the
/// tower attachment of a qwen35-hybrid (ABI 38 group 36). The count in this sentence is
/// documentation;
/// `the_declaration_and_the_offered_groups_are_one_statement` is what compares the offered list
/// against the declaration, group by group, over the whole ABI table.
///
/// Groups outside the declared scopes are absent rather than present and empty.
#[must_use]
pub fn tables() -> PluginTables {
    PluginTables {
        memory: OptionalApiTable::present(memory_table()),
        queues_events: OptionalApiTable::present(queues_table()),
        executable: OptionalApiTable::present(executable_table()),
        state: OptionalApiTable::present(state_table()),
        placement_capabilities: OptionalApiTable::present(placement_capabilities_table()),
        model_artifact_load: OptionalApiTable::present(model_artifact_load_table()),
        tensor_graph: OptionalApiTable::present(tensor_graph_table()),
        shared_graph_weights: OptionalApiTable::present(shared_graph_weights_table()),
        tensor_graph_async: OptionalApiTable::present(tensor_graph_async_table()),
        model_execution_state: OptionalApiTable::present(model_execution_state_table()),
        model_encode: OptionalApiTable::present(ModelEncodeApi {
            struct_size: std::mem::size_of::<ModelEncodeApi>(),
            encode: Some(encode),
        }),
        serving_support: OptionalApiTable::present(serving_support_table()),
        model_step_rows: OptionalApiTable::present(ModelStepRowsApi {
            struct_size: std::mem::size_of::<ModelStepRowsApi>(),
            step_rows: Some(step_rows),
        }),
        batched_prefill: OptionalApiTable::present(BatchedPrefillApi {
            struct_size: std::mem::size_of::<BatchedPrefillApi>(),
            prefill_rows: Some(prefill_rows),
        }),
        speech_window: OptionalApiTable::present(speech_window_table()),
        tower_attachment: OptionalApiTable::present(tower_attachment_table()),
        speech_synthesis: OptionalApiTable::present(crate::piper_words::speech_synthesis_table()),
        speech_batch: OptionalApiTable::present(crate::piper_words::speech_batch_table()),
        compute_precision: OptionalApiTable::present(compute_precision_table()),
        seat_lifecycle: OptionalApiTable::present(seat_lifecycle_table()),
        refusal_reason: OptionalApiTable::present(refusal_reason_table()),
        async_step: OptionalApiTable::present(async_step_table()),
        greedy_rows: OptionalApiTable::present(greedy_rows_table()),
        cache_sharing: OptionalApiTable::present(cache_sharing_table()),
        recurrent_snapshots: OptionalApiTable::present(recurrent_snapshots_table()),
        disk_directory: OptionalApiTable::present(disk_directory_table()),
        ..PluginTables::minimal(core_table(), telemetry_table())
    }
}

use crate::encoder_load;

use crate::encoder_runtime;
use tenta_device::plugin::api::{
    BatchedPrefillApi, ModelEncodeApi, ModelExecutionStateApi, ModelStepRowsApi, ServingSupportApi,
};
use tenta_device::plugin::repr::{
    BatchedStepRepr, EncodeInputRepr, PlacementLedgerRepr, PlacementReportRepr, PrefixContextRepr,
    SeatCapacityRepr, SeatReservationRepr,
};

/// **The CPU device's group 39 record** (ABI 42, ADR-0069 step 1): one [`DeviceRefusalRecord`] for the one physical
/// device this backend runs ([`executor::CPU_PHYSICAL_DEVICE`]), overwritten by the next refusal that is a reason and
/// cleared when a device opens or closes. It is outside the backend's own lock, since a word notes its refusal with that
/// lock still held; noting allocates nothing.
static REFUSALS: std::sync::Mutex<DeviceRefusalRecord> =
    std::sync::Mutex::new(DeviceRefusalRecord::new());

/// **Writes the device's record**: runs `note` on it and marks the running word as having set its record
/// ([`word`]). A poisoned lock is taken back, since a record is whole after every write.
///
/// **A write is made on the thread that entered the word.** The mark is the thread's own, so a record written from
/// another thread (a worker of the pool, a row's thread) would leave the word unmarked and [`word`] would then set
/// `NONE` over it. No writer does: the engines' and the voice's workers return their errors, and the word notes them
/// after the join. A reader ([`read_record`]) marks nothing.
fn on_record(note: impl FnOnce(&mut DeviceRefusalRecord)) {
    WORD_NOTED.with(|noted| noted.set(true));
    let mut record = REFUSALS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    note(&mut record);
}

/// **A standing record planted for a test** (a `MEMORY` shortage left by an earlier word), outside any word.
#[cfg(test)]
pub(crate) fn stand_record_for_test(code: u32, sentence: &str) {
    REFUSALS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .note_code(code, &sentence);
}

/// **Reads the device's record** as `get_refusal_reason` answers it, marking nothing: a word that only reads the
/// record has not set it.
fn read_record() -> RefusalReasonRepr {
    REFUSALS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .last()
}

/// The device's record as `get_refusal_reason` would answer it: the golden table's reading of a word's road.
#[cfg(test)]
pub(crate) fn last_record() -> RefusalReasonRepr {
    read_record()
}

/// **Names a refusal in the device's record** (ABI 42 group 39) where the word answers a pool code rather than a
/// refusal (`acquire_seat`'s exhausted pool): always memory, as the Apple GPU's `reason::note` does.
pub(crate) fn note_refusal(reason: &dyn std::fmt::Display) {
    on_record(|record| record.note_code(RefusalReasonRepr::MEMORY, reason));
}

/// **A plan the pricing word does not compute**: `UNSUPPORTED`, its sentence on stderr and in the device's record as
/// a load's refusal of the same plan is ([`resident_refusal`]). The host asks this word before the load, so without
/// the sentence a plan's refusal reached the operator as the word's bare status.
fn priced_plan_refusal(reason: String) -> Status {
    resident_refusal(encoder_load::CpuResidentError::unsupported(reason))
}

fn resident_refusal(error: encoder_load::CpuResidentError) -> Status {
    eprintln!("CPU resident refusal: {error}");
    recorded(error)
}

/// **A word's refusal noted in the device's group 39 record and answered**, with nothing printed, by the shared rule
/// (`CpuResidentError::note_on`): its own record, `NONE` for a caller's error, the standing record kept only by a
/// refusal that says so. The encode word's `BUSY` is read by its record (a memory shortfall is the device's room, any
/// other a held seat, which the host answers by trying the next seat). That a stale record never stands after a
/// refused word is [`word`]'s to hold, for the statuses that are answered without passing here.
fn recorded(error: impl Into<encoder_load::CpuResidentError>) -> Status {
    let error = error.into();
    on_record(|record| {
        error.note_on(record);
    });
    error.status()
}

/// **An encode's own allocation the process could not make**: the ordinary `BUSY`, recorded as memory, so the host
/// reads the device's room and never an earlier word's record.
fn encode_no_memory(sentence: &str) -> Status {
    on_record(|record| record.note_code(RefusalReasonRepr::MEMORY, &sentence));
    Status::BUSY
}

/// **Whether an engine error is a shortage of room**, told by how it was built and never by its sentence: the
/// operating system's or the engine's own "no memory" (`out_of_memory`), a reservation the allocator refused (an
/// error carrying the standard library's `TryReserveError`), or a worker thread the system could not start now
/// (`WouldBlock`, `EAGAIN`).
fn encode_room_short(error: &std::io::Error) -> bool {
    tenta_device::plugin::refusal::out_of_memory(error)
        || error.kind() == std::io::ErrorKind::WouldBlock
        || error
            .get_ref()
            .is_some_and(|inner| inner.is::<std::collections::TryReserveError>())
}

/// **An encode or a synthesis the engine refused** (the encode word's and the voice words'). Its status is the shared rule's (ADR-0069 step 1, `room_word_class`): the
/// caller's input `INVALID`, every other error the ordinary `BUSY`. Its record is memory only where the error is a
/// shortage of room ([`encode_room_short`]), which the host waits on; a fault of the pass itself (a nonfinite product
/// or scale, a row geometry, a worker that panicked) records `OTHER`, which the host answers by the next seat and
/// never by waiting, since the same pass would fail again. The caller's input records its worded code.
pub(crate) fn engine_word_refusal(error: &std::io::Error) -> Status {
    use tenta_device::plugin::refusal::{InputKinds, RefusalClass, room_word_class};
    let class = room_word_class(error, InputKinds::InvalidInput);
    on_record(|record| {
        if class != RefusalClass::Busy {
            record.note_text(RefusalReasonRepr::OTHER, error);
        } else if encode_room_short(error) {
            record.note_code(RefusalReasonRepr::MEMORY, error);
        } else {
            record.note_code(RefusalReasonRepr::OTHER, error);
        }
    });
    class.status()
}

/// `get_refusal_reason`: why the last load, open or execution of the device was refused (`NONE` when nothing was).
extern "C" fn get_refusal_reason(device: DeviceHandle, out: *mut RefusalReasonRepr) -> Status {
    // the word that reads the record sets nothing: it is the one word outside `word`
    core_ffi::guard(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        if let Err(e) = executor::backend().device_is_open(device) {
            return e.status();
        }
        answer(out, read_record())
    })
}

/// **The refusal-reason group (ABI 42, group 39)**.
#[must_use]
pub fn refusal_reason_table() -> tenta_device::plugin::api::RefusalReasonApi {
    tenta_device::plugin::api::RefusalReasonApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::RefusalReasonApi>(),
        get_refusal_reason: Some(get_refusal_reason),
    }
}

fn resident_status(result: Result<(), encoder_load::CpuResidentError>) -> Status {
    result.map_or_else(resident_refusal, |_| Status::OK)
}

extern "C" fn bind_model(executable: ExecutableHandle, seat: *const SeatContextRepr) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::BindModel) {
            return status;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        resident_status(encoder_runtime::bind_model(
            &mut executor::backend(),
            executable,
            &seat,
        ))
    })
}
extern "C" fn reserve_seat(
    seat: *const SeatContextRepr,
    positions: u64,
    out: *mut SeatReservationRepr,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::ReserveSeat) {
            return status;
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        match encoder_runtime::reserve(&mut executor::backend(), &seat, positions) {
            Ok(value) => answer(out, value),
            Err(e) => resident_refusal(e),
        }
    })
}
extern "C" fn truncate_seat(seat: *const SeatContextRepr, positions: u64, out: *mut u64) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::TruncateSeat) {
            return status;
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        match encoder_runtime::clear(
            &mut executor::backend(),
            &seat,
            GroupFunction::TruncateSeat,
            positions,
        ) {
            Ok(value) => answer(out, value),
            Err(e) => resident_refusal(e),
        }
    })
}
extern "C" fn release_seat(seat: *const SeatContextRepr) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::ReleaseSeat) {
            return status;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        resident_status(
            encoder_runtime::clear(
                &mut executor::backend(),
                &seat,
                GroupFunction::ReleaseSeat,
                0,
            )
            .map(|_| ()),
        )
    })
}
extern "C" fn get_seat_capacity(
    seat: *const SeatContextRepr,
    out: *mut SeatCapacityRepr,
    placement: *mut PlacementReportRepr,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::GetSeatCapacity) {
            return status;
        }
        if !ffi::can_write(out) || !ffi::can_write(placement) {
            return Status::INVALID;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        match encoder_runtime::capacity(&executor::backend(), &seat) {
            Ok((value, report)) => {
                answer(placement, report);
                answer(out, value)
            }
            Err(e) => resident_refusal(e),
        }
    })
}
fn prefix_seat(
    prefix: *const PrefixContextRepr,
    function: GroupFunction,
) -> Result<SeatContextRepr, Status> {
    let p = ffi::read_in(prefix).ok_or(Status::INVALID)?;
    p.admit(function).map_err(|_| Status::INVALID)?;
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: p.security,
        device_incarnation: p.device_incarnation,
        model: p.model,
        workspace: p.workspace,
        slot: p.slot,
        reserved: 0,
    };
    encoder_runtime::seat_load(&executor::backend(), &seat, function).map_err(|e| e.status())?;
    Ok(seat)
}
/// **A parked-seat word**: on a hybrid seat the hybrid's own (ADR-0055, whole seats), on every
/// other seat the miss `otherwise` is.
fn parked_word<T: Copy>(
    out: *mut T,
    prefix: *const PrefixContextRepr,
    seat: &SeatContextRepr,
    word: fn(
        &mut executor::CpuBackend,
        &PrefixContextRepr,
        &SeatContextRepr,
    ) -> Result<T, encoder_load::CpuResidentError>,
    otherwise: T,
) -> Status {
    let mut backend = executor::backend();
    if !crate::hybrid_words::is_hybrid_seat(&backend, seat) {
        drop(backend);
        return answer(out, otherwise);
    }
    let Some(prefix) = ffi::read_in(prefix) else {
        return Status::INVALID;
    };
    match word(&mut backend, &prefix, seat) {
        Ok(value) => {
            drop(backend);
            answer(out, value)
        }
        Err(error) => resident_refusal(error),
    }
}

extern "C" fn park_prefix(prefix: *const PrefixContextRepr, out: *mut u32) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::ParkPrefix) {
            return status;
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        match prefix_seat(prefix, GroupFunction::ParkPrefix) {
            Ok(seat) => parked_word(out, prefix, &seat, crate::hybrid_words::park, 0),
            Err(s) => s,
        }
    })
}
extern "C" fn unpark_prefix(prefix: *const PrefixContextRepr, out: *mut u64) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::UnparkPrefix) {
            return status;
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        match prefix_seat(prefix, GroupFunction::UnparkPrefix) {
            Ok(seat) => parked_word(out, prefix, &seat, crate::hybrid_words::unpark, 0),
            Err(s) => s,
        }
    })
}
extern "C" fn drop_parked_prefix(prefix: *const PrefixContextRepr, out: *mut u32) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::DropParkedPrefix) {
            return status;
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        match prefix_seat(prefix, GroupFunction::DropParkedPrefix) {
            Ok(seat) => parked_word(out, prefix, &seat, crate::hybrid_words::drop_parked, 0),
            Err(s) => s,
        }
    })
}
extern "C" fn read_parked_prefix(
    prefix: *const PrefixContextRepr,
    _destination: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::ReadParkedPrefix) {
            return status;
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        match prefix_seat(prefix, GroupFunction::ReadParkedPrefix) {
            Ok(_) => answer(out, 0),
            Err(s) => s,
        }
    })
}
extern "C" fn admit_parked_prefix(
    prefix: *const PrefixContextRepr,
    _bytes: SliceRepr<u8>,
    _out: *mut u32,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::AdmitParkedPrefix) {
            return status;
        }
        prefix_seat(prefix, GroupFunction::AdmitParkedPrefix)
            .err()
            .unwrap_or(Status::INVALID)
    })
}
extern "C" fn restore_prefix_bytes(
    prefix: *const PrefixContextRepr,
    _bytes: SliceRepr<u8>,
    _out: *mut u32,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::RestorePrefixBytes) {
            return status;
        }
        prefix_seat(prefix, GroupFunction::RestorePrefixBytes)
            .err()
            .unwrap_or(Status::INVALID)
    })
}
extern "C" fn graft_prefix_bytes(
    prefix: *const PrefixContextRepr,
    _bytes: SliceRepr<u8>,
    _out: *mut u32,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::GraftPrefixBytes) {
            return status;
        }
        prefix_seat(prefix, GroupFunction::GraftPrefixBytes)
            .err()
            .unwrap_or(Status::INVALID)
    })
}
extern "C" fn decode_batched(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    _rows: SliceRepr<BatchedStepRepr>,
    _destination: MutSliceRepr<u8>,
    _out: *mut u64,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::DecodeBatched) {
            return status;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        let backend = executor::backend();
        if let Err(error) =
            encoder_runtime::seat_load(&backend, &seat, GroupFunction::DecodeBatched)
        {
            return resident_refusal(error);
        }
        resident_refusal(encoder_runtime::generation_refusal(&backend, executable))
    })
}
/// **`step_rows`** (ABI 13 group 17, ADR-0038): one decode step a named seat, every row into its
/// own destination, complete on return — the hybrid's batched step (TF-P02-104) or a speech
/// decoder's steps (TF-P02-118); every other model refuses it by name.
extern "C" fn step_rows(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<BatchedStepRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    presence: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    word(|| {
        let function = GroupFunction::StepRows;
        if let Some(status) = drain_gate(function) {
            return status;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        let Ok(steps) = core_ffi::read_slice(function, steps) else {
            return Status::INVALID;
        };
        let Ok(destinations) = core_ffi::read_slice(function, rows) else {
            return Status::INVALID;
        };
        // checked before the effect: a pointer found unwritable after the seats moved would leave an
        // effect the caller was never told of
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let speech = {
            let backend = executor::backend();
            if let Err(error) = encoder_runtime::seat_load(&backend, &seat, function) {
                return resident_refusal(error);
            }
            if !crate::hybrid_words::is_hybrid_seat(&backend, &seat)
                && !crate::dense_words::is_dense_seat(&backend, &seat)
                && !crate::whisper_resident::is_speech_seat(&backend, &seat)
            {
                return resident_refusal(encoder_runtime::generation_refusal(&backend, executable));
            }
            crate::whisper_resident::is_speech_seat(&backend, &seat)
        };
        let Some(Some(status)) = ffi::with_out_rows(&destinations, |words| {
            ffi::with_out_slice(presence, |marks| {
                let stepped = if speech {
                    crate::whisper_resident::step_rows(executable, &seat, &steps, words, marks)
                } else {
                    crate::hybrid_words::step_rows(executable, &seat, &steps, words, marks)
                };
                match stepped {
                    Ok(written) => answer(out, written),
                    Err(error) => resident_refusal(error),
                }
            })
        }) else {
            return Status::INVALID;
        };
        status
    })
}

/// **`prefill_rows`** (ABI 30 group 31, ADR-0058): one prompt chunk a named seat in one call, every
/// deciding chunk's row into its own destination — the hybrid's packed passes (TF-P02-104) or a
/// speech decoder's steps one after another.
extern "C" fn prefill_rows(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    chunks: SliceRepr<tenta_device::plugin::repr::PrefillChunkRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    out: *mut u64,
) -> Status {
    word(|| {
        let function = GroupFunction::PrefillRows;
        if let Some(status) = drain_gate(function) {
            return status;
        }
        let Some(seat) = ffi::read_in(seat) else {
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
        // the call's own rules, the ones the host held it to, before anything is read further
        if tenta_device::plugin::repr::admit_prefill_rows(&chunks, &widths, None).is_err() {
            return Status::INVALID;
        }
        let mut owned = Vec::with_capacity(chunks.len());
        for chunk in &chunks {
            let Ok(tokens) = core_ffi::read_slice(function, chunk.tokens) else {
                return Status::INVALID;
            };
            owned.push((
                chunk.slot,
                chunk.deciding(),
                chunk.first_position,
                chunk.prompt_end,
                tokens,
            ));
        }
        let planned: Vec<tenta_device::plugin::repr::PrefillChunkInput<'_>> = owned
            .iter()
            .map(|(slot, decides, first, prompt_end, tokens)| {
                tenta_device::plugin::repr::PrefillChunkInput {
                    slot: *slot,
                    decides: *decides,
                    decode_row: false,
                    first_position: *first,
                    tokens,
                    prompt_end: *prompt_end,
                }
            })
            .collect();
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let speech = {
            let backend = executor::backend();
            if let Err(error) = encoder_runtime::seat_load(&backend, &seat, function) {
                return resident_refusal(error);
            }
            if !crate::hybrid_words::is_hybrid_seat(&backend, &seat)
                && !crate::dense_words::is_dense_seat(&backend, &seat)
                && !crate::whisper_resident::is_speech_seat(&backend, &seat)
            {
                return resident_refusal(encoder_runtime::generation_refusal(&backend, executable));
            }
            crate::whisper_resident::is_speech_seat(&backend, &seat)
        };
        let run = |words: &mut [&mut [f32]]| {
            let filled = if speech {
                crate::whisper_resident::prefill_rows(executable, &seat, &planned, words)
            } else {
                crate::hybrid_words::prefill_rows(executable, &seat, &planned, words)
            };
            match filled {
                Ok(written) => answer(out, written),
                Err(error) => resident_refusal(error),
            }
        };
        // a call whose chunks decide nothing has no destination
        if destinations.is_empty() {
            return run(&mut []);
        }
        ffi::with_out_rows(&destinations, run).unwrap_or(Status::INVALID)
    })
}

fn model_execution_state_table() -> ModelExecutionStateApi {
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

fn pointer_range<T>(ptr: *const T, len: usize) -> Option<std::ops::Range<usize>> {
    let first = ptr as usize;
    let bytes = len
        .checked_mul(std::mem::size_of::<T>())?
        .min(isize::MAX as usize);
    if len == 0
        || ptr.is_null()
        || !first.is_multiple_of(std::mem::align_of::<T>())
        || bytes / std::mem::size_of::<T>() != len
    {
        return None;
    }
    Some(first..first.checked_add(bytes)?)
}
fn overlaps(a: &std::ops::Range<usize>, b: &std::ops::Range<usize>) -> bool {
    a.start < b.end && b.start < a.end
}

extern "C" fn encode(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    inputs: SliceRepr<EncodeInputRepr>,
    outputs: SliceRepr<MutSliceRepr<f32>>,
    out: *mut u64,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::Encode) {
            return status;
        }
        if !ffi::can_write(out) || inputs.len == 0 || inputs.len != outputs.len {
            return Status::INVALID;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        let result = core_ffi::with_slice_bounded(
            GroupFunction::Encode,
            inputs,
            tenta_device::plugin::repr::ENCODE_MAX_INPUTS,
            |rows| {
                core_ffi::with_slice_bounded(
                    GroupFunction::Encode,
                    outputs,
                    tenta_device::plugin::repr::ENCODE_MAX_INPUTS,
                    |destinations| Ok(encode_rows(executable, &seat, rows, destinations, out)),
                )
            },
        );
        result.unwrap_or(Status::INVALID)
    })
}

fn encode_rows(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    inputs: &[EncodeInputRepr],
    outputs: &[MutSliceRepr<f32>],
    out: *mut u64,
) -> Status {
    use tenta_device::plugin::repr::{
        ENCODE_OUTPUT_HIDDEN, ENCODE_OUTPUT_MEAN_HIDDEN, ENCODE_OUTPUT_SELECTED_LOGITS,
    };
    let (width, vocabulary, window, head, post_norm) = {
        let backend = executor::backend();
        let load = match encoder_runtime::seat_load(&backend, seat, GroupFunction::Encode) {
            Ok(l) => l,
            Err(e) => return recorded(e),
        };
        let r = &backend.residents().loads[&load];
        if let Some(model) = r.post_norm.as_ref() {
            // a post-norm encoder answers the first, the last or the mean hidden row; it has no vocabulary head
            let shape = model.shape();
            (shape.hidden, shape.vocabulary, r.positions, false, true)
        } else {
            // ABI 68: only the post-norm encoder lays out the first position; a text encoder refuses the code by name
            // before any work (`model-encode-first` is the device's, so its text encoders still answer it UNSUPPORTED)
            if tenta_device::plugin::repr::names_first_hidden(inputs) {
                return Status::UNSUPPORTED;
            }
            let Some(p) = r.program.as_ref() else {
                return Status::INVALID;
            };
            (
                p.plan.shape.hidden,
                p.plan.vocabulary,
                r.positions,
                p.has_vocabulary_head,
                false,
            )
        }
    };
    let Some(input_range) = pointer_range(inputs.as_ptr(), inputs.len()) else {
        return Status::INVALID;
    };
    let Some(output_range) = pointer_range(outputs.as_ptr(), outputs.len()) else {
        return Status::INVALID;
    };
    let Some(count_range) = pointer_range(out.cast_const(), 1) else {
        return Status::INVALID;
    };
    if overlaps(&count_range, &input_range) || overlaps(&count_range, &output_range) {
        return Status::INVALID;
    }
    let mut total = 0usize;
    for (index, (input, output)) in inputs.iter().zip(outputs).enumerate() {
        if input.admit().is_err()
            || input.tokens.len > window
            || (input.output == ENCODE_OUTPUT_SELECTED_LOGITS && !head)
        {
            return Status::INVALID;
        }
        let expected = if input.output == ENCODE_OUTPUT_SELECTED_LOGITS {
            input.select.len
        } else {
            width
        };
        if output.len != expected {
            return Status::INVALID;
        }
        let Some(range) = pointer_range(output.ptr.cast_const(), output.len) else {
            return Status::INVALID;
        };
        if [
            input_range.clone(),
            output_range.clone(),
            count_range.clone(),
        ]
        .iter()
        .any(|r| overlaps(r, &range))
        {
            return Status::INVALID;
        }
        for earlier in &outputs[..index] {
            let Some(other) = pointer_range(earlier.ptr.cast_const(), earlier.len) else {
                return Status::INVALID;
            };
            if overlaps(&range, &other) {
                return Status::INVALID;
            }
        }
        for row in inputs {
            let Some(tokens) = pointer_range(row.tokens.ptr, row.tokens.len) else {
                return Status::INVALID;
            };
            if overlaps(&range, &tokens) || overlaps(&count_range, &tokens) {
                return Status::INVALID;
            }
            if row.select.len != 0 {
                let Some(ids) = pointer_range(row.select.ptr, row.select.len) else {
                    return Status::INVALID;
                };
                if overlaps(&range, &ids) || overlaps(&count_range, &ids) {
                    return Status::INVALID;
                }
            }
        }
        let token_check =
            core_ffi::with_slice_bounded(GroupFunction::Encode, input.tokens, window, |tokens| {
                Ok(tokens.iter().all(|&id| (id as usize) < vocabulary))
            });
        let select_check = core_ffi::with_slice_bounded(
            GroupFunction::Encode,
            input.select,
            tenta_device::plugin::repr::ENCODE_MAX_SELECTED,
            |ids| Ok(ids.iter().all(|&id| (id as usize) < vocabulary)),
        );
        if token_check != Ok(true) || select_check != Ok(true) {
            return Status::INVALID;
        }
        let Some(next) = total.checked_add(expected) else {
            return Status::INVALID;
        };
        total = next;
    }
    let Some(bytes) = total.checked_mul(4) else {
        return Status::INVALID;
    };
    let (mut claim, charge) = {
        let mut backend = executor::backend();
        let charge =
            match backend.reserve_memory(crate::memory_budget::ChargeClass::Fixed, bytes as u64) {
                Ok(c) => c,
                Err(e) => return recorded(e),
            };
        let claimed = if post_norm {
            crate::post_norm_resident::claim(&mut backend, executable, seat)
                .map(EncodeClaim::PostNorm)
        } else {
            encoder_runtime::claim(&mut backend, executable, seat).map(EncodeClaim::Encoder)
        };
        match claimed {
            Ok(c) => (c, charge),
            Err(e) => {
                let _ = backend.refund_memory(crate::memory_budget::ChargeClass::Fixed, charge, 0);
                return recorded(e);
            }
        }
    };
    let mut staged = Vec::<f32>::new();
    let allocated = staged.try_reserve_exact(total);
    let mut status = if allocated.is_err() {
        on_record(|record| {
            record.note_code(
                tenta_device::plugin::repr::RefusalReasonRepr::MEMORY,
                &"the encode's staged rows could not be allocated",
            );
        });
        Status::BUSY
    } else {
        Status::OK
    };
    let backed = if status.is_ok() {
        executor::backend()
            .back_memory(crate::memory_budget::ChargeClass::Fixed, charge)
            .map_or_else(recorded, |_| Status::OK)
    } else {
        Status::OK
    };
    if !backed.is_ok() {
        status = backed;
    }
    if status.is_ok() {
        staged.resize(total, 0.0);
        let computed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let claim = match &mut claim {
                EncodeClaim::PostNorm(claim) => {
                    return post_norm_rows(claim, inputs, outputs, window, &mut staged);
                }
                EncodeClaim::Encoder(claim) => claim,
            };
            // the inputs ride the passes together, as many as one pass of the workspace holds: every weight tile is unpacked once for the pass, and each
            // input's answer has the bits it has alone (rotation, attention and the output run on its own rows)
            let capacity = claim.scratch.capacity.min(claim.scratch.cache_capacity);
            let mut offsets = Vec::<usize>::new();
            if offsets.try_reserve_exact(outputs.len()).is_err() {
                return encode_no_memory("the encode's row offsets could not be allocated");
            }
            let mut running = 0;
            for output in outputs {
                offsets.push(running);
                running += output.len;
            }
            let mut first = 0;
            while first < inputs.len() {
                let mut last = first;
                let mut rows = 0_usize;
                while last < inputs.len()
                    && (last == first || rows + inputs[last].tokens.len <= capacity)
                {
                    rows += inputs[last].tokens.len;
                    last += 1;
                }
                let mut owned = Vec::<(Vec<u32>, Vec<u32>, u64)>::new();
                if owned.try_reserve_exact(last - first).is_err() {
                    return encode_no_memory("the encode's inputs could not be allocated");
                }
                for input in &inputs[first..last] {
                    let copied = core_ffi::with_slice_bounded(
                        GroupFunction::Encode,
                        input.tokens,
                        window,
                        |tokens| {
                            core_ffi::with_slice_bounded(
                                GroupFunction::Encode,
                                input.select,
                                tenta_device::plugin::repr::ENCODE_MAX_SELECTED,
                                |ids| {
                                    let mut t = Vec::<u32>::new();
                                    let mut i = Vec::<u32>::new();
                                    if t.try_reserve_exact(tokens.len()).is_err()
                                        || i.try_reserve_exact(ids.len()).is_err()
                                    {
                                        return Ok(None);
                                    }
                                    t.extend_from_slice(tokens);
                                    i.extend_from_slice(ids);
                                    Ok(Some((t, i)))
                                },
                            )
                        },
                    );
                    match copied {
                        Ok(Some((t, i))) => owned.push((t, i, input.output.into())),
                        Ok(None) => {
                            return encode_no_memory(
                                "the encode's copy of an input could not be allocated",
                            );
                        }
                        Err(_) => return Status::INVALID,
                    }
                }
                let sequences: Vec<(&[u32], crate::encoder::CpuEncoderOutput<'_>)> = owned
                    .iter()
                    .map(|(tokens, ids, kind)| {
                        let mode = match *kind {
                            k if k == u64::from(ENCODE_OUTPUT_HIDDEN) => {
                                crate::encoder::CpuEncoderOutput::LastHidden
                            }
                            k if k == u64::from(ENCODE_OUTPUT_MEAN_HIDDEN) => {
                                crate::encoder::CpuEncoderOutput::MeanHidden
                            }
                            _ => crate::encoder::CpuEncoderOutput::SelectedLogits(ids),
                        };
                        (tokens.as_slice(), mode)
                    })
                    .collect();
                if let Some(record) = executor::backend()
                    .residents_mut()
                    .loads
                    .get_mut(&claim.load)
                {
                    record.held[claim.slot] = rows.div_ceil(16);
                }
                let encoded = claim.program.encode_sequences(
                    &claim.weights,
                    &sequences,
                    &mut claim.scratch,
                    &mut |index, answer| {
                        let at = offsets[first + index];
                        staged[at..at + outputs[first + index].len].copy_from_slice(answer);
                    },
                );
                if let Err(e) = encoded {
                    return engine_word_refusal(&e);
                }
                first = last;
            }
            Status::OK
        }));
        status = computed.unwrap_or(Status::PANIC);
    }
    let restored = match claim {
        EncodeClaim::Encoder(claim) => encoder_runtime::restore(&mut executor::backend(), claim),
        EncodeClaim::PostNorm(claim) => {
            crate::post_norm_resident::restore(&mut executor::backend(), claim)
        }
    };
    if let Err(e) = restored {
        status = recorded(e);
    }
    if status.is_ok() {
        let mut offset = 0;
        for destination in outputs {
            if !ffi::write_f32_row(*destination, &staged[offset..offset + destination.len]) {
                status = Status::INVALID;
                break;
            }
            offset += destination.len;
        }
        if status.is_ok() {
            status = answer(out, outputs.len() as u64);
        }
    }
    drop(staged);
    let refund = executor::backend().refund_memory(
        crate::memory_budget::ChargeClass::Fixed,
        charge,
        if allocated.is_ok() && backed.is_ok() {
            charge
        } else {
            0
        },
    );
    if let Err(e) = refund {
        return recorded(e);
    }
    status
}

/// **The claim one encode runs under**: a text encoder's seat and request scratch, or a post-norm encoder's seat and
/// its one working set. One lives on the stack for a call, so its size is not boxed away (a box would be an allocation
/// the word cannot refuse).
#[allow(clippy::large_enum_variant)]
enum EncodeClaim {
    Encoder(encoder_runtime::CpuEncoderClaim),
    PostNorm(crate::post_norm_resident::PostNormClaim),
}

/// **A post-norm encoder's answers into `staged`** (the outputs laid end to end, each the hidden width): each input
/// encoded alone, so its row is the same bits alone and beside any other, read from the caller's ids in place.
fn post_norm_rows(
    claim: &crate::post_norm_resident::PostNormClaim,
    inputs: &[EncodeInputRepr],
    outputs: &[MutSliceRepr<f32>],
    window: usize,
    staged: &mut [f32],
) -> Status {
    let mut at = 0;
    for (input, output) in inputs.iter().zip(outputs) {
        let into = &mut staged[at..at + output.len];
        let answered =
            core_ffi::with_slice_bounded(GroupFunction::Encode, input.tokens, window, |tokens| {
                Ok(crate::post_norm_resident::answer(
                    &claim.model,
                    tokens,
                    input.output,
                    into,
                ))
            });
        match answered {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return recorded(e),
            Err(_) => return Status::INVALID,
        }
        at += output.len;
    }
    Status::OK
}

extern "C" fn set_prefix_store_budget(seat: *const SeatContextRepr, bytes: u64) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::SetPrefixStoreBudget) {
            return status;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        let mut backend = executor::backend();
        if crate::hybrid_words::is_hybrid_seat(&backend, &seat) {
            // a hybrid's parked whole seats (ADR-0055) hold at most these bytes
            return resident_status(crate::hybrid_words::set_park_budget(
                &mut backend,
                &seat,
                bytes,
            ));
        }
        drop(backend);
        encoder_runtime::seat_load(
            &executor::backend(),
            &seat,
            GroupFunction::SetPrefixStoreBudget,
        )
        .map_or_else(|e| e.status(), |_| Status::OK)
    })
}
extern "C" fn last_step_occupancy(seat: *const SeatContextRepr, out: *mut u64) -> Status {
    word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        let backend = executor::backend();
        match encoder_runtime::seat_load(&backend, &seat, GroupFunction::LastStepOccupancy) {
            Ok(load) => answer(
                out,
                backend.residents().loads[&load].occupancy[seat.slot as usize],
            ),
            Err(e) => resident_refusal(e),
        }
    })
}
extern "C" fn get_placement_ledger(
    seat: *const SeatContextRepr,
    out: *mut PlacementLedgerRepr,
) -> Status {
    word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        match encoder_runtime::ledger(&executor::backend(), &seat) {
            Ok(row) => answer(out, row),
            Err(e) => resident_refusal(e),
        }
    })
}
fn serving_support_table() -> ServingSupportApi {
    ServingSupportApi {
        struct_size: std::mem::size_of::<ServingSupportApi>(),
        set_prefix_store_budget: Some(set_prefix_store_budget),
        get_placement_ledger: Some(get_placement_ledger),
        last_step_occupancy: Some(last_step_occupancy),
    }
}

#[cfg(test)]
#[path = "encoder_abi_tests.rs"]
mod encoder_abi_tests;

// ---- ABI 31 group 32: the speech window (TF-P02-118) ---------------------------------------------

/// **`encode_features`** (function 480): the encoder on one feature window, its product kept in the
/// seat's cross region.
extern "C" fn encode_features(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    window: *const tenta_device::plugin::repr::FeatureWindowRepr,
    out: *mut u64,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::EncodeFeatures) {
            return status;
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let (Some(seat), Some(window)) = (ffi::read_in(seat), ffi::read_in(window)) else {
            return Status::INVALID;
        };
        if window.admit().is_err() {
            return Status::INVALID;
        }
        let vision = crate::vision_resident::is_vision_seat(&executor::backend(), &seat);
        // The CPU's speech encoder takes mel windows only (ABI 37): an image window on a seat of
        // any model but a vision tower is refused. A tower refuses a mel window itself, by name.
        if !vision && window.flags != 0 {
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
        let encoded = if vision {
            crate::vision_resident::encode_features(executable, &seat, &input)
        } else {
            crate::whisper_resident::encode_features(executable, &seat, &input)
        };
        match encoded {
            Ok(positions) => answer(out, positions),
            Err(error) => resident_refusal(error),
        }
    })
}

/// **`get_cross_region`** (function 481): what a seat of the seat's model holds for the encoder.
extern "C" fn get_cross_region(
    seat: *const SeatContextRepr,
    out: *mut tenta_device::plugin::repr::CrossRegionRepr,
) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::GetCrossRegion) {
            return status;
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        let backend = executor::backend();
        let region = if crate::vision_resident::is_vision_seat(&backend, &seat) {
            crate::vision_resident::get_cross_region(&backend, &seat)
        } else {
            crate::whisper_resident::get_cross_region(&backend, &seat)
        };
        drop(backend);
        match region {
            Ok(region) => answer(out, region),
            Err(error) => resident_refusal(error),
        }
    })
}

/// **`drop_cross`** (function 482): the seat's cross region is released.
extern "C" fn drop_cross(seat: *const SeatContextRepr) -> Status {
    word(|| {
        if let Some(status) = drain_gate(GroupFunction::DropCross) {
            return status;
        }
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        let mut backend = executor::backend();
        if crate::vision_resident::is_vision_seat(&backend, &seat) {
            return resident_status(crate::vision_resident::drop_cross(&mut backend, &seat));
        }
        resident_status(crate::whisper_resident::drop_cross(&mut backend, &seat))
    })
}

/// **`attach_tower`** (ABI 38 group 36, function 520): slot `s` of the `qwen35-hybrid` the first
/// context names takes the image rows `encode_features` left in slot `s` of the vision tower the
/// second names; a null tower model detaches. Every refusal is `INVALID` by name, with no effect
/// ([`crate::hybrid_words::attach_tower`]).
extern "C" fn attach_tower(text: *const SeatContextRepr, tower: *const SeatContextRepr) -> Status {
    word(|| {
        let function = GroupFunction::AttachTower;
        if let Some(status) = drain_gate(function) {
            return status;
        }
        let (Some(text), Some(tower)) = (ffi::read_in(text), ffi::read_in(tower)) else {
            return Status::INVALID;
        };
        let attached = crate::hybrid_words::attach_tower(&mut executor::backend(), &text, &tower);
        // every refusal of the pairing is `INVALID` by name (ABI 38 §3)
        match attached {
            Ok(()) => Status::OK,
            Err(error) => {
                eprintln!("CPU resident refusal: {error}");
                Status::INVALID
            }
        }
    })
}

/// The tower-attachment group (ABI 38): its one word.
#[must_use]
pub fn tower_attachment_table() -> tenta_device::plugin::api::TowerAttachmentApi {
    tenta_device::plugin::api::TowerAttachmentApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::TowerAttachmentApi>(),
        attach_tower: Some(attach_tower),
    }
}

/// Group 32's table: all three words, as the declaration requires.
#[must_use]
pub fn speech_window_table() -> tenta_device::plugin::api::SpeechWindowApi {
    tenta_device::plugin::api::SpeechWindowApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::SpeechWindowApi>(),
        encode_features: Some(encode_features),
        get_cross_region: Some(get_cross_region),
        drop_cross: Some(drop_cross),
    }
}

#[cfg(test)]
mod encode_record_tests {
    use super::*;
    use std::io::{Error, ErrorKind};

    /// **A voice file that lacks a convolution the synthesis reads is a malformed artifact to the load**: `INVALID`
    /// with its sentence, as before the synthesis's own faults were told from the request's (49770e05e made the
    /// helper the load shared answer the engine's fault, so the load answered a retryable `BUSY`). The same lack met
    /// by a synthesis is the voice's fault, `BUSY` recorded `OTHER`. And an alphabet past the embedding's rows is
    /// refused at the load.
    #[test]
    fn a_voice_file_lacking_a_convolution_is_the_loads_invalid_and_a_synthesis_fault() {
        use tenta_tts::weights::PiperWeights;
        let _lock = crate::host::plugin_lock();
        let empty = PiperWeights::assemble(Vec::new(), &[]).expect("a voice of nothing");
        let lacking = crate::piper_voice::admit_geometry(&empty, 256).expect_err("no convolution");
        assert_eq!(lacking.kind(), ErrorKind::InvalidInput);
        let refusal = encoder_load::voice_load_refusal(lacking);
        assert_eq!(refusal.status(), Status::INVALID);
        assert!(
            refusal.to_string().contains("/enc_p/proj"),
            "the load names the convolution: {refusal}"
        );
        // the same voice met by a synthesis: the engine's fault, never the request's
        let met = crate::piper_voice::encoder(&empty, &[1, 2, 3])
            .map(|_| ())
            .expect_err("no embedding");
        assert_eq!(met.kind(), ErrorKind::InvalidData);
        assert_eq!(engine_word_refusal(&met), Status::BUSY);
        assert_eq!(last().code, RefusalReasonRepr::OTHER);
        // an alphabet past the embedding's rows is the load's to refuse
        let narrow =
            PiperWeights::assemble(vec![("sid".to_owned(), vec![4, 2], vec![0.0; 8])], &[])
                .expect("an embedding of four rows");
        let mut with_convolutions = narrow.clone();
        with_convolutions.convs = [
            "/enc_p/proj",
            "/dp/pre",
            "/dp/proj",
            "/dec/conv_pre",
            "/dec/conv_post",
        ]
        .into_iter()
        .map(|scope| {
            (
                scope.to_owned(),
                tenta_tts::weights::ConvWeights {
                    dims: [1, 1, 1],
                    weight: vec![0.0],
                    bias: None,
                    dilation: 1,
                    pad: 0,
                    stride: 1,
                    groups: 1,
                    transposed: false,
                    weight_name: scope.to_owned(),
                    bias_name: None,
                },
            )
        })
        .collect();
        assert!(crate::piper_voice::admit_geometry(&with_convolutions, 4).is_ok());
        let past = crate::piper_voice::admit_geometry(&with_convolutions, 5)
            .expect_err("five ids, four rows");
        assert_eq!(past.kind(), ErrorKind::InvalidInput);
        assert_eq!(
            encoder_load::voice_load_refusal(past).status(),
            Status::INVALID
        );
        on_record(DeviceRefusalRecord::clear);
    }

    /// **A refused `synthesize` writes its own group 39 record or none** (the host reads the record on every
    /// backend and keeps no table of its own): the word itself, called through the group's table over another
    /// word's standing memory record, is refused for its caller's shape with the record `NONE`; and the engine's
    /// refusals it passes on (`synthesis_status`) write their own (the never-fits sentence and the room's, held
    /// by the test below).
    #[test]
    fn a_refused_synthesize_writes_its_own_record_or_none() {
        let _lock = crate::host::plugin_lock();
        let synthesize = crate::piper_words::speech_synthesis_table()
            .synthesize
            .expect("the word");
        on_record(|record| record.note_code(RefusalReasonRepr::MEMORY, &"an earlier word's room"));
        let mut written = 0_u64;
        let status = synthesize(
            ModelHandle::NULL,
            std::ptr::null(),
            std::ptr::null(),
            MutSliceRepr::empty(),
            &mut written,
        );
        assert_eq!(status, Status::INVALID);
        assert_eq!(
            last().code,
            RefusalReasonRepr::NONE,
            "the earlier word's record does not stand: {:?}",
            last().text()
        );
        on_record(DeviceRefusalRecord::clear);
    }

    /// **A refused word always sets the device's record** ([`word`], the shared rule held for every word of this
    /// backend): a bare refusal status sets `NONE` over an earlier word's record; a word that noted its refusal keeps
    /// what it wrote; a caller's error noted through the resident road sets `NONE`; an answer (`OK`, `PARTIAL`)
    /// leaves the record alone; and a word that panics sets `NONE` too.
    ///
    /// **Mutation.** Leave the record where the word did not note (drop the clear in `word`): the first assertion
    /// reads the earlier word's memory sentence.
    #[test]
    fn a_refused_word_sets_the_record_even_where_it_answers_a_bare_status() {
        let _lock = crate::host::plugin_lock();
        let stale = || {
            on_record(|record| {
                record.note_code(RefusalReasonRepr::MEMORY, &"an earlier word's room")
            })
        };
        for bare in [
            Status::INVALID,
            Status::BUSY,
            Status::UNSUPPORTED,
            Status::DENIED,
        ] {
            stale();
            assert_eq!(word(|| bare), bare);
            assert_eq!(last().code, RefusalReasonRepr::NONE, "{bare:?} sets NONE");
        }
        // a word that noted its refusal keeps its own record
        stale();
        assert_eq!(
            word(|| engine_word_refusal(&Error::new(
                ErrorKind::InvalidData,
                "a fault of the pass"
            ))),
            Status::BUSY
        );
        assert_eq!(last().code, RefusalReasonRepr::OTHER);
        assert_eq!(last().text(), Some("a fault of the pass"));
        // a caller's error through the resident road sets NONE itself
        stale();
        assert_eq!(
            word(|| recorded(CpuRefusal::UnknownHandle(crate::error::HandleKind::Device))),
            Status::INVALID
        );
        assert_eq!(last().code, RefusalReasonRepr::NONE);
        // an answer leaves the record alone
        for answered in [Status::OK, Status::PARTIAL] {
            stale();
            assert_eq!(word(|| answered), answered);
            assert_eq!(
                last().code,
                RefusalReasonRepr::MEMORY,
                "{answered:?} is no refusal"
            );
        }
        // a word that only READ the record has not set it: its bare refusal still sets NONE
        stale();
        assert_eq!(
            word(|| {
                assert_eq!(read_record().code, RefusalReasonRepr::MEMORY);
                Status::INVALID
            }),
            Status::INVALID
        );
        assert_eq!(last().code, RefusalReasonRepr::NONE);
        // a panic inside the word is a refused word
        stale();
        assert_eq!(
            word(|| std::panic::resume_unwind(Box::new("a word's panic"))),
            Status::PANIC
        );
        assert_eq!(last().code, RefusalReasonRepr::NONE);
        on_record(DeviceRefusalRecord::clear);
    }

    /// The whole working set, asked and given back: the largest reservation a request can make. Ignored in the lib
    /// pass, since a strict commit limit or an address-space limit may refuse 768 MiB on a machine that is fine.
    #[test]
    #[ignore = "reserves 768 MiB of address space, which a strict commit or address-space limit may refuse"]
    fn the_whole_working_set_can_be_asked_and_given_back() {
        assert!(crate::piper_voice::probe_room(crate::piper_voice::VOICE_WORKING_BYTES).is_ok());
    }

    fn last() -> RefusalReasonRepr {
        read_record()
    }

    /// **A plan the pricing word refuses is named**: the word is asked before the load, and it answered a bare
    /// `UNSUPPORTED` (a dense decoder asked an exact prompt beside an integer decode read "plan_working_set_bytes
    /// answered unsupported" and no reason). It answers the same status with the resolver's sentence in the record.
    ///
    /// **Mutations caught (2026-11-26):** the site back on the bare status; the refusal recorded without its sentence.
    #[test]
    fn a_plan_the_pricing_word_refuses_is_named() {
        use tenta_device::plugin::repr::PrecisionRoleRepr as Role;
        use tenta_device::plugin::repr::precision_role as role;
        let _lock = crate::host::plugin_lock();
        let two_products = [
            Role::request(
                role::PROMPT_ACTIVATION,
                Role::REQUIRED,
                crate::precision::F32_ROW_MAJOR,
                [0; 4],
            ),
            Role::request(
                role::DECODE_ACTIVATION,
                Role::REQUIRED,
                crate::precision::Q8_BLOCKS,
                [0; 4],
            ),
        ];
        let reason = crate::precision::PlanFamily::OneProduct
            .resolve(&two_products)
            .expect_err("one product for the prompt and the decode");
        assert_eq!(priced_plan_refusal(reason.clone()), Status::UNSUPPORTED);
        // the record carries the sentence, under the code its words name (never `NONE`)
        assert_ne!(last().code, RefusalReasonRepr::NONE);
        assert_eq!(last().text(), Some(reason.as_str()));
        assert!(
            reason.contains("computes in one activation format for the prompt and the decode"),
            "{reason}"
        );
        let word: String = include_str!("plugin.rs")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        assert!(word.contains(
            "let (mode, compute, disk_bytes) = match family.resolve(&plan) { Ok(chosen) => ( chosen.pool_mode(), \
             crate::encoder_int::Compute::of_load(chosen.compute), chosen.disk_bytes, ), // named as the load would \
             name it: this word is asked first, so its answer is the one the operator reads Err(reason) => return \
             priced_plan_refusal(reason), };"
        ));
    }

    /// **Every `BUSY` of the encode word writes its own record over an earlier word's, memory only for a shortage of
    /// room**: the host waits for room on a memory record (up to its drain bound) and goes to the next seat on any
    /// other, so a fault of the pass itself must never read memory, whatever its sentence says, and a shortage is
    /// told by how the error was built.
    ///
    /// **Mutation caught:** a `BUSY` that writes no record, a fault recorded as memory, a code read off a `BUSY`'s
    /// words, a refused reservation not read as room, or an `INVALID` recorded as memory.
    #[test]
    fn every_busy_of_the_encode_word_records_its_own_code_over_an_earlier_record() {
        let _lock = crate::host::plugin_lock();
        let stale = |text: &str| {
            on_record(|record| record.note_text(RefusalReasonRepr::OTHER, &text));
        };
        let refused_reservation = Vec::<u8>::new()
            .try_reserve_exact(usize::MAX)
            .expect_err("no allocator reserves the address space");
        let room = [
            Error::new(ErrorKind::OutOfMemory, "the pass's rows"),
            Error::other(refused_reservation),
            Error::from(ErrorKind::WouldBlock),
        ];
        // faults of the pass: their sentences name memory and a format, and neither is read
        let faults = [
            Error::new(ErrorKind::InvalidData, "CPU integer product is nonfinite"),
            Error::new(ErrorKind::InvalidData, "an unsupported format of a plane"),
            Error::other("CPU attention worker panicked"),
            Error::other("the memory of the pass is corrupt"),
        ];
        for (errors, code) in [
            (&room[..], RefusalReasonRepr::MEMORY),
            (&faults[..], RefusalReasonRepr::OTHER),
        ] {
            for error in errors {
                stale("the budget does not hold it");
                assert_eq!(engine_word_refusal(error), Status::BUSY);
                let record = last();
                assert_eq!(record.code, code, "{error}");
                assert_eq!(record.text(), Some(error.to_string().as_str()));
            }
        }
        stale("the budget does not hold it");
        let input = Error::new(ErrorKind::InvalidInput, "a token past the vocabulary");
        assert_eq!(engine_word_refusal(&input), Status::INVALID);
        assert_eq!(last().code, RefusalReasonRepr::OTHER);
        assert_eq!(last().text(), Some("a token past the vocabulary"));
        // **a voice's request past its working set is the request's, never the device's room** (the never-fits rule):
        // `INVALID` with its own sentence and a record that is not memory, whatever stood there
        stale("the budget does not hold it");
        let past = crate::piper_voice::WorkingBudget::new(100)
            .claim(101)
            .map(|_| ())
            .expect_err("past the working set");
        assert_eq!(engine_word_refusal(&past), Status::INVALID);
        assert_eq!(last().code, RefusalReasonRepr::OTHER);
        assert_eq!(
            last().text(),
            Some(
                "voice_request_past_the_working_set: the request's frames need 101 working bytes and the voice's working \
                 set is 100 bytes: no retry serves it"
            )
        );
        // **working bytes the system refuses a voice's request are room it lacks now**: `BUSY` recorded `MEMORY`, by
        // the error's kind (the probe's), where a request the system can hold passes the probe
        stale("a seat is held");
        // a real reservation, made and given back: a few MiB reach the allocator on every machine (the whole
        // working set is the ignored test below, which a strict commit or address-space limit may refuse)
        assert!(crate::piper_voice::probe_room(8 << 20).is_ok());
        let short = crate::piper_voice::probe_room(u64::MAX).expect_err("no system holds it");
        assert_eq!(short.kind(), ErrorKind::OutOfMemory);
        assert_eq!(engine_word_refusal(&short), Status::BUSY);
        assert_eq!(last().code, RefusalReasonRepr::MEMORY);
        assert_eq!(
            last().text(),
            Some(
                "voice_room_short: the system refused the request's 18446744073709551615 working bytes"
            )
        );
        stale("a seat is held");
        assert_eq!(
            encode_no_memory("the encode's inputs could not be allocated"),
            Status::BUSY
        );
        assert_eq!(last().code, RefusalReasonRepr::MEMORY);
        on_record(DeviceRefusalRecord::clear);
    }
}
