// =============================================================================
// File: tables.rs
// Description: The `extern "C"` surface of this backend: a guard, a pointer check and a call into
//              the executor. Nothing here decides anything.
// Example: let tables = tables::tables();
// =============================================================================

//! Three rules shape every function in this file and none of them is stated twice:
//!
//! - **a panic does not cross.** Every body runs inside [`tenta_device::plugin::ffi::guard`], which
//!   turns an unwind into `Status::PANIC`. Unwinding out of an `extern "C"` function aborts the
//!   process on this target, so this is the plugin's own half of the rule and not a courtesy.
//! - **a pointer is checked before it is read.** [`crate::plugin::ffi`] is the only place that
//!   dereferences one, and a pointer it will not read becomes `Status::INVALID`.
//! - **a refusal is a status and never a default.** Every arm maps an
//!   [`crate::plugin::error::AmdPluginRefusal`] through its own `status()`, and that function has no
//!   arm that can produce `Status::UNSUPPORTED`.
//!
//! Two function pointers are deliberately null: `device_metrics` and `utilization` are the two
//! functions chapter 34 allows a present group to leave empty — "optional metrics may be empty,
//! health may not" — and this exposure publishes neither, so it says so with a null rather than with a
//! fabricated number. `health` is not among them and is implemented.
//!
//! The executable table is offered because [`crate::plugin::capability`] declares
//! `CoreInference` with the `llm-decoder` operator profile and reference ops.
//! Queues/events was absent for a similar reason until ABI version 5, when the condition that made
//! it so was corrected — see [`queues_table`].

use crate::plugin::capability;
use crate::plugin::error::AmdPluginRefusal;
use crate::plugin::executor;
use crate::plugin::ffi;
use crate::plugin::graph;
use tenta_device::plugin::api::{
    BackendApi, BackendCreateInfo, BindInfoRepr, CacheSharingApi, CapabilityBlobRepr,
    ComputePrecisionApi, DeviceEntryRepr, DeviceListRepr, DeviceSpanApi, ExecutableApi,
    ExecuteInfoRepr, ExecuteResultRepr, HealthRepr, MemoryApi, ModelArtifactLoadApi,
    ModelEncodeApi, ModelExecutionStateApi, ModelStepRowsApi, OpenedDeviceIdentityApi,
    OpenedDeviceIdentityReport, OptionalApiTable, PlacementCapabilitiesApi, PluginTables,
    QueuesEventsApi, ServingSupportApi, SpeculativeVerifyApi, TelemetryHealthApi,
    TensorCompositionApi, TensorExchangeApi, TensorGraphApi, TensorSpanApi,
    WrongAnswerDeclarationRepr,
};
use tenta_device::plugin::ffi as core_ffi;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::hosting::ExecutionBuffers;
use tenta_device::plugin::repr::EncodeInputRepr;
use tenta_device::plugin::repr::{
    ArtifactRepr, BackendHandle, BackendSubmitIdentity, BatchedStepRepr, CommitVerifiedRepr,
    ContentHashRepr, DeviceHandle, EventHandle, ExecutableHandle, ModelArtifactLoadCapabilityRepr,
    ModelHandle, ModelLoadContextRepr, ModelLoadHandle, ModelLoadWorkspacePairRepr,
    ModelSnapshotRepr, MutSliceRepr, PlacementLedgerRepr, PlacementReportRepr, PrefixContextRepr,
    ProfileRefRepr, QueueHandle, RefusalReasonRepr, SeatCapacityRepr, SeatContextRepr,
    SeatReservationRepr, SecurityEnvelope, SliceRepr, VerifyRunRepr, WorkspaceCapacityRepr,
    WorkspaceHandle, WorkspacePolicyRepr,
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

/// Runs `body` only when its answer can be delivered.
///
/// The order is the whole point, and it is the lesson `runtime/backends/cpu` records: an
/// out-parameter that cannot be written, discovered after the executor has run, leaves a published
/// effect with nothing to unwind it. Here that effect would be a KFD allocation the caller was never
/// told the identity of.
fn answering<T>(out: *mut T, body: impl FnOnce() -> Result<T, AmdPluginRefusal>) -> Status {
    if !ffi::can_write(out) {
        return Status::INVALID;
    }
    match body() {
        Ok(value) => answer(out, value),
        Err(refusal) => refusal.status(),
    }
}

/// **A word naming the model `raw`, under the lock such a word takes** ([`executor::backend_naming`]),
/// its refusal noted on the model's device ([`executor::AmdBackend::word_noted`], ABI 42 group 39):
/// the one road from this file to a word that names a resident model, drafter, voice or graph
/// model by a seat, a share, a prefix, a transfer or an image.
fn on_model<T>(
    raw: u64,
    word: impl FnOnce(&mut executor::AmdBackend) -> Result<T, AmdPluginRefusal>,
) -> Result<T, AmdPluginRefusal> {
    executor::backend_naming(raw).word_noted(executor::DeviceNamedBy::Model(raw), word)
}

/// **A word under the whole state's lock** ([`executor::backend`]), its refusal noted on the device
/// `names` resolves to (ABI 42 group 39): a device, an executable, a load, a workspace, a queue, or
/// a model a word takes the whole state for.
fn on_state<T>(
    names: executor::DeviceNamedBy,
    word: impl FnOnce(&mut executor::AmdBackend) -> Result<T, AmdPluginRefusal>,
) -> Result<T, AmdPluginRefusal> {
    executor::backend().word_noted(names, word)
}

/// Turns a result with no answer into the status it crosses as.
fn finish_unit(result: Result<(), AmdPluginRefusal>) -> Status {
    match result {
        Ok(()) => Status::OK,
        Err(refusal) => refusal.status(),
    }
}

// ---- core ---------------------------------------------------------------------------------------

extern "C" fn create(info: *const BackendCreateInfo, out: *mut BackendHandle) -> Status {
    core_ffi::guard(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(info) = ffi::read_in(info) else {
            return Status::INVALID;
        };
        answering(out, || executor::backend().create(&info))
    })
}

extern "C" fn destroy(backend: BackendHandle) -> Status {
    // the round clock's last partial block (`round-clock`, TF-P02-095 S28)
    crate::kernels::round_clock::flush();
    core_ffi::guard(|| finish_unit(executor::backend().destroy(backend)))
}

extern "C" fn probe(backend: BackendHandle, out: *mut DeviceListRepr) -> Status {
    core_ffi::guard(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let mut state = executor::backend();
        match state.probe(backend) {
            Ok(devices) => {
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
    core_ffi::guard(|| finish_unit(executor::backend().free_device_list(backend)))
}

extern "C" fn get_descriptor(device: DeviceHandle, out: *mut DeviceEntryRepr) -> Status {
    core_ffi::guard(|| {
        answering(out, || {
            on_state(executor::DeviceNamedBy::Device(device), |backend| {
                backend.descriptor(device)
            })
        })
    })
}

extern "C" fn get_capabilities(device: DeviceHandle, out: *mut CapabilityBlobRepr) -> Status {
    core_ffi::guard(|| {
        // Read off the *declaration*, never off the tables. A blob derived from the tables agrees
        // with them by construction, which would make the registry's "is this group admitted?"
        // check unfailable.
        let predicates = capability::declared_predicates().bits();
        let scopes = capability::amd_scopes().flags().bits();
        answering(out, || {
            on_state(executor::DeviceNamedBy::Device(device), |backend| {
                backend.capabilities(device, predicates, scopes)
            })
        })
    })
}

extern "C" fn open_device(
    backend: BackendHandle,
    physical: u64,
    security: *const SecurityEnvelope,
    out: *mut DeviceHandle,
) -> Status {
    core_ffi::guard(|| {
        let Some(security) = ffi::read_in(security) else {
            return Status::INVALID;
        };
        answering(out, || {
            executor::backend().open_device(backend, physical, security)
        })
    })
}

extern "C" fn close_device(device: DeviceHandle) -> Status {
    crate::kernels::round_clock::flush();
    core_ffi::guard(|| {
        finish_unit(on_state(
            executor::DeviceNamedBy::Device(device),
            |backend| backend.close_device(device),
        ))
    })
}

/// Moves this backend to the phase the core named.
///
/// The phase crosses as a `u32` because an enum's layout is not a C contract; a number this build
/// does not define is `INVALID` rather than a default phase, which would move a backend somewhere
/// its caller did not ask for.
extern "C" fn set_lifecycle_phase(backend: BackendHandle, phase: u32) -> Status {
    core_ffi::guard(|| {
        let Some(phase) = tenta_device::plugin::lifecycle::LifecyclePhase::from_repr(phase) else {
            return Status::INVALID;
        };
        finish_unit(executor::backend().set_lifecycle_phase(backend, phase))
    })
}

// ---- memory -------------------------------------------------------------------------------------

extern "C" fn alloc(device: DeviceHandle, bytes: u64, out: *mut u64) -> Status {
    core_ffi::guard(|| {
        answering(out, || {
            on_state(executor::DeviceNamedBy::Device(device), |backend| {
                backend.alloc(device, bytes)
            })
        })
    })
}

extern "C" fn free(device: DeviceHandle, allocation: u64) -> Status {
    core_ffi::guard(|| {
        finish_unit(on_state(
            executor::DeviceNamedBy::Device(device),
            |backend| backend.free(device, allocation),
        ))
    })
}

extern "C" fn copy(
    device: DeviceHandle,
    from: u64,
    to: u64,
    bytes: u64,
    out: *mut EventHandle,
) -> Status {
    core_ffi::guard(|| {
        answering(out, || {
            on_state(executor::DeviceNamedBy::Device(device), |backend| {
                backend.copy(device, from, to, bytes)
            })
        })
    })
}

extern "C" fn residency(
    device: DeviceHandle,
    allocation: u64,
    kind: u32,
    out: *mut EventHandle,
) -> Status {
    core_ffi::guard(|| {
        answering(out, || {
            on_state(executor::DeviceNamedBy::Device(device), |backend| {
                backend.residency(device, allocation, kind)
            })
        })
    })
}

extern "C" fn import_external_memory(device: DeviceHandle, external: u64, out: *mut u64) -> Status {
    core_ffi::guard(|| {
        answering(out, || {
            on_state(executor::DeviceNamedBy::Device(device), |backend| {
                backend.import_external_memory(device, external)
            })
        })
    })
}

extern "C" fn copy_from_host(
    device: DeviceHandle,
    allocation: u64,
    offset: u64,
    bytes: SliceRepr<u8>,
    out: *mut EventHandle,
) -> Status {
    core_ffi::guard(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let answered = ffi::with_in_slice(bytes, |payload| {
            on_state(executor::DeviceNamedBy::Device(device), |backend| {
                backend.copy_from_host(device, allocation, offset, payload)
            })
        });
        match answered {
            None => Status::INVALID,
            Some(Ok(event)) => answer(out, event),
            Some(Err(refusal)) => refusal.status(),
        }
    })
}

extern "C" fn copy_to_host(
    device: DeviceHandle,
    allocation: u64,
    offset: u64,
    into: MutSliceRepr<u8>,
    out: *mut EventHandle,
) -> Status {
    core_ffi::guard(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let answered = ffi::with_out_slice(into, |slot| {
            on_state(executor::DeviceNamedBy::Device(device), |backend| {
                backend.copy_to_host(device, allocation, offset, slot)
            })
        });
        match answered {
            None => Status::INVALID,
            Some(Ok(event)) => answer(out, event),
            Some(Err(refusal)) => refusal.status(),
        }
    })
}

// ---- telemetry and health -----------------------------------------------------------------------

extern "C" fn health(device: DeviceHandle, out: *mut HealthRepr) -> Status {
    core_ffi::guard(|| {
        answering(out, || {
            on_state(executor::DeviceNamedBy::Device(device), |backend| {
                backend.health(device)
            })
        })
    })
}

/// Says what this backend was told to do to its own answers.
///
/// The names are written into the buffer the caller lends, and the report states both the count and
/// the byte length so the caller can check the two against each other. A declaration that does not
/// fit is refused with `required_name_bytes` set and nothing written, never truncated: a short list
/// of admitted probes claims a backend admitted fewer than it did.
extern "C" fn wrong_answer_probes(
    device: DeviceHandle,
    names: MutSliceRepr<u8>,
    out: *mut WrongAnswerDeclarationRepr,
) -> Status {
    core_ffi::guard(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let (declared, probes) =
            match on_state(executor::DeviceNamedBy::Device(device), |backend| {
                backend.wrong_answer_declaration(device)
            }) {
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
    core_ffi::guard(|| {
        finish_unit(on_state(
            executor::DeviceNamedBy::Device(device),
            |backend| backend.subscribe_events(device),
        ))
    })
}

// ---- the tables ---------------------------------------------------------------------------------

/// The core group. Always present.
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

/// The memory group. Present because the declaration admits it.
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

// ---- queues and events ----------------------------------------------------------------------

extern "C" fn create_queue(device: DeviceHandle, kind: u32, out: *mut QueueHandle) -> Status {
    core_ffi::guard(|| {
        answering(out, || {
            on_state(executor::DeviceNamedBy::Device(device), |backend| {
                backend.create_queue(device, kind)
            })
        })
    })
}

extern "C" fn destroy_queue(queue: QueueHandle) -> Status {
    core_ffi::guard(|| {
        finish_unit(on_state(executor::DeviceNamedBy::Queue(queue), |backend| {
            backend.destroy_queue(queue)
        }))
    })
}

extern "C" fn submit(
    queue: QueueHandle,
    identity: *const BackendSubmitIdentity,
    out: *mut EventHandle,
) -> Status {
    core_ffi::guard(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(value) = ffi::read_in(identity) else {
            return Status::INVALID;
        };
        // The leases the core pinned. A submission whose lease descriptor cannot be read is refused
        // rather than run without the leases it said it held.
        let Ok(leases) = core_ffi::read_slice(
            tenta_device::plugin::groups::GroupFunction::Submit,
            value.state_read_lease_ids,
        ) else {
            return Status::INVALID;
        };
        let mut state = executor::backend();
        let result = state.word_noted(executor::DeviceNamedBy::Queue(queue), |state| {
            state.submit(queue, &value, &leases)
        });
        let owed = state.take_pending_delivery();
        // **The guard is dropped before the handler runs.** The core's completion handler executes
        // on this thread and may call straight back into this ABI; delivering it while the state is
        // locked would deadlock on the first such call.
        drop(state);
        deliver(owed, identity);
        match result {
            Ok(event) => answer(out, event),
            Err(refusal) => refusal.status(),
        }
    })
}

/// Delivers a completion the executor scheduled, and records what the handler answered.
fn deliver(
    owed: Option<(tenta_device::plugin::api::CoreCompletionCallback, u32)>,
    identity: *const BackendSubmitIdentity,
) {
    if let Some((callback, context)) = owed {
        let answered = callback(identity, context);
        executor::backend().record_callback_status(answered);
    }
}

extern "C" fn query_event(event: EventHandle, out: *mut u32) -> Status {
    core_ffi::guard(|| answering(out, || executor::backend().query_event(event)))
}

/// Waits for an event.
///
/// The timeout is read and ignored, deliberately: every event this backend hands out is complete
/// when it is handed out, so no wait here can time out. Answering `OK` immediately is the true
/// answer for any timeout, including zero.
extern "C" fn wait_event(event: EventHandle, _timeout_nanoseconds: u64) -> Status {
    core_ffi::guard(|| finish_unit(executor::backend().wait_event(event)))
}

extern "C" fn cancel_event(event: EventHandle) -> Status {
    core_ffi::guard(|| finish_unit(executor::backend().cancel_event(event)))
}

extern "C" fn register_callback(
    device: DeviceHandle,
    callback: tenta_device::plugin::api::CoreCompletionCallback,
    context: u64,
) -> Status {
    core_ffi::guard(|| {
        finish_unit(on_state(
            executor::DeviceNamedBy::Device(device),
            |backend| backend.register_callback(device, callback, context),
        ))
    })
}

extern "C" fn unregister_callback(device: DeviceHandle, context: u64) -> Status {
    core_ffi::guard(|| {
        finish_unit(on_state(
            executor::DeviceNamedBy::Device(device),
            |backend| backend.unregister_callback(device, context),
        ))
    })
}

/// The queues and events group, complete.
///
/// **It was unofferable rather than unimplemented.** Chapter 34 gated this group on `MemoryAndCopy`
/// *and* event capabilities, which `predicates_of` reads as `async_copy || interop`; this
/// exposure's asynchrony lives in AQL submission and not in a copy, so neither half held and the
/// group could not be offered by a backend that confirms the whole of `MemoryAndCopy`. The cost was
/// concrete: `copy`, `residency`, `copy_from_host` and `copy_to_host` all answer with an
/// `EventHandle`, and nothing this exposure could offer was able to look at one.
///
/// `TF-P02-072` corrected the condition to the scope chapter 11.1 defines the group inside. See
/// [`crate::plugin::executor::AmdBackend::submit`] for what a submission here does and does not
/// promise.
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

/// The telemetry and health group. Always present; the two optional metrics are null.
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

// ---- executable ---------------------------------------------------------------------------------

extern "C" fn compile_region(
    device: DeviceHandle,
    source: *const ArtifactRepr,
    out: *mut ExecutableHandle,
) -> Status {
    core_ffi::guard(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(artifact) = ffi::read_in(source) else {
            return Status::INVALID;
        };
        answering(out, || {
            on_state(executor::DeviceNamedBy::Device(device), |backend| {
                backend.compile_region(device, &artifact)
            })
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
    core_ffi::guard(|| {
        finish_unit(on_state(
            executor::DeviceNamedBy::Executable(executable),
            |backend| backend.unload_region(executable),
        ))
    })
}

extern "C" fn get_binding_schema(
    executable: ExecutableHandle,
    out: *mut ContentHashRepr,
) -> Status {
    core_ffi::guard(|| {
        answering(out, || {
            on_state(executor::DeviceNamedBy::Executable(executable), |backend| {
                backend.binding_schema(executable)
            })
        })
    })
}

extern "C" fn bind(executable: ExecutableHandle, info: *const BindInfoRepr) -> Status {
    core_ffi::guard(|| {
        let Some(info) = ffi::read_in(info) else {
            return Status::INVALID;
        };
        let Ok(allocations) = core_ffi::read_slice(GroupFunction::Bind, info.allocations) else {
            return Status::INVALID;
        };
        finish_unit(on_state(
            executor::DeviceNamedBy::Executable(executable),
            |backend| backend.bind(executable, &info, &allocations),
        ))
    })
}

extern "C" fn prepare_rebind(
    executable: ExecutableHandle,
    info: *const BindInfoRepr,
    out: *mut ExecutableHandle,
) -> Status {
    core_ffi::guard(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(info) = ffi::read_in(info) else {
            return Status::INVALID;
        };
        answering(out, || {
            on_state(executor::DeviceNamedBy::Executable(executable), |backend| {
                backend.prepare_rebind(executable, &info)
            })
        })
    })
}

extern "C" fn publish_rebind(executable: ExecutableHandle, candidate: ExecutableHandle) -> Status {
    core_ffi::guard(|| {
        finish_unit(on_state(
            executor::DeviceNamedBy::Executable(executable),
            |backend| backend.publish_rebind(executable, candidate),
        ))
    })
}

extern "C" fn abort_rebind(candidate: ExecutableHandle) -> Status {
    core_ffi::guard(|| {
        finish_unit(on_state(
            executor::DeviceNamedBy::Executable(candidate),
            |backend| backend.abort_rebind(candidate),
        ))
    })
}

extern "C" fn execute(
    executable: ExecutableHandle,
    info: *const ExecuteInfoRepr,
    out: *mut ExecuteResultRepr,
) -> Status {
    core_ffi::guard(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(info) = ffi::read_in(info) else {
            return Status::INVALID;
        };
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
        let device = state.device_of_executable(executable);
        let result = state.execute(
            executable,
            &info.identity,
            &preconditions,
            &contracts,
            ExecutionBuffers::new(&inputs, &outputs),
        );
        let result = state.noted(device, result);
        let pending = state.take_pending_delivery();
        drop(state);
        let identity: *const BackendSubmitIdentity = &info.identity;
        deliver(pending, identity);
        match result {
            Ok(value) => answer(out, value),
            Err(refusal) => refusal.status(),
        }
    })
}

extern "C" fn invalidate_executable(executable: ExecutableHandle) -> Status {
    core_ffi::guard(|| {
        finish_unit(on_state(
            executor::DeviceNamedBy::Executable(executable),
            |backend| backend.invalidate(executable),
        ))
    })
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

// ---- opened device identity --------------------------------------------------------------------

/// Reports the PCI address of the retained context an open device handle belongs to (ADR-0031).
///
/// A null or misaligned `out` answers `INVALID` before the executor is asked anything.
extern "C" fn get_opened_device_identity(
    device: DeviceHandle,
    out: *mut OpenedDeviceIdentityReport,
) -> Status {
    core_ffi::guard(|| {
        answering(out, || {
            on_state(executor::DeviceNamedBy::Device(device), |backend| {
                backend.opened_device_identity(device)
            })
        })
    })
}

/// The opened device identity group, complete. Present because the declaration admits it.
#[must_use]
pub fn opened_device_identity_table() -> OpenedDeviceIdentityApi {
    OpenedDeviceIdentityApi {
        struct_size: std::mem::size_of::<OpenedDeviceIdentityApi>(),
        get_opened_device_identity: Some(get_opened_device_identity),
    }
}

// ---- placement capabilities (ADR-0039, ABI 14 group 18) ------------------------------------------

extern "C" fn get_placement_capabilities(
    device: DeviceHandle,
    out: *mut tenta_device::plugin::repr::PlacementCapabilitiesRepr,
) -> Status {
    core_ffi::guard(|| {
        answering(out, || {
            on_state(executor::DeviceNamedBy::Device(device), |backend| {
                backend.placement_capabilities(device)
            })
        })
    })
}

/// **ABI 19's cache-encoding row**: the pairs the catalogue runs on this board.
extern "C" fn get_cache_encodings(
    device: DeviceHandle,
    out: *mut tenta_device::plugin::repr::CacheEncodingRowRepr,
) -> Status {
    core_ffi::guard(|| {
        answering(out, || {
            on_state(executor::DeviceNamedBy::Device(device), |backend| {
                backend.cache_encodings(device)
            })
        })
    })
}

extern "C" fn get_kv_block_bytes(
    device: DeviceHandle,
    shape: *const tenta_device::plugin::repr::ModelShapeRepr,
    key_encoding: u32,
    value_encoding: u32,
    out: *mut tenta_device::plugin::repr::KvBlockBytesRepr,
) -> Status {
    core_ffi::guard(|| {
        let shape = match model_in(shape) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            let mut backend = executor::backend();
            let raw = backend.open_device_raw(device);
            let cost = backend.kv_block_bytes(device, &shape, key_encoding, value_encoding);
            backend.noted(raw, cost)
        })
    })
}

extern "C" fn working_set_bytes(
    device: DeviceHandle,
    shape: *const tenta_device::plugin::repr::ModelShapeRepr,
    seats: u64,
    positions: u64,
    chunk_tokens: u64,
    out: *mut tenta_device::plugin::repr::WorkingSetRepr,
) -> Status {
    core_ffi::guard(|| {
        let shape = match model_in(shape) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            let mut backend = executor::backend();
            let raw = backend.open_device_raw(device);
            let working = backend.working_set_bytes(device, &shape, seats, positions, chunk_tokens);
            backend.noted(raw, working)
        })
    })
}

/// **The placement-capabilities group, complete (ADR-0039).** Present because
/// [`crate::plugin::capability::amd_capabilities`] declares it; descriptive only.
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

// ---- weight streaming (ADR-0040, group 19) ------------------------------------------------------

extern "C" fn streaming_window_bytes(
    device: DeviceHandle,
    shape: *const tenta_device::plugin::repr::ModelShapeRepr,
    manifest: *const ArtifactRepr,
    slots: u64,
    out: *mut tenta_device::plugin::repr::StreamingWindowRepr,
) -> Status {
    core_ffi::guard(|| {
        let shape = match model_in(shape) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let artifact = match model_in(manifest) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(bytes) =
            core_ffi::read_artifact_bytes(GroupFunction::StreamingWindowBytes, &artifact)
        else {
            return Status::INVALID;
        };
        if bytes.is_empty() {
            return Status::INVALID;
        }
        answering(out, || {
            let mut backend = executor::backend();
            let raw = backend.open_device_raw(device);
            let window =
                backend.streaming_window_bytes(device, &shape, bytes, artifact.hash, slots);
            backend.noted(raw, window)
        })
    })
}

extern "C" fn get_weights_on_disk(
    seat: *const SeatContextRepr,
    out: *mut tenta_device::plugin::repr::WeightsOnDiskRepr,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            on_model(seat.model.0.raw, |backend| {
                backend.get_weights_on_disk(&seat)
            })
        })
    })
}

extern "C" fn set_weight_tiers(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    tiers: *const tenta_device::plugin::repr::WeightTiersRepr,
) -> Status {
    core_ffi::guard(|| {
        let context = match model_in(context) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let tiers = match model_in(tiers) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut backend = executor::backend();
        let device = backend.device_of_load(load);
        let set = backend.set_weight_tiers(load, &context, &tiers);
        finish_unit(backend.noted(device, set))
    })
}

extern "C" fn set_disk_directory(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    directory: *const tenta_device::plugin::repr::DiskDirectoryRepr,
) -> Status {
    core_ffi::guard(|| {
        let context = match model_in(context) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let directory = match model_in(directory) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if directory.admit().is_err() {
            return Status::INVALID;
        }
        let mut backend = executor::backend();
        let device = backend.device_of_load(load);
        let set = backend.set_disk_directory(load, &context, &directory);
        finish_unit(backend.noted(device, set))
    })
}

/// **The disk-directory group (ABI 66, group 46).** Present because
/// [`crate::plugin::capability::amd_capabilities`] declares it beside the model group.
#[must_use]
pub fn disk_directory_table() -> tenta_device::plugin::api::DiskDirectoryApi {
    tenta_device::plugin::api::DiskDirectoryApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::DiskDirectoryApi>(),
        set_disk_directory: Some(set_disk_directory),
    }
}

extern "C" fn plan_unit_tiers(
    device: DeviceHandle,
    shape: *const tenta_device::plugin::repr::ModelShapeRepr,
    manifest: *const ArtifactRepr,
    profile: tenta_device::plugin::repr::SliceRepr<u32>,
    out: *mut tenta_device::plugin::repr::UnitTierPlanRepr,
) -> Status {
    core_ffi::guard(|| {
        let shape = match model_in(shape) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let artifact = match model_in(manifest) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(bytes) = core_ffi::read_artifact_bytes(GroupFunction::PlanUnitTiers, &artifact)
        else {
            return Status::INVALID;
        };
        if bytes.is_empty() {
            return Status::INVALID;
        }
        // The counts decide homes only, never a figure of the plan: their number is all it reads.
        let Ok(counts) = core_ffi::with_slice_bounded(
            GroupFunction::PlanUnitTiers,
            profile,
            tenta_device::plugin::repr::UNIT_PROFILE_MAX_COUNTS,
            |counts| Ok(counts.len()),
        ) else {
            return Status::INVALID;
        };
        answering(out, || {
            let mut backend = executor::backend();
            let raw = backend.open_device_raw(device);
            let plan = backend.plan_unit_tiers(device, &shape, bytes, artifact.hash, counts);
            backend.noted(raw, plan)
        })
    })
}

extern "C" fn set_unit_homes(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    homes: *const tenta_device::plugin::repr::UnitHomesRepr,
) -> Status {
    core_ffi::guard(|| {
        let context = match model_in(context) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let homes = match model_in(homes) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut backend = executor::backend();
        let device = backend.device_of_load(load);
        let set = backend.set_unit_homes(load, &context, &homes);
        finish_unit(backend.noted(device, set))
    })
}

extern "C" fn get_unit_tiers(
    seat: *const SeatContextRepr,
    out: *mut tenta_device::plugin::repr::UnitTierLedgerRepr,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            on_model(seat.model.0.raw, |backend| backend.get_unit_tiers(&seat))
        })
    })
}

/// **The weight-streaming group, complete (ADR-0040).** Present because
/// [`crate::plugin::capability::amd_capabilities`] declares it beside the model group.
#[must_use]
pub fn weight_streaming_table() -> tenta_device::plugin::api::WeightStreamingApi {
    tenta_device::plugin::api::WeightStreamingApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::WeightStreamingApi>(),
        streaming_window_bytes: Some(streaming_window_bytes),
        set_weight_tiers: Some(set_weight_tiers),
        get_weights_on_disk: Some(get_weights_on_disk),
        // ABI 47 (TF-P02-138 F3d): `unit-tiers` is declared; `plugin::unit_tiers` is the rule.
        plan_unit_tiers: Some(plan_unit_tiers),
        set_unit_homes: Some(set_unit_homes),
        get_unit_tiers: Some(get_unit_tiers),
    }
}

// ---- the model group (ABI 9) -------------------------------------------------------------------

/// Reads one in-parameter the model group passes by pointer, or says it cannot be read.
fn model_in<T: Copy>(pointer: *const T) -> Result<T, Status> {
    ffi::read_in(pointer).ok_or(Status::INVALID)
}

extern "C" fn get_model_load_capability(
    device: DeviceHandle,
    profile: *const ProfileRefRepr,
    source_context: *const tenta_device::plugin::repr::SourceOperationContext,
    out: *mut ModelArtifactLoadCapabilityRepr,
) -> Status {
    core_ffi::guard(|| {
        let profile = match model_in(profile) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let source_context = match model_in(source_context) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            on_state(executor::DeviceNamedBy::Device(device), |backend| {
                backend.get_model_load_capability(device, &profile, &source_context)
            })
        })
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
    core_ffi::guard(|| {
        let context = match model_in(context) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let artifact = match model_in(artifact) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let snapshot = match model_in(snapshot) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let policy = match model_in(policy) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(manifest) = core_ffi::read_artifact_bytes(GroupFunction::BeginModelLoad, &artifact)
        else {
            return Status::INVALID;
        };
        if manifest.is_empty() {
            return Status::INVALID;
        }
        answering(out, || {
            let mut backend = executor::backend();
            let raw = backend.open_device_raw(device);
            let begun = backend.begin_model_load(
                device,
                &context,
                manifest,
                artifact.hash,
                &snapshot,
                &policy,
            );
            backend.noted(raw, begun)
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
    core_ffi::guard(|| {
        let context = match model_in(context) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Some(status) = ffi::with_in_slice(source, |bytes| {
            let mut backend = executor::backend();
            if backend.graphs().is_load(load) {
                let device = backend.device_of_load(load);
                let written = graph::write_chunk(
                    &mut backend,
                    load,
                    &context,
                    component,
                    offset,
                    bytes,
                    &chunk_hash,
                );
                return backend
                    .noted_graph(device, written)
                    .map_or_else(|refusal| refusal.status(), |()| Status::OK);
            }
            let device = backend.device_of_load(load);
            let written =
                backend.write_model_chunk(load, &context, component, offset, bytes, chunk_hash);
            let written = backend.noted(device, written);
            // **A device error at a write names itself on stderr**: it crosses as `DEVICE_LOST`,
            // whose status carries no cause, and the write that cuts a load's arenas is where a card
            // that cannot hold what was asked of it says so (ADR-0049 S24-12b: thirty-two emulated
            // ranks on one card)
            if let Err(refusal @ AmdPluginRefusal::Device(_)) = &written {
                eprintln!("tenta-backend-amd write_model_chunk device error: {refusal}");
            }
            finish_unit(written)
        }) else {
            return Status::INVALID;
        };
        status
    })
}

extern "C" fn seal_model(
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    context: *const ModelLoadContextRepr,
    out: *mut ModelHandle,
) -> Status {
    core_ffi::guard(|| {
        let context = match model_in(context) {
            Ok(value) => value,
            Err(status) => return status,
        };
        {
            let mut backend = executor::backend();
            if backend.graphs().is_load(load) {
                if !ffi::can_write(out) {
                    return Status::INVALID;
                }
                let device = backend.device_of_load(load);
                let sealed = graph::seal(&mut backend, load, workspace, &context);
                return match backend.noted_graph(device, sealed) {
                    Ok(model) => answer(out, model),
                    Err(refusal) => refusal.status(),
                };
            }
        }
        answering(out, || {
            let mut backend = executor::backend();
            let device = backend.device_of_load(load);
            let sealed = backend.seal_model(load, workspace, &context);
            backend.noted(device, sealed)
        })
    })
}

extern "C" fn abort_model_load(
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    context: *const ModelLoadContextRepr,
) -> Status {
    core_ffi::guard(|| {
        let context = match model_in(context) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut backend = executor::backend();
        if backend.graphs().is_load(load) {
            let device = backend.device_of_load(load);
            let aborted = graph::abort(&mut backend, load, workspace, &context);
            return backend
                .noted_graph(device, aborted)
                .map_or_else(|refusal| refusal.status(), |()| Status::OK);
        }
        let device = backend.device_of_load(load);
        let aborted = backend.abort_model_load(load, workspace, &context);
        finish_unit(backend.noted(device, aborted))
    })
}

extern "C" fn release_model(model: ModelHandle, context: *const ModelLoadContextRepr) -> Status {
    crate::kernels::round_clock::flush();
    core_ffi::guard(|| {
        let context = match model_in(context) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut backend = executor::backend();
        // the device is resolved before the release, which forgets the model
        let device = backend.device_named(executor::DeviceNamedBy::Model(model.0.raw));
        if backend.graphs().is_model(model) {
            let released = graph::release_model(&mut backend, model, &context);
            return backend
                .noted_graph(device, released)
                .map_or_else(|refusal| refusal.status(), |()| Status::OK);
        }
        let released = backend.release_model(model, &context);
        finish_unit(backend.noted(device, released))
    })
}

extern "C" fn attach_workspace(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    policy: *const WorkspacePolicyRepr,
    out: *mut WorkspaceHandle,
) -> Status {
    core_ffi::guard(|| {
        let context = match model_in(context) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let policy = match model_in(policy) {
            Ok(value) => value,
            Err(status) => return status,
        };
        // ADR-0045: a graph has exactly the one workspace `begin_graph_load` opened.
        if executor::backend().graphs().is_model(model) {
            return Status::UNSUPPORTED;
        }
        answering(out, || {
            let mut backend = executor::backend();
            let device = backend.device_of_model(model.0.raw);
            let attached = backend.attach_workspace(model, &context, &policy);
            backend.noted(device, attached)
        })
    })
}

extern "C" fn get_workspace_capacity(
    workspace: WorkspaceHandle,
    context: *const ModelLoadContextRepr,
    out: *mut WorkspaceCapacityRepr,
) -> Status {
    core_ffi::guard(|| {
        let context = match model_in(context) {
            Ok(value) => value,
            Err(status) => return status,
        };
        // ADR-0045: a graph workspace's size is its answered arena, and nothing else is reported.
        if executor::backend().graphs().is_workspace(workspace) {
            return Status::UNSUPPORTED;
        }
        answering(out, || {
            on_state(executor::DeviceNamedBy::Workspace(workspace), |backend| {
                backend.get_workspace_capacity(workspace, &context)
            })
        })
    })
}

extern "C" fn release_workspace(
    workspace: WorkspaceHandle,
    context: *const ModelLoadContextRepr,
) -> Status {
    core_ffi::guard(|| {
        let context = match model_in(context) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut backend = executor::backend();
        // the device is resolved before the release, which forgets the workspace
        let device = backend.device_named(executor::DeviceNamedBy::Workspace(workspace));
        if backend.graphs().is_workspace(workspace) {
            let released = graph::release_workspace(&mut backend, workspace, &context);
            return backend
                .noted_graph(device, released)
                .map_or_else(|refusal| refusal.status(), |()| Status::OK);
        }
        let released = backend.release_workspace(workspace, &context);
        finish_unit(backend.noted(device, released))
    })
}

/// The model artifact load group, complete.
///
/// Present because [`crate::plugin::capability::amd_capabilities`] sets `model_artifact_load`, and
/// `predicates_of` reads exactly that field — so the group becomes present by the ABI's own rule
/// rather than by this table existing. Nine functions, none of them null: chapter 34 allows a
/// present group to leave only `device_metrics` and `utilization` empty.
///
/// **It is a transport, not an authority.** `ModelLoadContextRepr` carries a security envelope and
/// a device incarnation — an identity that must survive a crossing — and no linear admission;
/// ADR-0034 records the authenticated model-owner step as deliberately skipped and additive.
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

extern "C" fn install_source_parent(
    device: DeviceHandle,
    endpoint: *const tenta_device::plugin::repr::SourceParentEndpoint,
    context: *const tenta_device::plugin::repr::SourceOperationContext,
) -> Status {
    core_ffi::guard(|| {
        let endpoint = match model_in(endpoint) {
            Ok(endpoint) => endpoint,
            Err(status) => return status,
        };
        let context = match model_in(context) {
            Ok(context) => context,
            Err(status) => return status,
        };
        finish_unit(on_state(
            executor::DeviceNamedBy::Device(device),
            |backend| backend.install_source_parent(device, &endpoint, &context),
        ))
    })
}

// ---- the tensor graph group (ABI 18, ADR-0045; TF-P02-080 S6-AMD-2) -----------------------------

extern "C" fn begin_graph_load(
    device: DeviceHandle,
    context: *const ModelLoadContextRepr,
    artifact: *const ArtifactRepr,
    load: *const tenta_device::plugin::repr::GraphLoadRepr,
    out: *mut tenta_device::plugin::repr::GraphLoadAnswerRepr,
) -> Status {
    core_ffi::guard(|| {
        let function = GroupFunction::BeginGraphLoad;
        let context = match model_in(context) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let artifact = match model_in(artifact) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let load = match model_in(load) {
            Ok(value) => value,
            Err(status) => return status,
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
        let mut backend = executor::backend();
        let raw = backend.open_device_raw(device);
        let begun = graph::begin(
            &mut backend,
            device,
            &context,
            &artifact.hash,
            bytes,
            &load,
            &inputs,
            &outputs,
        );
        match backend.noted_graph(raw, begun) {
            Ok(value) => answer(out, value),
            Err(refusal) => refusal.status(),
        }
    })
}

extern "C" fn run_graph(
    seat: *const SeatContextRepr,
    requests: SliceRepr<tenta_device::plugin::repr::GraphRequestRepr>,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let Some(seat) = ffi::read_in(seat) else {
            return Status::INVALID;
        };
        if seat.admit(GroupFunction::RunGraph).is_err() || !ffi::can_write(out) {
            return Status::INVALID;
        }
        // A run of another load of the card waits for the card's one graph queue (the ADR-0039
        // amendment of 2026-11-02): a held queue makes it wait, and it is refused `BUSY` (retryable)
        // only once it has waited its own deadline (`QUEUE_WAIT_DEADLINE`, 60 s).
        let mut claimed = match graph::claim_waiting(&seat) {
            Ok(claimed) => claimed,
            Err(refusal) => {
                // **a run's refusal is its device's last reason** (ABI 42 group 39), noted under the
                // lock the claim gave back
                let status = refusal.status();
                let mut backend = executor::backend();
                let device = backend.device_named(executor::DeviceNamedBy::Model(seat.model.0.raw));
                let _ = backend.noted_graph(device, Err::<(), _>(refusal));
                return status;
            }
        };
        let max = claimed.max_requests();
        // The seat goes back whatever happens, a panic included; a batch whose completion was not
        // proven fences the load as it goes back.
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ffi::with_graph_requests(requests, max, |lent| {
                let mut ios: Vec<&mut graph::CardRequestIo<'_>> =
                    lent.iter_mut().map(|request| &mut request.io).collect();
                let answers = graph::run(&mut claimed, &mut ios)?;
                for (request, rows) in lent.iter_mut().zip(&answers) {
                    if !request.answer(rows) {
                        return Err(graph::CardGraphError::Invalid("answer"));
                    }
                }
                Ok(answers.len() as u64)
            })
        }));
        let mut backend = executor::backend();
        graph::unclaim(&mut backend, claimed);
        // **a refused run sets its device's record** (ABI 42 group 39): a graph refusal its own
        // record (a `MEMORY` `BUSY` among them), a request array that could not be read or a panic
        // none
        let device = backend.device_named(executor::DeviceNamedBy::Model(seat.model.0.raw));
        match outcome {
            Err(_) => {
                backend.note_no_record(device);
                Status::PANIC
            }
            Ok(None) => {
                backend.note_no_record(device);
                Status::INVALID
            }
            Ok(Some(Err(refusal))) => {
                let status = refusal.status();
                let _ = backend.noted_graph(device, Err::<(), _>(refusal));
                status
            }
            Ok(Some(Ok(count))) => {
                drop(backend);
                answer(out, count)
            }
        }
    })
}

/// **Group 21, tensor graph** (ADR-0045), present because
/// [`crate::plugin::capability::amd_capabilities`] declares `tensor_graph`.
#[must_use]
pub fn tensor_graph_table() -> TensorGraphApi {
    TensorGraphApi {
        struct_size: std::mem::size_of::<TensorGraphApi>(),
        begin_graph_load: Some(begin_graph_load),
        run_graph: Some(run_graph),
    }
}

// ---- group 37, shared graph weights (ABI 39, ADR-0013 amendment of 2026-11-01) -----------------

/// `share_graph_weights` (function 530): a graph load that has written nothing reads the weights
/// span of a sealed graph model of the same device ([`graph::share_weights`]).
extern "C" fn share_graph_weights(
    load: ModelLoadHandle,
    from: ModelHandle,
    context: *const ModelLoadContextRepr,
) -> Status {
    core_ffi::guard(|| {
        let context = match model_in(context) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut backend = executor::backend();
        let device = backend.device_of_load(load);
        let shared = graph::share_weights(&mut backend, load, from, &context);
        backend
            .noted_graph(device, shared)
            .map_or_else(|refusal| refusal.status(), |()| Status::OK)
    })
}

/// **Group 37, shared graph weights**, present because
/// [`crate::plugin::capability::amd_capabilities`] declares `shared_graph_weights`.
#[must_use]
pub fn shared_graph_weights_table() -> tenta_device::plugin::api::SharedGraphWeightsApi {
    tenta_device::plugin::api::SharedGraphWeightsApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::SharedGraphWeightsApi>(),
        share_graph_weights: Some(share_graph_weights),
    }
}

// ---- the model execution state group (ABI 11, ADR-0034 Stage 2) --------------------------------

extern "C" fn bind_model(executable: ExecutableHandle, seat: *const SeatContextRepr) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        finish_unit(on_state(
            executor::DeviceNamedBy::Model(seat.model.0.raw),
            |backend| backend.bind_model(executable, &seat),
        ))
    })
}

extern "C" fn reserve_seat(
    seat: *const SeatContextRepr,
    positions: u64,
    out: *mut SeatReservationRepr,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            on_model(seat.model.0.raw, |backend| {
                backend.reserve_seat(&seat, positions)
            })
        })
    })
}

extern "C" fn truncate_seat(seat: *const SeatContextRepr, positions: u64, out: *mut u64) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            on_model(seat.model.0.raw, |backend| {
                backend.truncate_seat(&seat, positions)
            })
        })
    })
}

extern "C" fn stage_side_rows(
    seat: *const SeatContextRepr,
    rows: *const tenta_device::plugin::repr::StepSideRowsRepr,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        // SAFETY: reachable only inside the `stage_side_rows` call the pointer arrived in; the reader checks the
        // pointer, the word's own admission and every slice before it reads one
        let Ok(rows) = (unsafe { tenta_device::plugin::ffi::read_step_side_rows(rows) }) else {
            return Status::INVALID;
        };
        finish_unit(on_model(seat.model.0.raw, |backend| {
            backend.stage_side_rows(&seat, rows)
        }))
    })
}

extern "C" fn stage_side_rows_behind(
    seat: *const SeatContextRepr,
    ticket: u64,
    rows: *const tenta_device::plugin::repr::StepSideRowsRepr,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        // SAFETY: reachable only inside the `stage_side_rows_behind` call the pointer arrived in; the reader checks the
        // pointer, the word's own admission and every slice before it reads one
        let Ok(rows) = (unsafe { tenta_device::plugin::ffi::read_step_side_rows(rows) }) else {
            return Status::INVALID;
        };
        finish_unit(on_model(seat.model.0.raw, |backend| {
            backend.stage_side_rows_behind(&seat, ticket, &rows)
        }))
    })
}

/// The step side rows group (ABI 78 group 50): a routed-stream model's n-gram rows of the next steps, read by the mixed
/// engine's n-gram layer.
#[must_use]
pub fn step_side_rows_table() -> tenta_device::plugin::api::StepSideRowsApi {
    tenta_device::plugin::api::StepSideRowsApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::StepSideRowsApi>(),
        stage_side_rows: Some(stage_side_rows),
        // ABI 79: a side-reading model's chained pass waits on the card for the rows staged behind it
        stage_side_rows_behind: Some(stage_side_rows_behind),
    }
}

extern "C" fn get_seat_capacity(
    seat: *const SeatContextRepr,
    capacity_out: *mut SeatCapacityRepr,
    placement_out: *mut PlacementReportRepr,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        // Both structures are written, or neither: they were read off one pool at one instant and a
        // half-written pair is a line whose halves never coexisted. So both out-parameters are
        // checked before the call, and neither is written unless both can be.
        if !ffi::can_write(capacity_out) || !ffi::can_write(placement_out) {
            return Status::INVALID;
        }
        let (capacity, placement) =
            match on_model(seat.model.0.raw, |backend| backend.get_seat_capacity(&seat)) {
                Ok(pair) => pair,
                Err(refusal) => return refusal.status(),
            };
        if !ffi::write_out(placement_out, placement) {
            return Status::INVALID;
        }
        answer(capacity_out, capacity)
    })
}

extern "C" fn park_prefix(prefix: *const PrefixContextRepr, out: *mut u32) -> Status {
    core_ffi::guard(|| {
        let prefix = match model_in(prefix) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            on_model(prefix.model.0.raw, |backend| backend.park_prefix(&prefix))
        })
    })
}

/// **ABI 26 group 28 `publish_prefix`** (ADR-0052).
extern "C" fn publish_prefix(
    share: *const tenta_device::plugin::repr::PrefixShareRepr,
    out: *mut u32,
) -> Status {
    core_ffi::guard(|| {
        let share = match model_in(share) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            on_model(share.model.0.raw, |backend| backend.publish_prefix(&share))
        })
    })
}

/// **ABI 26 group 28 `attach_prefix`** (ADR-0052).
extern "C" fn attach_prefix(
    share: *const tenta_device::plugin::repr::PrefixShareRepr,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let share = match model_in(share) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            on_model(share.model.0.raw, |backend| backend.attach_prefix(&share))
        })
    })
}

/// **ABI 26 group 28 `drop_prefix`** (ADR-0052).
extern "C" fn drop_prefix(
    share: *const tenta_device::plugin::repr::PrefixShareRepr,
    out: *mut u32,
) -> Status {
    core_ffi::guard(|| {
        let share = match model_in(share) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            on_model(share.model.0.raw, |backend| backend.drop_prefix(&share))
        })
    })
}

/// **ABI 59 group 28 `spill_prefix`**: up to `blocks` of a held handle's blocks no seat maps planned
/// into the host store; `*moved` the blocks planned.
extern "C" fn spill_prefix(
    share: *const tenta_device::plugin::repr::PrefixShareRepr,
    blocks: u64,
    moved: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let share = match model_in(share) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if !ffi::can_write(moved) {
            return Status::INVALID;
        }
        answering(moved, || {
            on_model(share.model.0.raw, |backend| {
                backend.spill_prefix(&share, blocks)
            })
        })
    })
}

/// **ABI 26 group 28 `get_prefix_holding`** (ADR-0052).
extern "C" fn get_prefix_holding(
    share: *const tenta_device::plugin::repr::PrefixShareRepr,
    out: *mut tenta_device::plugin::repr::PrefixHoldingRepr,
) -> Status {
    core_ffi::guard(|| {
        let share = match model_in(share) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            on_model(share.model.0.raw, |backend| {
                backend.get_prefix_holding(&share)
            })
        })
    })
}

/// The cache-sharing group, complete (ABI 26 group 28, ADR-0052): the dense engine shares prompt
/// prefix blocks between seats; the mixed engine, spanned models and tensor groups answer every
/// publish as a miss.
#[must_use]
pub fn cache_sharing_table() -> CacheSharingApi {
    CacheSharingApi {
        struct_size: std::mem::size_of::<CacheSharingApi>(),
        publish_prefix: Some(publish_prefix),
        attach_prefix: Some(attach_prefix),
        drop_prefix: Some(drop_prefix),
        get_prefix_holding: Some(get_prefix_holding),
        // ABI 59 `prefix-spill`: a cached prefix's blocks no seat maps spilled to the host store
        spill_prefix: Some(spill_prefix),
    }
}

/// **ABI 28 group 30 `export_prefix`** (ADR-0054). A query's destination is empty, so it is lent
/// as an empty slice rather than through [`ffi::with_out_slice`], which refuses an empty
/// descriptor.
extern "C" fn export_prefix(
    transfer: *const tenta_device::plugin::repr::PrefixTransferRepr,
    destination: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let transfer = match model_in(transfer) {
            Ok(value) => value,
            Err(status) => return status,
        };
        // The answer's out-parameter is checked before the effect, as `answering` does: a staging
        // made and never reported is host memory the caller was never told of.
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let run = |bytes: &mut [u8]| match on_model(transfer.share.model.0.raw, |backend| {
            backend.export_prefix(&transfer, bytes)
        }) {
            Ok(length) => answer(out, length),
            Err(refusal) => refusal.status(),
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
    source: SliceRepr<u8>,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let transfer = match model_in(transfer) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(status) = ffi::with_in_slice(source, |bytes| {
            match on_model(transfer.share.model.0.raw, |backend| {
                backend.import_prefix(&transfer, bytes)
            }) {
                Ok(positions) => answer(out, positions),
                Err(refusal) => refusal.status(),
            }
        }) else {
            return Status::INVALID;
        };
        status
    })
}

/// The prefix-transfer group, complete (ABI 28 group 30, ADR-0054): a published handle's transfer
/// image read out in windows and written back into an empty seat.
#[must_use]
pub fn prefix_transfer_table() -> tenta_device::plugin::api::PrefixTransferApi {
    tenta_device::plugin::api::PrefixTransferApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::PrefixTransferApi>(),
        export_prefix: Some(export_prefix),
        import_prefix: Some(import_prefix),
    }
}

/// **ABI 49 group 43 `export_seat`** (ADR-0013 amendment of 2026-11-14). A query's destination
/// is empty, so it is lent as an empty slice rather than through [`ffi::with_out_slice`].
extern "C" fn export_seat(
    image: *const tenta_device::plugin::repr::SeatImageRepr,
    destination: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let image = match model_in(image) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let run = |bytes: &mut [u8]| match on_model(image.seat.model.0.raw, |backend| {
            backend.export_seat(&image, bytes)
        }) {
            Ok(length) => answer(out, length),
            Err(refusal) => refusal.status(),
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
    source: SliceRepr<u8>,
    out: *mut tenta_device::plugin::repr::SeatImageAnswerRepr,
) -> Status {
    core_ffi::guard(|| {
        let image = match model_in(image) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(status) = ffi::with_in_slice(source, |bytes| {
            match on_model(image.seat.model.0.raw, |backend| {
                backend.import_seat(&image, bytes)
            }) {
                Ok(answered) => answer(out, answered),
                Err(refusal) => refusal.status(),
            }
        }) else {
            return Status::INVALID;
        };
        status
    })
}

/// **ABI 49 group 43 `get_seat_image_limits`**: the context names the workspace, `slot` zero.
extern "C" fn get_seat_image_limits(
    workspace: *const SeatContextRepr,
    out: *mut tenta_device::plugin::repr::SeatImageLimitsRepr,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(workspace) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if seat.slot != 0 || !ffi::can_write(out) {
            return Status::INVALID;
        }
        match on_model(seat.model.0.raw, |backend| backend.seat_image_limits(&seat)) {
            Ok(limits) => answer(out, limits),
            Err(refusal) => refusal.status(),
        }
    })
}

/// The seat-image group, complete (ABI 49 group 43): a hybrid seat's whole context read out in
/// windows straight from the cards and written back window by window into an acquired, empty seat.
#[must_use]
pub fn seat_image_table() -> tenta_device::plugin::api::SeatImageApi {
    tenta_device::plugin::api::SeatImageApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::SeatImageApi>(),
        export_seat: Some(export_seat),
        import_seat: Some(import_seat),
        get_seat_image_limits: Some(get_seat_image_limits),
    }
}

// ---- ABI 54 group 44: asynchronous prefix and seat transfers -------------------------------------

/// The workspace context a group 44 word names its model by: slot zero.
fn transfer_workspace(workspace: *const SeatContextRepr) -> Result<SeatContextRepr, Status> {
    let workspace = model_in(workspace)?;
    if workspace.slot != 0 {
        return Err(Status::INVALID);
    }
    Ok(workspace)
}

/// **ABI 54 `register_region`**: the region is the host's memory, kept past the call until it is
/// unregistered (the group's region rule), so it is handed on as an address and a length rather
/// than lent for the call.
extern "C" fn register_region(
    workspace: *const SeatContextRepr,
    region: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let workspace = match transfer_workspace(workspace) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Some(address) = std::ptr::NonNull::new(region.ptr) else {
            return Status::INVALID;
        };
        if region.len == 0 || !ffi::can_write(out) {
            return Status::INVALID;
        }
        // SAFETY: the ABI's region rule: the host keeps the region's pages mapped, and frees or
        // remaps them only after `unregister_region` answered `OK` for its id.
        match on_model(workspace.model.0.raw, |backend| unsafe {
            backend.register_region(&workspace, address, region.len as u64)
        }) {
            Ok(id) => answer(out, id),
            Err(refusal) => refusal.status(),
        }
    })
}

/// **ABI 54 `unregister_region`**.
extern "C" fn unregister_region(workspace: *const SeatContextRepr, region: u64) -> Status {
    core_ffi::guard(|| {
        let workspace = match transfer_workspace(workspace) {
            Ok(value) => value,
            Err(status) => return status,
        };
        finish_unit(on_model(workspace.model.0.raw, |backend| {
            backend.unregister_region(&workspace, region)
        }))
    })
}

/// **ABI 76 `lend_region`**: driver-owned memory lent to the host as a group 44 region.
extern "C" fn lend_region(
    workspace: *const SeatContextRepr,
    bytes: u64,
    out: *mut tenta_device::plugin::repr::LentRegionRepr,
) -> Status {
    core_ffi::guard(|| {
        let workspace = match transfer_workspace(workspace) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if bytes == 0 || !ffi::can_write(out) {
            return Status::INVALID;
        }
        match on_model(workspace.model.0.raw, |backend| {
            backend.lend_region(&workspace, bytes)
        }) {
            Ok((region, address)) => answer(
                out,
                tenta_device::plugin::repr::LentRegionRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::LentRegionRepr>(),
                    region,
                    address,
                    bytes,
                },
            ),
            Err(refusal) => refusal.status(),
        }
    })
}

/// A move's segments, bounded before a descriptor is copied.
fn transfer_segments(
    function: GroupFunction,
    segments: SliceRepr<tenta_device::plugin::repr::TransferSegmentRepr>,
) -> Result<Vec<tenta_device::plugin::repr::TransferSegmentRepr>, Status> {
    const MOST: usize = tenta_device::plugin::repr::TRANSFER_MAX_SEGMENTS as usize;
    core_ffi::with_slice_bounded(function, segments, MOST, |borrowed| Ok(borrowed.to_vec()))
        .map_err(|_| Status::INVALID)
}

fn enqueue_prefix(
    function: GroupFunction,
    transfer: *const tenta_device::plugin::repr::PrefixTransferRepr,
    segments: SliceRepr<tenta_device::plugin::repr::TransferSegmentRepr>,
    ticket: u64,
) -> Status {
    let transfer = match model_in(transfer) {
        Ok(value) => value,
        Err(status) => return status,
    };
    let segments = match transfer_segments(function, segments) {
        Ok(value) => value,
        Err(status) => return status,
    };
    finish_unit(on_model(transfer.share.model.0.raw, |backend| {
        backend.enqueue_prefix_transfer(&transfer, &segments, ticket, function)
    }))
}

/// **ABI 54 `enqueue_export_prefix`**.
extern "C" fn enqueue_export_prefix(
    transfer: *const tenta_device::plugin::repr::PrefixTransferRepr,
    segments: SliceRepr<tenta_device::plugin::repr::TransferSegmentRepr>,
    ticket: u64,
) -> Status {
    core_ffi::guard(|| {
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
    segments: SliceRepr<tenta_device::plugin::repr::TransferSegmentRepr>,
    ticket: u64,
) -> Status {
    core_ffi::guard(|| {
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
    segments: SliceRepr<tenta_device::plugin::repr::TransferSegmentRepr>,
    ticket: u64,
) -> Status {
    let image = match model_in(image) {
        Ok(value) => value,
        Err(status) => return status,
    };
    let segments = match transfer_segments(function, segments) {
        Ok(value) => value,
        Err(status) => return status,
    };
    finish_unit(on_model(image.seat.model.0.raw, |backend| {
        backend.enqueue_seat_transfer(&image, &segments, ticket, function)
    }))
}

/// **ABI 54 `enqueue_export_seat`**.
extern "C" fn enqueue_export_seat(
    image: *const tenta_device::plugin::repr::SeatImageRepr,
    segments: SliceRepr<tenta_device::plugin::repr::TransferSegmentRepr>,
    ticket: u64,
) -> Status {
    core_ffi::guard(|| enqueue_seat(GroupFunction::EnqueueExportSeat, image, segments, ticket))
}

/// **ABI 54 `enqueue_import_seat`**.
extern "C" fn enqueue_import_seat(
    image: *const tenta_device::plugin::repr::SeatImageRepr,
    segments: SliceRepr<tenta_device::plugin::repr::TransferSegmentRepr>,
    ticket: u64,
) -> Status {
    core_ffi::guard(|| enqueue_seat(GroupFunction::EnqueueImportSeat, image, segments, ticket))
}

/// **ABI 54 `poll_transfer`**.
extern "C" fn poll_transfer(
    workspace: *const SeatContextRepr,
    ticket: u64,
    out: *mut tenta_device::plugin::repr::TransferStateRepr,
) -> Status {
    core_ffi::guard(|| {
        let workspace = match transfer_workspace(workspace) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        match on_model(workspace.model.0.raw, |backend| {
            backend.poll_transfer(&workspace, ticket)
        }) {
            Ok(state) => answer(out, state),
            Err(refusal) => refusal.status(),
        }
    })
}

/// **ABI 54 `cancel_transfer`**.
extern "C" fn cancel_transfer(workspace: *const SeatContextRepr, ticket: u64) -> Status {
    core_ffi::guard(|| {
        let workspace = match transfer_workspace(workspace) {
            Ok(value) => value,
            Err(status) => return status,
        };
        finish_unit(on_model(workspace.model.0.raw, |backend| {
            backend.cancel_transfer(&workspace, ticket)
        }))
    })
}

/// **ABI 54 `collect_transfer`**.
extern "C" fn collect_transfer(
    workspace: *const SeatContextRepr,
    ticket: u64,
    out: *mut tenta_device::plugin::repr::TransferAnswerRepr,
) -> Status {
    core_ffi::guard(|| {
        let workspace = match transfer_workspace(workspace) {
            Ok(value) => value,
            Err(status) => return status,
        };
        // the answer's out-parameter is checked before the effect: a collect retires the ticket
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        match on_model(workspace.model.0.raw, |backend| {
            backend.collect_transfer(&workspace, ticket)
        }) {
            Ok(collected) => answer(out, collected),
            Err(refusal) => refusal.status(),
        }
    })
}

/// **ABI 54 `get_transfer_async_limits`**.
extern "C" fn get_transfer_async_limits(
    workspace: *const SeatContextRepr,
    out: *mut tenta_device::plugin::repr::TransferAsyncLimitsRepr,
) -> Status {
    core_ffi::guard(|| {
        let workspace = match transfer_workspace(workspace) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        match on_model(workspace.model.0.raw, |backend| {
            backend.transfer_async_limits(&workspace)
        }) {
            Ok(limits) => answer(out, limits),
            Err(refusal) => refusal.status(),
        }
    })
}

/// The asynchronous transfer group, complete (ABI 54 group 44): images moved straight between the
/// cards and registered host regions by each card's copy engine, enqueued and collected.
#[must_use]
pub fn prefix_transfer_async_table() -> tenta_device::plugin::api::PrefixTransferAsyncApi {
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

/// **ABI 30 group 31 `prefill_rows`** (ADR-0058): every chunk admitted and read before the
/// executor runs any, its rows written into the caller's destinations, complete on return.
extern "C" fn prefill_rows(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    chunks: SliceRepr<tenta_device::plugin::repr::PrefillChunkRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let function = GroupFunction::PrefillRows;
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        // bounded before a descriptor is copied (the review's L2)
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
        // The call's own rules, the ones the host held it to, before anything is read further.
        if tenta_device::plugin::repr::admit_prefill_rows(&chunks, &widths, None).is_err() {
            return Status::INVALID;
        }
        let mut planned = Vec::with_capacity(chunks.len());
        for chunk in &chunks {
            let Ok(tokens) = core_ffi::read_slice(function, chunk.tokens) else {
                return Status::INVALID;
            };
            planned.push(crate::plugin::resident::SeatPrefillChunk {
                slot: chunk.slot,
                decides: chunk.deciding(),
                first: chunk.first_position,
                tokens,
                prompt_end: chunk.prompt_end,
                cut_ms: chunk.cut_ms(),
            });
        }
        // Checked before the effect, as `verify_rows` checks it.
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let run = |words: &mut [&mut [f32]]| match executor::prefill_rows_unlocked(
            executable, &seat, &planned, words,
        ) {
            Ok(written) => answer(out, written),
            Err(refusal) => refusal.status(),
        };
        // **A call whose chunks decide nothing has no destination** (TF-P02-117): every chunk of
        // a prompt but its last. `with_out_rows` refuses an empty list, as a word that must write
        // a row should, so such a call was answered `INVALID` and every one of those chunks went
        // the lone road (`execute`) after it: the packed word only ever ran a prompt's last chunk.
        if destinations.is_empty() {
            return run(&mut []);
        }
        let Some(status) = ffi::with_out_rows(&destinations, run) else {
            return Status::INVALID;
        };
        status
    })
}

/// **ABI 72 group 48 `prefill_chunk_run`** (the ADR-0013 amendments of 2026-12-04 and 2026-12-08): one seat's
/// consecutive prompt chunks in one word, each bit for bit the `prefill_rows` call of that one chunk after the ones
/// before it. The run is admitted whole before any chunk moves; past admission the count of chunks written whole is
/// written on every answer, the first failure's own status beside it (`PARTIAL` where the seat stands where nothing
/// can say).
extern "C" fn prefill_chunk_run(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    chunks: SliceRepr<tenta_device::plugin::repr::PrefillChunkRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let function = GroupFunction::PrefillChunkRun;
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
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
            planned.push(crate::plugin::resident::SeatPrefillChunk {
                slot: chunk.slot,
                decides: chunk.deciding(),
                first: chunk.first_position,
                tokens,
                prompt_end: chunk.prompt_end,
                cut_ms: chunk.cut_ms(),
            });
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let run = |words: &mut [&mut [f32]]| {
            let (written, answered) =
                executor::prefill_chunk_run_unlocked(executable, &seat, &planned, words);
            match answered {
                Ok(()) => answer(out, written),
                Err(refusal) => {
                    if !ffi::write_out(out, written) {
                        return Status::INVALID;
                    }
                    refusal.status()
                }
            }
        };
        // (a run whose last chunk decides nothing has no destination)
        if destinations.is_empty() {
            return run(&mut []);
        }
        let Some(status) = ffi::with_out_rows(&destinations, run) else {
            return Status::INVALID;
        };
        status
    })
}

/// The region lending group (ABI 76 group 49): the move pool's chunks in driver-owned memory.
#[must_use]
pub fn region_lending_table() -> tenta_device::plugin::api::RegionLendingApi {
    tenta_device::plugin::api::RegionLendingApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::RegionLendingApi>(),
        lend_region: Some(lend_region),
    }
}

/// The prompt chunk run group (ABI 72 group 48): one seat's chunks in one word, a lone prompt's pairs of whole chunks
/// joined into one wide pass where the engine runs one ([`crate::plugin::resident`]'s `prefill_chunk_run`).
#[must_use]
pub fn prompt_chunk_run_table() -> tenta_device::plugin::api::PromptChunkRunApi {
    tenta_device::plugin::api::PromptChunkRunApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::PromptChunkRunApi>(),
        prefill_chunk_run: Some(prefill_chunk_run),
    }
}

/// The batched-prefill group (ABI 30 group 31, ADR-0058): one prompt chunk on each of several
/// seats in one call.
#[must_use]
pub fn batched_prefill_table() -> tenta_device::plugin::api::BatchedPrefillApi {
    tenta_device::plugin::api::BatchedPrefillApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::BatchedPrefillApi>(),
        prefill_rows: Some(prefill_rows),
    }
}

/// **ABI 27 group 29 `set_snapshot_budget`** (ADR-0053).
extern "C" fn set_snapshot_budget(seat: *const SeatContextRepr, bytes: u64) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        finish_unit(on_model(seat.model.0.raw, |backend| {
            backend.set_snapshot_budget(&seat, bytes)
        }))
    })
}

/// **ABI 27 group 29 `get_snapshot_store`** (ADR-0053).
extern "C" fn get_snapshot_store(
    seat: *const SeatContextRepr,
    out: *mut tenta_device::plugin::repr::SnapshotStoreRepr,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            on_model(seat.model.0.raw, |backend| {
                backend.get_snapshot_store(&seat)
            })
        })
    })
}

/// The recurrent-snapshots group, complete (ABI 27 group 29, ADR-0053): the mixed engine keeps a
/// seat's recurrent state and window with each prefix handle it publishes.
#[must_use]
pub fn recurrent_snapshots_table() -> tenta_device::plugin::api::RecurrentSnapshotsApi {
    tenta_device::plugin::api::RecurrentSnapshotsApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::RecurrentSnapshotsApi>(),
        set_snapshot_budget: Some(set_snapshot_budget),
        get_snapshot_store: Some(get_snapshot_store),
    }
}

extern "C" fn unpark_prefix(prefix: *const PrefixContextRepr, out: *mut u64) -> Status {
    core_ffi::guard(|| {
        let prefix = match model_in(prefix) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            on_model(prefix.model.0.raw, |backend| backend.unpark_prefix(&prefix))
        })
    })
}

extern "C" fn drop_parked_prefix(prefix: *const PrefixContextRepr, out: *mut u32) -> Status {
    core_ffi::guard(|| {
        let prefix = match model_in(prefix) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            on_model(prefix.model.0.raw, |backend| {
                backend.drop_parked_prefix(&prefix)
            })
        })
    })
}

extern "C" fn read_parked_prefix(
    prefix: *const PrefixContextRepr,
    destination: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let prefix = match model_in(prefix) {
            Ok(value) => value,
            Err(status) => return status,
        };
        // The answer's out-parameter is checked before the effect, as `answering` does: a
        // pointer found unwritable after the store or the seats moved leaves an effect the caller
        // was never told of.
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(status) = ffi::with_out_slice(destination, |bytes| {
            match on_model(prefix.model.0.raw, |backend| {
                backend.read_parked_prefix(&prefix, bytes)
            }) {
                Ok(positions) => answer(out, positions),
                Err(refusal) => refusal.status(),
            }
        }) else {
            return Status::INVALID;
        };
        status
    })
}

extern "C" fn admit_parked_prefix(
    prefix: *const PrefixContextRepr,
    bytes: SliceRepr<u8>,
    out: *mut u32,
) -> Status {
    core_ffi::guard(|| {
        let prefix = match model_in(prefix) {
            Ok(value) => value,
            Err(status) => return status,
        };
        // The answer's out-parameter is checked before the effect, as `answering` does: a
        // pointer found unwritable after the store or the seats moved leaves an effect the caller
        // was never told of.
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(status) = ffi::with_in_slice(bytes, |source| {
            match on_model(prefix.model.0.raw, |backend| {
                backend.admit_parked_prefix(&prefix, source)
            }) {
                Ok(fitted) => answer(out, fitted),
                Err(refusal) => refusal.status(),
            }
        }) else {
            return Status::INVALID;
        };
        status
    })
}

extern "C" fn restore_prefix_bytes(
    prefix: *const PrefixContextRepr,
    bytes: SliceRepr<u8>,
    out: *mut u32,
) -> Status {
    core_ffi::guard(|| {
        let prefix = match model_in(prefix) {
            Ok(value) => value,
            Err(status) => return status,
        };
        // The answer's out-parameter is checked before the effect, as `answering` does: a
        // pointer found unwritable after the store or the seats moved leaves an effect the caller
        // was never told of.
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(status) = ffi::with_in_slice(bytes, |source| {
            match on_model(prefix.model.0.raw, |backend| {
                backend.restore_prefix_bytes(&prefix, source)
            }) {
                Ok(written) => answer(out, written),
                Err(refusal) => refusal.status(),
            }
        }) else {
            return Status::INVALID;
        };
        status
    })
}

extern "C" fn graft_prefix_bytes(
    prefix: *const PrefixContextRepr,
    bytes: SliceRepr<u8>,
    out: *mut u32,
) -> Status {
    core_ffi::guard(|| {
        let prefix = match model_in(prefix) {
            Ok(value) => value,
            Err(status) => return status,
        };
        // The answer's out-parameter is checked before the effect, as `answering` does: a
        // pointer found unwritable after the store or the seats moved leaves an effect the caller
        // was never told of.
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(status) = ffi::with_in_slice(bytes, |source| {
            match on_model(prefix.model.0.raw, |backend| {
                backend.graft_prefix_bytes(&prefix, source)
            }) {
                Ok(grafted) => answer(out, grafted),
                Err(refusal) => refusal.status(),
            }
        }) else {
            return Status::INVALID;
        };
        status
    })
}

extern "C" fn decode_batched(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<BatchedStepRepr>,
    presence: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(steps) = core_ffi::read_slice(GroupFunction::DecodeBatched, steps) else {
            return Status::INVALID;
        };
        // The answer's out-parameter is checked before the effect, as `answering` does: a
        // pointer found unwritable after the store or the seats moved leaves an effect the caller
        // was never told of.
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(status) = ffi::with_out_slice(presence, |marks| {
            match on_state(
                executor::DeviceNamedBy::Model(seat.model.0.raw),
                |backend| backend.decode_batched(executable, &seat, &steps, marks),
            ) {
                Ok(rows) => answer(out, rows),
                Err(refusal) => refusal.status(),
            }
        }) else {
            return Status::INVALID;
        };
        status
    })
}

extern "C" fn release_seat(seat: *const SeatContextRepr) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        finish_unit(on_model(seat.model.0.raw, |backend| {
            backend.release_seat(&seat)
        }))
    })
}

// ---- seat lifecycle (ABI 41 group 38, ADR-0067 step 3) ----------------------------------------

extern "C" fn acquire_seat(
    workspace: *const SeatContextRepr,
    out: *mut tenta_device::plugin::repr::SeatAcquireRepr,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(workspace) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            on_model(seat.model.0.raw, |backend| backend.acquire_seat(&seat))
        })
    })
}

extern "C" fn retire_seat(seat: *const SeatContextRepr) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        finish_unit(on_model(seat.model.0.raw, |backend| {
            backend.retire_seat(&seat)
        }))
    })
}

extern "C" fn get_seat_supply(
    workspace: *const SeatContextRepr,
    out: *mut tenta_device::plugin::repr::SeatSupplyRepr,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(workspace) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            on_model(seat.model.0.raw, |backend| backend.get_seat_supply(&seat))
        })
    })
}

extern "C" fn pin_seat(seat: *const SeatContextRepr, pinned: u32) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        finish_unit(on_model(seat.model.0.raw, |backend| {
            backend.pin_seat(&seat, pinned)
        }))
    })
}

/// **ABI 56 group 38 `spill_seat`**: up to `blocks` of the seat's oldest unshared blocks moved to
/// its model's host store, the blocks moved written out.
extern "C" fn spill_seat(seat: *const SeatContextRepr, blocks: u64, moved: *mut u64) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if !ffi::can_write(moved) {
            return Status::INVALID;
        }
        answering(moved, || {
            on_model(seat.model.0.raw, |backend| {
                backend.spill_seat(&seat, blocks)
            })
        })
    })
}

/// The seat-lifecycle group (ABI 41 group 38, ADR-0067 step 3): seats taken from the workspace's
/// pools on demand and given back.
#[must_use]
pub fn seat_lifecycle_table() -> tenta_device::plugin::api::SeatLifecycleApi {
    tenta_device::plugin::api::SeatLifecycleApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::SeatLifecycleApi>(),
        acquire_seat: Some(acquire_seat),
        retire_seat: Some(retire_seat),
        get_seat_supply: Some(get_seat_supply),
        // ABI 53 `seat-pin`: a pinned seat's blocks spill last
        pin_seat: Some(pin_seat),
        // ABI 56 `seat-spill`: a seat's blocks spilled on the host's word
        spill_seat: Some(spill_seat),
    }
}

// ---- serving support (ADR-0037, group 16) -----------------------------------------------------

extern "C" fn set_prefix_store_budget(seat: *const SeatContextRepr, bytes: u64) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        finish_unit(on_model(seat.model.0.raw, |backend| {
            backend.set_prefix_store_budget(&seat, bytes)
        }))
    })
}

extern "C" fn get_placement_ledger(
    seat: *const SeatContextRepr,
    out: *mut PlacementLedgerRepr,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            on_model(seat.model.0.raw, |backend| {
                backend.get_placement_ledger(&seat)
            })
        })
    })
}

extern "C" fn last_step_occupancy(seat: *const SeatContextRepr, out: *mut u64) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            on_model(seat.model.0.raw, |backend| {
                backend.last_step_occupancy(&seat)
            })
        })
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
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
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
                match executor::step_rows_unlocked(executable, &seat, &steps, words, marks) {
                    Ok(written) => answer(out, written),
                    Err(refusal) => refusal.status(),
                }
            })
        }) else {
            return Status::INVALID;
        };
        status
    })
}

// ---- ABI 32/33 group 33: greedy rows (ADR-0063) ------------------------------------------------

type GreedyPick = tenta_device::plugin::repr::GreedyPickRepr;

/// **The records a greedy word writes**, as [`ffi::with_out_values`] lends them — and none, for a
/// call that flags nothing, which that lender refuses as an empty list.
fn with_out_picks<R>(
    answers: MutSliceRepr<GreedyPick>,
    body: impl FnOnce(&mut [GreedyPick]) -> R,
) -> Option<R> {
    if answers.len == 0 {
        return Some(body(&mut []));
    }
    ffi::with_out_values(answers, body)
}

/// **The caller's row destinations**, lent as [`ffi::with_out_rows`] lends them — and none, for a
/// call whose every entry is flagged.
fn with_greedy_rows<R>(
    destinations: &[MutSliceRepr<f32>],
    body: impl FnOnce(&mut [&mut [f32]]) -> R,
) -> Option<R> {
    if destinations.is_empty() {
        return Some(body(&mut []));
    }
    ffi::with_out_rows(destinations, body)
}

/// **ABI 32 group 33 `step_greedy`** (ADR-0063): `step_rows` with a flag a step. A step flagged
/// `1` answers the greedy pick of its row into the next record; on a model that picks on the card
/// its row never leaves the card. Admitted by the repr's rule before anything is borrowed and by
/// the hosts' own `admit_step_greedy_request` once the destinations are lent.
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
    core_ffi::guard(|| {
        let function = GroupFunction::StepGreedy;
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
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
        let answered = with_greedy_rows(&destinations, |words| {
            with_out_picks(answers, |records| {
                ffi::with_out_slice(presence, |marks| {
                    if tenta_device::plugin::hosting::admit_step_greedy_request(
                        &steps, &flags, words, records, marks, function,
                    )
                    .is_err()
                    {
                        return Status::INVALID;
                    }
                    match executor::step_greedy_unlocked(
                        executable, &seat, &steps, &flags, words, records, marks,
                    ) {
                        Ok(written) => answer(out, written),
                        Err(refusal) => refusal.status(),
                    }
                })
            })
        });
        match answered {
            Some(Some(Some(status))) => status,
            _ => Status::INVALID,
        }
    })
}

/// **ABI 32 group 33 `prefill_greedy`** (ADR-0063): `prefill_rows` with a flag a chunk, `1` only
/// on a deciding chunk.
extern "C" fn prefill_greedy(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    chunks: SliceRepr<tenta_device::plugin::repr::PrefillChunkRepr>,
    picks: SliceRepr<u8>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    answers: MutSliceRepr<GreedyPick>,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let function = GroupFunction::PrefillGreedy;
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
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
            planned.push(crate::plugin::resident::SeatPrefillChunk {
                slot: chunk.slot,
                decides: chunk.deciding(),
                first: chunk.first_position,
                tokens,
                prompt_end: chunk.prompt_end,
                cut_ms: chunk.cut_ms(),
            });
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let inputs: Vec<tenta_device::plugin::repr::PrefillChunkInput<'_>> = planned
            .iter()
            .map(|chunk| tenta_device::plugin::repr::PrefillChunkInput {
                slot: chunk.slot,
                decides: chunk.decides,
                decode_row: false,
                first_position: chunk.first,
                tokens: &chunk.tokens,
                prompt_end: chunk.prompt_end,
            })
            .collect();
        let answered = with_greedy_rows(&destinations, |words| {
            with_out_picks(answers, |records| {
                if tenta_device::plugin::hosting::admit_prefill_greedy_request(
                    &inputs, &flags, words, records, function,
                )
                .is_err()
                {
                    return Status::INVALID;
                }
                match executor::prefill_greedy_unlocked(
                    executable, &seat, &planned, &flags, words, records,
                ) {
                    Ok(written) => answer(out, written),
                    Err(refusal) => refusal.status(),
                }
            })
        });
        match answered {
            Some(Some(status)) => status,
            _ => Status::INVALID,
        }
    })
}

/// **ABI 33 group 33 `verify_greedy`** (ADR-0063): `verify_rows` with a flag a run. Every row of a
/// run flagged `1` answers its greedy pick into the next record; the other runs' rows go to the
/// destinations in order, and every seat moves as `verify_rows` moves it.
extern "C" fn verify_greedy(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    runs: SliceRepr<VerifyRunRepr>,
    picks: SliceRepr<u8>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    answers: MutSliceRepr<GreedyPick>,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let function = GroupFunction::VerifyGreedy;
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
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
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        if tenta_device::plugin::repr::admit_verify_greedy(
            &runs,
            &flags,
            &widths,
            answers.len,
            None,
            verify_rows_most(&seat),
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
        let answered = with_greedy_rows(&destinations, |words| {
            with_out_picks(answers, |records| {
                if tenta_device::plugin::hosting::admit_verify_greedy_request(
                    &inputs,
                    &flags,
                    words,
                    records,
                    verify_rows_most(&seat),
                    function,
                )
                .is_err()
                {
                    return Status::INVALID;
                }
                match executor::verify_greedy_unlocked(
                    executable, &seat, &planned, &flags, words, records,
                ) {
                    Ok(written) => answer(out, written),
                    Err(refusal) => refusal.status(),
                }
            })
        });
        match answered {
            Some(Some(status)) => status,
            _ => Status::INVALID,
        }
    })
}

/// **The greedy rows group** (ABI 32/33 group 33, ADR-0063): the batched decode, the batched
/// prefill and the verify pass with a flag an entry. Present because
/// [`crate::plugin::capability::amd_capabilities`] declares `greedy-rows` and `greedy-verify`.
#[must_use]
pub fn greedy_rows_table() -> tenta_device::plugin::api::GreedyRowsApi {
    tenta_device::plugin::api::GreedyRowsApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::GreedyRowsApi>(),
        step_greedy: Some(step_greedy),
        prefill_greedy: Some(prefill_greedy),
        verify_greedy: Some(verify_greedy),
    }
}

type SampledPick = tenta_device::plugin::repr::SampledPickRepr;
type SamplingParams = tenta_device::plugin::repr::SamplingParamsRepr;

/// **The sampled records a sampled word writes**, as [`ffi::with_out_values`] lends them — and
/// none, for a call that samples nothing.
fn with_out_sampled<R>(
    answers: MutSliceRepr<SampledPick>,
    body: impl FnOnce(&mut [SampledPick]) -> R,
) -> Option<R> {
    if answers.len == 0 {
        return Some(body(&mut []));
    }
    ffi::with_out_values(answers, body)
}

/// **ABI 45 group 42 `step_sampled`**: `step_greedy` with a kind a step, `2` answering the step's
/// sampled pick (`SampledPickRepr::of_row` under its parameters) into the next sampled record; on
/// a model that picks on the card its row never leaves the card. Admitted by the repr's rule before
/// anything is borrowed and by the hosts' own `admit_step_sampled_request` once the destinations
/// are lent.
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
    core_ffi::guard(|| {
        let function = GroupFunction::StepSampled;
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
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
        let answered = with_greedy_rows(&destinations, |words| {
            with_out_picks(greedy, |records| {
                with_out_sampled(sampled, |drawn| {
                    ffi::with_out_slice(presence, |marks| {
                        if tenta_device::plugin::hosting::admit_step_sampled_request(
                            &steps, &kinds, &params, words, records, drawn, marks, true, function,
                        )
                        .is_err()
                        {
                            return Status::INVALID;
                        }
                        match executor::step_sampled_unlocked(
                            executable, &seat, &steps, &kinds, &params, words, records, drawn,
                            marks,
                        ) {
                            Ok(written) => answer(out, written),
                            Err(refusal) => refusal.status(),
                        }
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
    core_ffi::guard(|| {
        let function = GroupFunction::VerifySampled;
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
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
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        if tenta_device::plugin::repr::admit_verify_sampled(
            &runs,
            &kinds,
            &params,
            &widths,
            greedy.len,
            sampled.len,
            None,
            verify_rows_most(&seat),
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
        let answered = with_greedy_rows(&destinations, |words| {
            with_out_picks(greedy, |records| {
                with_out_sampled(sampled, |drawn| {
                    if tenta_device::plugin::hosting::admit_verify_sampled_request(
                        &inputs,
                        &kinds,
                        &params,
                        words,
                        records,
                        drawn,
                        true,
                        verify_rows_most(&seat),
                        function,
                    )
                    .is_err()
                    {
                        return Status::INVALID;
                    }
                    match executor::verify_sampled_unlocked(
                        executable, &seat, &planned, &kinds, &params, words, records, drawn,
                    ) {
                        Ok(written) => answer(out, written),
                        Err(refusal) => refusal.status(),
                    }
                })
            })
        });
        match answered {
            Some(Some(Some(status))) => status,
            _ => Status::INVALID,
        }
    })
}

/// **ABI 46 group 42 `verify_speculative`**: `verify_sampled` with speculative runs, each row of a
/// run of kind `3` answering `SpeculativePickRepr::of_row` judging the run's next proposal record.
/// Admitted by the repr's rule before anything is borrowed and by the hosts' own
/// `admit_verify_speculative_request` once the destinations are lent.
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
    core_ffi::guard(|| {
        let function = GroupFunction::VerifySpeculative;
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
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
        let destinations = if rows.len == 0 {
            Vec::new()
        } else {
            let Ok(destinations) = core_ffi::read_slice(function, rows) else {
                return Status::INVALID;
            };
            destinations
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
        let answered = with_greedy_rows(&destinations, |words| {
            with_out_picks(greedy, |records| {
                with_out_sampled(sampled, |drawn| {
                    with_out_list(speculative, |judged| {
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
                            verify_rows_most(&seat),
                            function,
                        )
                        .is_err()
                        {
                            return Status::INVALID;
                        }
                        match executor::verify_speculative_unlocked(
                            executable, &seat, &planned, &kinds, &params, &proposals, words,
                            records, drawn, judged,
                        ) {
                            Ok(written) => answer(out, written),
                            Err(refusal) => refusal.status(),
                        }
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

/// A record list the host lends (empty when it lends none).
fn with_out_list<T: Copy, R>(
    answers: MutSliceRepr<T>,
    body: impl FnOnce(&mut [T]) -> R,
) -> Option<R> {
    if answers.len == 0 {
        return Some(body(&mut []));
    }
    ffi::with_out_values(answers, body)
}

/// **ABI 46 group 42 `draft_sampled`**: `draft` with a draw, each proposal record holding the
/// drafter's candidates and the token drawn from them.
extern "C" fn draft_sampled(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    last_token: u32,
    params: *const SamplingParams,
    proposals: MutSliceRepr<tenta_device::plugin::repr::DraftProposalRepr>,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Some(params) = ffi::read_in(params) else {
            return Status::INVALID;
        };
        if tenta_device::plugin::repr::admit_draft_sampled(&params, proposals.len).is_err()
            || !ffi::can_write(out)
        {
            return Status::INVALID;
        }
        let Some(status) = ffi::with_out_values(proposals, |into| {
            match executor::draft_sampled_unlocked(executable, &seat, last_token, &params, into) {
                Ok(written) => answer(out, written),
                Err(refusal) => refusal.status(),
            }
        }) else {
            return Status::INVALID;
        };
        status
    })
}

/// **The sampled rows group** (ABI 45 group 42): the batched decode and the verify pass with a kind
/// an entry, a sampled pick drawn on the card. Present because
/// [`crate::plugin::capability::amd_capabilities`] declares `sampled-rows`.
#[must_use]
pub fn sampled_rows_table() -> tenta_device::plugin::api::SampledRowsApi {
    tenta_device::plugin::api::SampledRowsApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::SampledRowsApi>(),
        step_sampled: Some(step_sampled),
        verify_sampled: Some(verify_sampled),
        verify_speculative: Some(verify_speculative),
        draft_sampled: Some(draft_sampled),
    }
}

/// **ADR-0043's encode word** (group 20): each input a whole sequence on a borrowed empty seat, each
/// answer into the caller's own `f32` storage, complete on return.
extern "C" fn encode(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    inputs: SliceRepr<EncodeInputRepr>,
    outputs: SliceRepr<MutSliceRepr<f32>>,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(inputs) = core_ffi::with_slice_bounded(
            GroupFunction::Encode,
            inputs,
            tenta_device::plugin::repr::ENCODE_MAX_INPUTS,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        // ABI 68: only the post-norm cross-encoder lays out the first position; a text encoder refuses
        // the code by name before any work (`model-encode-first` is the device's declaration)
        if tenta_device::plugin::repr::names_first_hidden(&inputs) {
            match on_state(
                executor::DeviceNamedBy::Model(seat.model.0.raw),
                |backend| backend.encode_answers_first(executable, &seat),
            ) {
                Ok(true) => {}
                Ok(false) => return Status::UNSUPPORTED,
                Err(refusal) => return refusal.status(),
            }
        }
        // ABI 19's mean pooling is declared (`model_encode_mean`, TF-P02-079 Nemotron): the mixed
        // engine averages every position's normalized row on the card. The code's own rule — no
        // selection beside it — is `admit`'s, below.
        // **The counts first, then the lengths, then the copies** (TF-P02-079 review LOW-5): one
        // destination per input is compared before either list is followed, the destinations are
        // read under the inputs' own bound, and every input's length is held to the bound model's
        // window before a token of it is copied.
        if outputs.len != inputs.len() {
            return Status::INVALID;
        }
        let Ok(destinations) = core_ffi::with_slice_bounded(
            GroupFunction::Encode,
            outputs,
            tenta_device::plugin::repr::ENCODE_MAX_INPUTS,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        let window = match on_state(
            executor::DeviceNamedBy::Model(seat.model.0.raw),
            |backend| backend.encode_window(executable, &seat),
        ) {
            Ok(window) => window,
            Err(refusal) => return refusal.status(),
        };
        let mut owned = Vec::with_capacity(inputs.len());
        for input in &inputs {
            if input.admit().is_err() {
                return Status::INVALID;
            }
            if window != 0 && input.tokens.len as u64 > window {
                return Status::INVALID;
            }
            let (Ok(tokens), Ok(select)) = (
                core_ffi::read_slice(GroupFunction::Encode, input.tokens),
                core_ffi::read_slice(GroupFunction::Encode, input.select),
            ) else {
                return Status::INVALID;
            };
            owned.push(crate::plugin::resident::EncodeRequest {
                tokens,
                select,
                mean: input.output == tenta_device::plugin::repr::ENCODE_OUTPUT_MEAN_HIDDEN,
                first: input.output == tenta_device::plugin::repr::ENCODE_OUTPUT_FIRST_HIDDEN,
            });
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(status) = ffi::with_out_rows(&destinations, |words| {
            match on_state(
                executor::DeviceNamedBy::Model(seat.model.0.raw),
                |backend| backend.encode(executable, &seat, &owned, words),
            ) {
                Ok(written) => answer(out, written),
                Err(refusal) => refusal.status(),
            }
        }) else {
            return Status::INVALID;
        };
        status
    })
}

/// The one-word encode group (ADR-0043).
///
/// Present because [`crate::plugin::capability::amd_capabilities`] sets `model_encode` beside the
/// two model flags, and the group's presence is all three.
#[must_use]
pub fn model_encode_table() -> ModelEncodeApi {
    ModelEncodeApi {
        struct_size: std::mem::size_of::<ModelEncodeApi>(),
        encode: Some(encode),
    }
}

/// The one-function step-rows group (ADR-0038).
///
/// Present because [`crate::plugin::capability::amd_capabilities`] sets `model_step_rows` beside
/// the two model flags, and the group's presence is all three.
#[must_use]
extern "C" fn verify_rows(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    runs: SliceRepr<VerifyRunRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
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
        // Checked before the effect, as `step_rows` checks it.
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(status) =
            ffi::with_out_rows(&destinations, |words| match executor::verify_rows_unlocked(
                executable, &seat, &planned, words,
            ) {
                Ok(written) => answer(out, written),
                Err(refusal) => refusal.status(),
            })
        else {
            return Status::INVALID;
        };
        status
    })
}

extern "C" fn commit_verified(
    seat: *const SeatContextRepr,
    commits: SliceRepr<CommitVerifiedRepr>,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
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
        answering(out, || {
            on_model(seat.model.0.raw, |backend| {
                backend.commit_verified(&seat, &planned)
            })
        })
    })
}

extern "C" fn attach_drafter(
    target: *const SeatContextRepr,
    drafter: *const SeatContextRepr,
) -> Status {
    core_ffi::guard(|| {
        let target = match model_in(target) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let drafter = match model_in(drafter) {
            Ok(value) => value,
            Err(status) => return status,
        };
        // **A refused attach names why on the target's device** (ABI 42 group 39): the host reads
        // the record beside the status, so an operator is told what the engine refused
        let mut backend = executor::backend();
        let device = backend.device_of_model(target.model.0.raw);
        let attached = backend.attach_drafter(&target, &drafter);
        match backend.noted(device, attached) {
            Ok(()) => Status::OK,
            Err(refusal) => refusal.status(),
        }
    })
}

extern "C" fn draft(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    last_token: u32,
    tokens: MutSliceRepr<u32>,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(status) = ffi::with_out_tokens(tokens, |into| {
            match executor::draft_unlocked(executable, &seat, last_token, into) {
                Ok(written) => answer(out, written),
                Err(refusal) => refusal.status(),
            }
        }) else {
            return Status::INVALID;
        };
        status
    })
}

/// **The speculative verify group** (ABI 20 group 22): `verify_rows`, `commit_verified` and —
/// since the DFlash drafter runs beside the mixed engine (TF-P02-021) — `attach_drafter` and
/// `draft`.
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

/// **ABI 92 `hold_drafting`**: no record moves, whatever is asked ([`executor::AmdBackend::hold_drafting`]).
extern "C" fn hold_drafting(seat: *const SeatContextRepr, held: u32, out: *mut u64) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if held > 1 {
            return Status::INVALID;
        }
        answering(out, || {
            on_model(seat.model.0.raw, |backend| backend.hold_drafting(&seat))
        })
    })
}

/// **ABI 86 `let_go_drafting`**: the host's gate let the seat's request go, so its model's drafters let it go now
/// ([`executor::AmdBackend::let_go_drafting`]).
extern "C" fn let_go_drafting(seat: *const SeatContextRepr) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        finish_unit(on_model(seat.model.0.raw, |backend| {
            backend.let_go_drafting(&seat)
        }))
    })
}

/// **ABI 84 `verify_call_rows`**: zero, the default rows a verify call takes, for a workspace the executor admits as
/// every group 22 word's ([`executor::AmdBackend::verify_call_rows`]).
/// **The rows one verify call of the seat's model takes** (ABI 84, what [`verify_call_rows`] answers): the default where
/// the word names no model, which its own admission then refuses.
fn verify_rows_most(seat: &SeatContextRepr) -> u64 {
    on_model(seat.model.0.raw, |backend| {
        Ok(backend.model_verify_rows(seat.model.0.raw))
    })
    .unwrap_or(tenta_device::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS)
}

extern "C" fn verify_call_rows(workspace: *const SeatContextRepr, out: *mut u64) -> Status {
    core_ffi::guard(|| {
        let workspace = match model_in(workspace) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if workspace.slot != 0 {
            return Status::INVALID;
        }
        answering(out, || {
            on_model(workspace.model.0.raw, |backend| {
                backend.verify_call_rows(&workspace)
            })
        })
    })
}

/// **ABI 21 group 23 `span_model`**: a load's stages, admitted whole before the executor reads
/// them.
extern "C" fn span_model(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    stages: SliceRepr<tenta_device::plugin::repr::DeviceStageRepr>,
) -> Status {
    core_ffi::guard(|| {
        let context = match model_in(context) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(stages) = core_ffi::read_slice(GroupFunction::SpanModel, stages) else {
            return Status::INVALID;
        };
        if tenta_device::plugin::repr::admit_device_span(&stages).is_err() {
            return Status::INVALID;
        }
        let mut backend = executor::backend();
        let device = backend.device_of_load(load);
        let spanned = backend.span_model(load, &context, &stages);
        finish_unit(backend.noted(device, spanned))
    })
}

/// **ABI 21 group 23 `get_stage_ledger`**: one stage's placement ledger of the seat's model.
extern "C" fn get_stage_ledger(
    seat: *const SeatContextRepr,
    stage: u32,
    out: *mut PlacementLedgerRepr,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            on_state(
                executor::DeviceNamedBy::Model(seat.model.0.raw),
                |backend| backend.get_stage_ledger(&seat, stage),
            )
        })
    })
}

/// **ABI 56 group 23 `plan_stage_working_set`**: one working set a stage of a span by layers,
/// before any load, the question admitted whole before the executor reads it and every answer
/// written into the caller's destination of one a stage. The manifest and the resident metadata it is asked beside
/// (ABI 57 and 58) are verified against their addresses, the metadata against the manifest's section too, and not read:
/// every stage is priced from the shape, `device_weight_bytes` zero (a stage holds its layers' window of the arena,
/// which the plan's layer planes cut, not the metadata's records; a Whisper model and a vision tower are never
/// spanned).
extern "C" fn plan_stage_working_set(
    device: DeviceHandle,
    shape: *const tenta_device::plugin::repr::ModelShapeRepr,
    manifest: *const ArtifactRepr,
    metadata: *const ArtifactRepr,
    seats: u64,
    positions: u64,
    plan: SliceRepr<tenta_device::plugin::repr::PrecisionRoleRepr>,
    stages: SliceRepr<tenta_device::plugin::repr::DeviceStageRepr>,
    out: MutSliceRepr<tenta_device::plugin::repr::WorkingSetRepr>,
) -> Status {
    core_ffi::guard(|| {
        let shape = match model_in(shape) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let artifact = match model_in(manifest) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let resident = match model_in(metadata) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(asked) = core_ffi::read_working_set_artifacts(
            GroupFunction::PlanStageWorkingSet,
            &artifact,
            &resident,
        ) else {
            return Status::INVALID;
        };
        if let Some((manifest, Some((metadata, address)))) = asked
            && tenta_execution_artifact::metadata_named_by(manifest, (metadata, &address)).is_err()
        {
            return Status::INVALID;
        }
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
        let mut backend = executor::backend();
        let raw = backend.open_device_raw(device);
        let answers = match backend.plan_stage_working_set(&shape, seats, positions, &plan, &stages)
        {
            Ok(Ok(answers)) => answers,
            Ok(Err(why)) => {
                backend.note_unsupported(raw, RefusalReasonRepr::UNSUPPORTED_ENCODING, &why);
                return Status::UNSUPPORTED;
            }
            Err(refusal) => {
                backend.note_refusal(raw, &refusal);
                return refusal.status();
            }
        };
        drop(backend);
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

/// The device-span group, complete (ABI 21 group 23).
#[must_use]
pub fn device_span_table() -> DeviceSpanApi {
    DeviceSpanApi {
        struct_size: std::mem::size_of::<DeviceSpanApi>(),
        span_model: Some(span_model),
        get_stage_ledger: Some(get_stage_ledger),
        // ABI 56 `stage-working-set`: a span's working set priced stage by stage
        plan_stage_working_set: Some(plan_stage_working_set),
    }
}

/// **ABI 23 group 25 `span_tensor`**: a load's ranks, admitted whole before the executor reads
/// them.
extern "C" fn span_tensor(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    ranks: SliceRepr<tenta_device::plugin::repr::TensorRankRepr>,
) -> Status {
    core_ffi::guard(|| {
        let context = match model_in(context) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(ranks) = core_ffi::with_slice_bounded(
            GroupFunction::SpanTensor,
            ranks,
            tenta_device::plugin::repr::TENSOR_SPAN_MAX_RANKS,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        if tenta_device::plugin::repr::admit_tensor_span(&ranks).is_err() {
            return Status::INVALID;
        }
        let mut backend = executor::backend();
        let device = backend.device_of_load(load);
        let spanned = backend.span_tensor(load, &context, &ranks);
        finish_unit(backend.noted(device, spanned))
    })
}

/// **ABI 23 group 25 `get_tensor_placement`**: every rank of a group's placement, written into the
/// caller's destination, and their count. A required plan entry this backend does not compute is
/// `UNSUPPORTED`; a group its engines cannot split the model over is the refusal by name. The resident metadata beside
/// the manifest (ABI 83) is held to its address and the manifest's section as the working-set words hold it, and decoded
/// for pricing alone: a routed stream's ranks are priced from the arena its plan re-lays
/// ([`crate::plugin::placement::tensor_placement`]).
#[allow(clippy::too_many_arguments)]
extern "C" fn get_tensor_placement(
    device: DeviceHandle,
    shape: *const tenta_device::plugin::repr::ModelShapeRepr,
    manifest: *const ArtifactRepr,
    metadata: *const ArtifactRepr,
    query: *const tenta_device::plugin::repr::TensorPlacementQueryRepr,
    plan: SliceRepr<tenta_device::plugin::repr::PrecisionRoleRepr>,
    out: MutSliceRepr<tenta_device::plugin::repr::TensorPlacementRepr>,
    written: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let function = GroupFunction::GetTensorPlacement;
        let shape = match model_in(shape) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let query = match model_in(query) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let artifact = match model_in(manifest) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let resident = match model_in(metadata) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(Some((bytes, named))) =
            core_ffi::read_working_set_artifacts(function, &artifact, &resident)
        else {
            return Status::INVALID;
        };
        // the resident metadata the manifest names, decoded for pricing (it grants nothing)
        let metadata = match named {
            Some((metadata, address)) => {
                if tenta_execution_artifact::metadata_named_by(bytes, (metadata, &address)).is_err()
                {
                    return Status::INVALID;
                }
                let Ok(manifest) = tenta_execution_artifact::ExecutionManifest::decode(bytes)
                else {
                    return Status::INVALID;
                };
                match tenta_execution_artifact::ResidentMetadata::decode_named(metadata, &manifest)
                {
                    Ok(metadata) => Some(crate::kernels::gemma4::muse::onto_gemma4_road(metadata)),
                    Err(_) => return Status::INVALID,
                }
            }
            None => None,
        };
        let Ok(plan) = core_ffi::with_slice_bounded(
            function,
            plan,
            tenta_device::plugin::repr::PRECISION_PLAN_MAX_ROLES,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        if bytes.is_empty()
            || (shape.admit_for(function).is_err() && shape.admit_nemochonk(function).is_err())
            || query.admit(!plan.is_empty()).is_err()
            || (!plan.is_empty()
                && tenta_device::plugin::repr::admit_precision_plan(&plan, function).is_err())
            || !ffi::can_write(written)
        {
            return Status::INVALID;
        }
        let mut backend = executor::backend();
        let raw = backend.open_device_raw(device);
        let answered = match backend.get_tensor_placement(
            device,
            &shape,
            (bytes, artifact.hash),
            metadata.as_ref(),
            &query,
            &plan,
        ) {
            Ok(Ok(answered)) => answered,
            Ok(Err(why)) => {
                eprintln!("tenta-backend-amd tensor placement refused: {why}");
                backend.note_unsupported(raw, RefusalReasonRepr::UNSUPPORTED_ENCODING, &why);
                return Status::UNSUPPORTED;
            }
            Err(refusal) => {
                eprintln!("tenta-backend-amd tensor placement refused: {refusal}");
                backend.note_refusal(raw, &refusal);
                return refusal.status();
            }
        };
        drop(backend);
        ffi::with_out_values(out, |into| {
            let Some(destination) = into.get_mut(..answered.len()) else {
                return Status::INVALID;
            };
            destination.copy_from_slice(&answered);
            answer(written, answered.len() as u64)
        })
        .unwrap_or(Status::INVALID)
    })
}

/// **ABI 23 group 25 `get_tensor_links`**: the links the seat's group measured at load, written
/// into the caller's destination, and their count.
extern "C" fn get_tensor_links(
    seat: *const SeatContextRepr,
    out: MutSliceRepr<tenta_device::plugin::repr::TensorLinkRepr>,
    written: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if !ffi::can_write(written) {
            return Status::INVALID;
        }
        let links = match on_state(
            executor::DeviceNamedBy::Model(seat.model.0.raw),
            |backend| backend.get_tensor_links(&seat),
        ) {
            Ok(links) => links,
            Err(refusal) => return refusal.status(),
        };
        ffi::with_out_values(out, |into| {
            let Some(destination) = into.get_mut(..links.len()) else {
                return Status::INVALID;
            };
            destination.copy_from_slice(&links);
            answer(written, links.len() as u64)
        })
        .unwrap_or(Status::INVALID)
    })
}

/// **ABI 24 group 26 `get_tensor_composition`**: what the seat's sealed model is composed as.
extern "C" fn get_tensor_composition(
    seat: *const SeatContextRepr,
    out: *mut tenta_device::plugin::repr::TensorCompositionRepr,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        answering(out, || {
            on_state(
                executor::DeviceNamedBy::Model(seat.model.0.raw),
                |backend| backend.get_tensor_composition(&seat),
            )
        })
    })
}

/// **ABI 25 group 27 `join_tensor_group`**: a load's member and its local ranks, admitted whole
/// before the executor reads them.
extern "C" fn join_tensor_group(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    member: *const tenta_device::plugin::repr::TensorMemberRepr,
    ranks: SliceRepr<tenta_device::plugin::repr::TensorRankRepr>,
) -> Status {
    core_ffi::guard(|| {
        let context = match model_in(context) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let member = match model_in(member) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(ranks) = core_ffi::with_slice_bounded(
            GroupFunction::JoinTensorGroup,
            ranks,
            tenta_device::plugin::repr::TENSOR_SPAN_MAX_RANKS,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        if tenta_device::plugin::repr::admit_tensor_member(&member, &ranks).is_err() {
            return Status::INVALID;
        }
        let mut backend = executor::backend();
        let device = backend.device_of_load(load);
        let joined = backend.join_tensor_group(load, &context, &member, &ranks);
        finish_unit(backend.noted(device, joined))
    })
}

/// The tensor-exchange group, complete (ABI 25 group 27).
#[must_use]
pub fn tensor_exchange_table() -> TensorExchangeApi {
    TensorExchangeApi {
        struct_size: std::mem::size_of::<TensorExchangeApi>(),
        join_tensor_group: Some(join_tensor_group),
    }
}

/// The tensor-composition group, complete (ABI 24 group 26).
#[must_use]
pub fn tensor_composition_table() -> TensorCompositionApi {
    TensorCompositionApi {
        struct_size: std::mem::size_of::<TensorCompositionApi>(),
        get_tensor_composition: Some(get_tensor_composition),
    }
}

/// The tensor-span group, complete (ABI 23 group 25).
#[must_use]
pub fn tensor_span_table() -> TensorSpanApi {
    TensorSpanApi {
        struct_size: std::mem::size_of::<TensorSpanApi>(),
        span_tensor: Some(span_tensor),
        get_tensor_placement: Some(get_tensor_placement),
        get_tensor_links: Some(get_tensor_links),
    }
}

/// **ABI 22 group 24 `get_precision_capabilities`**: the rows this backend computes, written into
/// the caller's destination, and their count.
extern "C" fn get_precision_capabilities(
    device: DeviceHandle,
    rows: MutSliceRepr<tenta_device::plugin::repr::PrecisionCapabilityRepr>,
    written: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        if !ffi::can_write(written) {
            return Status::INVALID;
        }
        let answered = match on_state(executor::DeviceNamedBy::Device(device), |backend| {
            backend.get_precision_capabilities(device)
        }) {
            Ok(answered) => answered,
            Err(refusal) => return refusal.status(),
        };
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

/// **ABI 22 group 24 `plan_working_set_bytes`**: a shape's working set under a plan; a required
/// entry this backend does not compute is `UNSUPPORTED` (ADR-0050). The manifest and the resident metadata it is asked
/// beside (ABI 57 and 58) are verified against their addresses, the metadata against the manifest's section too; the
/// metadata, decoded for pricing alone (`ResidentMetadata::decode_named`, a refusal `INVALID`), names the weights this
/// backend uploads (`device_weight_bytes`) and a Whisper model's or a vision tower's geometry
/// ([`executor::AmdBackend::plan_working_set_bytes`]). Without the metadata the answer is the shape's,
/// `device_weight_bytes` zero (the manifest's arena).
extern "C" fn plan_working_set_bytes(
    device: DeviceHandle,
    shape: *const tenta_device::plugin::repr::ModelShapeRepr,
    manifest: *const ArtifactRepr,
    metadata: *const ArtifactRepr,
    seats: u64,
    positions: u64,
    plan: SliceRepr<tenta_device::plugin::repr::PrecisionRoleRepr>,
    out: *mut tenta_device::plugin::repr::WorkingSetRepr,
) -> Status {
    core_ffi::guard(|| {
        let shape = match model_in(shape) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let artifact = match model_in(manifest) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let resident = match model_in(metadata) {
            Ok(value) => value,
            Err(status) => return status,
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
        let named = asked
            .as_ref()
            .map(|(manifest, _)| (*manifest, artifact.hash));
        // the resident metadata the manifest names, decoded for pricing (it grants nothing)
        let metadata = match asked {
            Some((manifest, Some((metadata, _)))) => {
                let Ok(manifest) = tenta_execution_artifact::ExecutionManifest::decode(manifest)
                else {
                    return Status::INVALID;
                };
                match tenta_execution_artifact::ResidentMetadata::decode_named(metadata, &manifest)
                {
                    Ok(metadata) => Some(crate::kernels::gemma4::muse::onto_gemma4_road(metadata)),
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
        {
            return Status::INVALID;
        }
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let mut backend = executor::backend();
        let raw = backend.open_device_raw(device);
        let priced = if shape
            .admit_nemochonk(GroupFunction::PlanWorkingSetBytes)
            .is_ok()
        {
            backend.nano_working_set(device, named, (seats, positions), &plan)
        } else {
            backend.plan_working_set_bytes(
                device,
                &shape,
                metadata.as_ref(),
                seats,
                positions,
                &plan,
            )
        };
        match priced {
            Ok(Ok(value)) => answer(out, value),
            Ok(Err(why)) => {
                backend.note_unsupported(raw, RefusalReasonRepr::UNSUPPORTED_ENCODING, &why);
                Status::UNSUPPORTED
            }
            Err(refusal) => {
                backend.note_refusal(raw, &refusal);
                refusal.status()
            }
        }
    })
}

/// **ABI 22 group 24 `set_precision_plan`**: a load's plan, admitted whole before the executor
/// reads it, and the answer written into the caller's destination of the plan's length. A required
/// entry this backend does not compute is `UNSUPPORTED`, with nothing changed (ADR-0050). The arena
/// the answer carries (ABI 69) is zero: the plan reaches a decoder's load alone (a graph load is no
/// load of the executor's and is refused), and a decoder's load has no graph arena.
extern "C" fn set_precision_plan(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    plan: SliceRepr<tenta_device::plugin::repr::PrecisionRoleRepr>,
    answer_to: MutSliceRepr<tenta_device::plugin::repr::PrecisionRoleRepr>,
    arena_out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        if !ffi::can_write(arena_out) {
            return Status::INVALID;
        }
        let context = match model_in(context) {
            Ok(value) => value,
            Err(status) => return status,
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
        // **The destination is checked before the plan is taken** (review L2): a pointer the
        // answer could not be written through refuses the call with nothing stored.
        if ffi::with_out_values(answer_to, |_| ()).is_none() {
            return Status::INVALID;
        }
        let mut backend = executor::backend();
        let device = backend.device_of_load(load);
        let answered = match backend.set_precision_plan(load, &context, &plan) {
            Ok(Ok(answered)) => answered,
            Ok(Err(why)) => {
                eprintln!("tenta-backend-amd precision plan refused: {why}");
                backend.note_unsupported(device, RefusalReasonRepr::UNSUPPORTED_ENCODING, &why);
                return Status::UNSUPPORTED;
            }
            Err(refusal) => {
                backend.note_refusal(device, &refusal);
                return refusal.status();
            }
        };
        drop(backend);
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

/// **ABI 22 group 24 `get_precision_plan`**: the effective plan of the seat's model, written into
/// the caller's destination, and its count.
extern "C" fn get_precision_plan(
    seat: *const SeatContextRepr,
    out: MutSliceRepr<tenta_device::plugin::repr::PrecisionRoleRepr>,
    written: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if !ffi::can_write(written) {
            return Status::INVALID;
        }
        let effective = match on_state(
            executor::DeviceNamedBy::Model(seat.model.0.raw),
            |backend| backend.get_precision_plan(&seat),
        ) {
            Ok(effective) => effective,
            Err(refusal) => return refusal.status(),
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

/// The compute-precision group, complete (ABI 22 group 24, ADR-0050).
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

pub fn model_step_rows_table() -> ModelStepRowsApi {
    ModelStepRowsApi {
        struct_size: std::mem::size_of::<ModelStepRowsApi>(),
        step_rows: Some(step_rows),
    }
}

/// The serving-support group, complete (ADR-0037).
///
/// Present because [`crate::plugin::capability::amd_capabilities`] sets `serving_support` beside
/// the two model flags, and the group's presence is all three. Descriptive or configuration only:
/// the budget is the one the direct path sets at composition, the ledger is the placement line's
/// figures, and the occupancy is the engine's own step time.
#[must_use]
pub fn serving_support_table() -> ServingSupportApi {
    ServingSupportApi {
        struct_size: std::mem::size_of::<ServingSupportApi>(),
        set_prefix_store_budget: Some(set_prefix_store_budget),
        get_placement_ledger: Some(get_placement_ledger),
        last_step_occupancy: Some(last_step_occupancy),
    }
}

/// The model execution state group, complete (ADR-0034 Stage 2).
///
/// Present because [`crate::plugin::capability::amd_capabilities`] sets `model_execution_state`
/// beside `model_artifact_load`, and the group's presence condition is the pair — a backend cannot
/// own a seat in a workspace it cannot load a model into.
///
/// **It is a transport for live state, not an authority.** `SeatContextRepr` carries a security
/// envelope and a device incarnation and no linear admission, exactly as the load group does.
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

// ---- ABI 31 group 32: the speech window (ADR-0060, TF-P02-129) ---------------------------------

/// The window a `FeatureWindowRepr` names, as the model's encoder admits it.
fn image_window(
    window: &tenta_device::plugin::repr::FeatureWindowRepr,
) -> crate::kernels::vision_model::ImageWindow {
    crate::kernels::vision_model::ImageWindow {
        flags: window.flags & ((1 << tenta_device::plugin::repr::FEATURE_WINDOW_CUT_SHIFT) - 1),
        cut_ms: window.cut_ms(),
        bins: window.bins,
        frames: window.frames,
        grid_width: window.grid_width,
        grid_height: window.grid_height,
    }
}

/// **`encode_features`** (function 480): one window through the model's encoder into the seat's
/// region — log-mel frames into a Whisper model's cross region, image patches appended to a vision
/// tower's rows (ABI 37, ADR-0065); the positions (rows) this call wrote.
extern "C" fn encode_features(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    window: *const tenta_device::plugin::repr::FeatureWindowRepr,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        let (seat, window) = match (model_in(seat), model_in(window)) {
            (Ok(seat), Ok(window)) => (seat, window),
            _ => return Status::INVALID,
        };
        // Which kind of window the model takes is the model's to answer (ABI 37): a Whisper model
        // refuses an image window and a vision tower a mel window, both by name.
        if window.admit().is_err() || !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Ok(values) = core_ffi::read_slice(GroupFunction::EncodeFeatures, window.frames_data)
        else {
            return Status::INVALID;
        };
        match executor::encode_features_unlocked(executable, &seat, &image_window(&window), &values)
        {
            Ok(written) => answer(out, written),
            Err(refusal) => refusal.status(),
        }
    })
}

/// **`get_cross_region`** (function 481): the region a seat of the seat's model holds.
extern "C" fn get_cross_region(
    seat: *const SeatContextRepr,
    out: *mut tenta_device::plugin::repr::CrossRegionRepr,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        match on_state(
            executor::DeviceNamedBy::Model(seat.model.0.raw),
            |backend| backend.get_cross_region(&seat),
        ) {
            Ok(region) => answer(out, region),
            Err(refusal) => refusal.status(),
        }
    })
}

/// **`drop_cross`** (function 482): the seat's cross region released.
extern "C" fn drop_cross(seat: *const SeatContextRepr) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        match on_state(
            executor::DeviceNamedBy::Model(seat.model.0.raw),
            |backend| backend.drop_cross(&seat),
        ) {
            Ok(()) => Status::OK,
            Err(refusal) => refusal.status(),
        }
    })
}

/// The speech-window group, complete (ABI 31): the three words of ADR-0060's amendment, and the
/// decoder's cross-attention in the ordinary step word on a Whisper model's seat.
#[must_use]
pub fn speech_window_table() -> tenta_device::plugin::api::SpeechWindowApi {
    tenta_device::plugin::api::SpeechWindowApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::SpeechWindowApi>(),
        encode_features: Some(encode_features),
        get_cross_region: Some(get_cross_region),
        drop_cross: Some(drop_cross),
    }
}

// ---- ABI 38 group 36: a vision tower lent to a text model (ADR-0065 Amendment A) ---------------

/// **`attach_tower`** (function 520): slot `s` of the text model the first context names takes the
/// image rows `encode_features` left in slot `s` of the tower model the second names; a null tower
/// model detaches. Every refusal is `INVALID` by name, with no effect ([`executor::AmdBackend::attach_tower`]).
extern "C" fn attach_tower(text: *const SeatContextRepr, tower: *const SeatContextRepr) -> Status {
    core_ffi::guard(|| {
        let text = match model_in(text) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let tower = match model_in(tower) {
            Ok(value) => value,
            Err(status) => return status,
        };
        match on_state(
            executor::DeviceNamedBy::Model(text.model.0.raw),
            |backend| backend.attach_tower(&text, &tower),
        ) {
            Ok(()) => Status::OK,
            Err(refusal) => refusal.status(),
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

// ABI 36 group 35 (ADR-0064): asynchronous steps. The tickets and the steps in flight are the
// executor's ([`executor::enqueue_step_rows_async`], [`super::async_step`]); these are the C words.

/// `enqueue_step_rows` (function 510): the steps copied, admitted as `step_rows` admits them, and
/// the pass left on the card where the model's engine can leave it.
extern "C" fn enqueue_step_rows(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<BatchedStepRepr>,
    ticket: u64,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(steps) = core_ffi::read_slice(GroupFunction::EnqueueStepRows, steps) else {
            return Status::INVALID;
        };
        if steps.is_empty() {
            return Status::INVALID;
        }
        match executor::enqueue_step_rows_async(executable, &seat, &steps, ticket) {
            Ok(()) => Status::OK,
            Err(refusal) => refusal.status(),
        }
    })
}

/// `enqueue_encode_features` (function 511): synchronous at enqueue (see
/// [`executor::enqueue_encode_features_async`]).
extern "C" fn enqueue_encode_features(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    window: *const tenta_device::plugin::repr::FeatureWindowRepr,
    ticket: u64,
) -> Status {
    core_ffi::guard(|| {
        let (seat, window) = match (model_in(seat), model_in(window)) {
            (Ok(seat), Ok(window)) => (seat, window),
            _ => return Status::INVALID,
        };
        // Which kind of window the model takes is the model's to answer (ABI 37); a queued one carries no cut budget
        // (ABI 91).
        if window.admit().is_err() || window.cut_ms() != 0 {
            return Status::INVALID;
        }
        let Ok(values) = core_ffi::read_slice(GroupFunction::EncodeFeatures, window.frames_data)
        else {
            return Status::INVALID;
        };
        match executor::enqueue_encode_features_async(
            executable,
            &seat,
            &image_window(&window),
            &values,
            ticket,
        ) {
            Ok(()) => Status::OK,
            Err(refusal) => refusal.status(),
        }
    })
}

/// `poll_step` (function 512): never waits and never retires the ticket.
extern "C" fn poll_step(
    executable: ExecutableHandle,
    ticket: u64,
    out: *mut tenta_device::plugin::repr::StepStateRepr,
) -> Status {
    use crate::plugin::async_step::StepPoll;
    use tenta_device::plugin::repr::StepStateRepr;
    core_ffi::guard(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let state = match executor::poll_step_async(executable, ticket) {
            Err(status) => return status,
            Ok(StepPoll::Pending) => StepStateRepr::pending(),
            Ok(StepPoll::Done) => StepStateRepr::done(),
            Ok(StepPoll::Failed(status)) => StepStateRepr::failed(status.0),
        };
        if ffi::write_out(out, state) {
            Status::OK
        } else {
            Status::INVALID
        }
    })
}

/// `collect_step` (function 513): waits for the ticket, writes the rows and presence bytes of
/// `step_rows` (or an encode's cross positions, with no destinations), then retires it. A
/// destination of the wrong shape is refused and leaves the ticket live.
extern "C" fn collect_step(
    executable: ExecutableHandle,
    ticket: u64,
    rows: SliceRepr<MutSliceRepr<f32>>,
    presence: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Ok(destinations) = core_ffi::read_slice(GroupFunction::CollectStep, rows) else {
            return Status::INVALID;
        };
        let collected = if destinations.is_empty() && presence.len == 0 {
            executor::collect_step_async(executable, ticket, &mut [], &mut [])
        } else {
            let Some(Some(collected)) = ffi::with_out_rows(&destinations, |words| {
                ffi::with_out_slice(presence, |marks| {
                    executor::collect_step_async(executable, ticket, words, marks)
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

// ABI 44 group 41 (ADR-0013 amendments of 2026-11-06): chained greedy rounds. The tickets and the
// rounds in flight are the executor's ([`executor::enqueue_chained_async`],
// [`tenta_pool_runtime::ChainedRounds`]); these are the C words.

/// `enqueue_step_greedy` (function 570): the steps copied and admitted, and the round queued on the
/// card behind the one in flight where the model's engine chains; `BUSY` with no effect where it
/// cannot now.
extern "C" fn enqueue_step_greedy(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<tenta_device::plugin::repr::ChainedStepRepr>,
    ticket: u64,
) -> Status {
    core_ffi::guard(|| {
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(steps) = core_ffi::read_slice(GroupFunction::EnqueueStepGreedy, steps) else {
            return Status::INVALID;
        };
        if steps.is_empty() {
            return Status::INVALID;
        }
        let draws = vec![None; steps.len()];
        match executor::enqueue_chained_async(
            executable,
            &seat,
            &steps,
            &draws,
            ticket,
            GroupFunction::EnqueueStepGreedy,
        ) {
            Ok(()) => Status::OK,
            Err(refusal) => refusal.status(),
        }
    })
}

/// `collect_step_greedy` (function 571): waits for the oldest round, writes one pick a step, then
/// retires the ticket. A destination of the wrong length is refused and leaves the ticket live.
extern "C" fn collect_step_greedy(
    executable: ExecutableHandle,
    ticket: u64,
    answers: MutSliceRepr<tenta_device::plugin::repr::GreedyPickRepr>,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(collected) = ffi::with_out_values(answers, |records| {
            executor::collect_chained_async(
                executable,
                ticket,
                tenta_pool_runtime::ChainedWord::Greedy,
                records,
                &mut [],
            )
        }) else {
            return Status::INVALID;
        };
        match collected {
            Ok(delivered) => answer(out, delivered),
            Err(status) => status,
        }
    })
}

/// The group's two words.
#[must_use]
pub fn chained_greedy_table() -> tenta_device::plugin::api::ChainedGreedyApi {
    tenta_device::plugin::api::ChainedGreedyApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::ChainedGreedyApi>(),
        enqueue_step_greedy: Some(enqueue_step_greedy),
        collect_step_greedy: Some(collect_step_greedy),
        enqueue_step_picks: Some(enqueue_step_picks),
        collect_step_picks: Some(collect_step_picks),
    }
}

/// `enqueue_step_picks` (function 572, ABI 70): `enqueue_step_greedy` with a kind and a parameter
/// record a step, admitted by the hosts' own `admit_enqueue_step_picks_request`; a step of kind `2`
/// answers its sampled pick under its parameters. A model that chains no sampled pick answers a
/// round with one `BUSY` with no effect.
extern "C" fn enqueue_step_picks(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<tenta_device::plugin::repr::ChainedStepRepr>,
    kinds: SliceRepr<u8>,
    params: SliceRepr<SamplingParams>,
    ticket: u64,
) -> Status {
    core_ffi::guard(|| {
        let function = GroupFunction::EnqueueStepPicks;
        let seat = match model_in(seat) {
            Ok(value) => value,
            Err(status) => return status,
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
        if tenta_device::plugin::hosting::admit_enqueue_step_picks_request(
            &steps, &kinds, &params, true, function,
        )
        .is_err()
        {
            return Status::INVALID;
        }
        let draws: Vec<Option<SamplingParams>> = kinds
            .iter()
            .zip(&params)
            .map(|(kind, params)| {
                (*kind == tenta_device::plugin::repr::SAMPLED_KIND_SAMPLED).then_some(*params)
            })
            .collect();
        match executor::enqueue_chained_async(executable, &seat, &steps, &draws, ticket, function) {
            Ok(()) => Status::OK,
            Err(refusal) => refusal.status(),
        }
    })
}

/// `collect_step_picks` (function 573, ABI 70): waits for the oldest round, writes one record a
/// step into the destination of its kind, then retires the ticket. Destinations of the wrong
/// lengths are refused and leave the ticket live.
extern "C" fn collect_step_picks(
    executable: ExecutableHandle,
    ticket: u64,
    greedy: MutSliceRepr<GreedyPick>,
    sampled: MutSliceRepr<SampledPick>,
    out: *mut u64,
) -> Status {
    core_ffi::guard(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let collected = with_out_picks(greedy, |records| {
            with_out_sampled(sampled, |drawn| {
                executor::collect_chained_async(
                    executable,
                    ticket,
                    tenta_pool_runtime::ChainedWord::Picks,
                    records,
                    drawn,
                )
            })
        });
        match collected {
            Some(Some(Ok(delivered))) => answer(out, delivered),
            Some(Some(Err(status))) => status,
            _ => Status::INVALID,
        }
    })
}

// ---- ABI 42 group 39: why a device refused -------------------------------------------------------

/// **`get_refusal_reason`**: the record of the last load, open or execution the device refused
/// (`NONE` when it refused nothing since it opened). A read: nothing changes and no event is minted.
extern "C" fn get_refusal_reason(device: DeviceHandle, out: *mut RefusalReasonRepr) -> Status {
    core_ffi::guard(|| answering(out, || executor::backend().refusal_reason(device)))
}

/// The refusal-reason group (ABI 42, group 39).
#[must_use]
pub fn refusal_reason_table() -> tenta_device::plugin::api::RefusalReasonApi {
    tenta_device::plugin::api::RefusalReasonApi {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::RefusalReasonApi>(),
        get_refusal_reason: Some(get_refusal_reason),
    }
}

/// Everything this plugin offers.
#[must_use]
pub fn tables() -> PluginTables {
    PluginTables {
        memory: OptionalApiTable::present(memory_table()),
        queues_events: OptionalApiTable::present(queues_table()),
        executable: OptionalApiTable::present(executable_table()),
        model_artifact_load: OptionalApiTable::present(model_table()),
        opened_device_identity: OptionalApiTable::present(opened_device_identity_table()),
        model_execution_state: OptionalApiTable::present(model_execution_state_table()),
        serving_support: OptionalApiTable::present(serving_support_table()),
        model_step_rows: OptionalApiTable::present(model_step_rows_table()),
        model_encode: OptionalApiTable::present(model_encode_table()),
        tensor_graph: OptionalApiTable::present(tensor_graph_table()),
        placement_capabilities: OptionalApiTable::present(placement_capabilities_table()),
        weight_streaming: OptionalApiTable::present(weight_streaming_table()),
        speculative_verify: OptionalApiTable::present(speculative_verify_table()),
        // ABI 21 group 23: one model split by layer range across several cards.
        device_span: OptionalApiTable::present(device_span_table()),
        compute_precision: OptionalApiTable::present(compute_precision_table()),
        tensor_span: OptionalApiTable::present(tensor_span_table()),
        tensor_composition: OptionalApiTable::present(tensor_composition_table()),
        tensor_exchange: OptionalApiTable::present(tensor_exchange_table()),
        cache_sharing: OptionalApiTable::present(cache_sharing_table()),
        recurrent_snapshots: OptionalApiTable::present(recurrent_snapshots_table()),
        seat_lifecycle: OptionalApiTable::present(seat_lifecycle_table()),
        prefix_transfer: OptionalApiTable::present(prefix_transfer_table()),
        batched_prefill: OptionalApiTable::present(batched_prefill_table()),
        // ABI 72 group 48: one seat's prompt chunks in one word (a lone prompt, no decode waiting).
        prompt_chunk_run: OptionalApiTable::present(prompt_chunk_run_table()),
        // ABI 78 group 50: a routed-stream model's n-gram rows of the next steps.
        step_side_rows: OptionalApiTable::present(step_side_rows_table()),
        // ABI 31 group 32 (ADR-0060, TF-P02-129): the Whisper encoder's product kept in the seat.
        speech_window: OptionalApiTable::present(speech_window_table()),
        // ABI 32/33 group 33 (ADR-0063): a greedy step, chunk or verify run answers its pick.
        greedy_rows: OptionalApiTable::present(greedy_rows_table()),
        // ABI 45 group 42: a step or verify run of a seat that draws answers its sampled pick.
        sampled_rows: OptionalApiTable::present(sampled_rows_table()),
        // ABI 35 group 34 (TF-P02-082): a Piper voice speaks phoneme ids.
        speech_synthesis: OptionalApiTable::present(crate::plugin::voice::speech_synthesis_table()),
        // ABI 36 group 35 (ADR-0064): tickets for the batched step and the encoder.
        async_step: OptionalApiTable::present(async_step_table()),
        // ABI 44 group 41: a greedy round queued behind the previous one on a one-card mixed model,
        // its tokens read from that round's picks on the card.
        chained_greedy: OptionalApiTable::present(chained_greedy_table()),
        // ABI 38 group 36 (ADR-0065 Amendment A): a vision tower lent to a Qwen 3.5-family text
        // model, slot for slot.
        tower_attachment: OptionalApiTable::present(tower_attachment_table()),
        // ABI 39 group 37: several loads of one graph file read one weights span.
        shared_graph_weights: OptionalApiTable::present(shared_graph_weights_table()),
        // ABI 42 group 39: why the last load, placement question or step a device refused was
        // refused (`plugin::reason`).
        refusal_reason: OptionalApiTable::present(refusal_reason_table()),
        // ABI 49 group 43: a hybrid seat's context moved out and back in windows.
        seat_image: OptionalApiTable::present(seat_image_table()),
        // ABI 54 group 44: prefix and seat images moved by each card's copy engine straight
        // between the cards and registered host regions, enqueued and collected.
        prefix_transfer_async: OptionalApiTable::present(prefix_transfer_async_table()),
        // ABI 76 group 49: the host's move pool lent from driver-owned memory, out of the kernel's
        // reclaim (a registered region swapped out had KFD evict every queue of the process).
        region_lending: OptionalApiTable::present(region_lending_table()),
        // ABI 66 group 46: the directory a load makes its own unnamed disk files in (the
        // key/value disk tier's, plan role 21).
        disk_directory: OptionalApiTable::present(disk_directory_table()),
        // ABI 87/88 group 51 (ADR-0071): a sealed VoxCPM2 speaks a patch a row.
        speech_patches: OptionalApiTable::present(
            crate::plugin::speech_patches::speech_patches_table(),
        ),
        ..PluginTables::minimal(core_table(), telemetry_table())
    }
}
