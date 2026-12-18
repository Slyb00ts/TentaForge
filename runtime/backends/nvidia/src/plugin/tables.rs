// ======================================================================// File: tables.rs
// Description: The `extern "C"` surface of the NVIDIA plugin: core, telemetry/health, memory,
//              queues/events and the opened device identity. Each function is a guard, a pointer
//              check and a call into the executor; nothing here decides anything.
// Example: let tables = tables::tables();
// ======================================================================
//! Three rules shape every function here:
//!
//! - **a panic does not cross.** Every body runs inside [`tenta_device::plugin::ffi::guard`].
//! - **a pointer is checked before it is read.** `plugin::ffi` is the only place that dereferences
//!   one, and a pointer it will not read is `Status::INVALID`.
//! - **an answer that cannot be delivered is refused before the work.** [`answering`] checks the
//!   out-parameter before the executor runs, so an effect is never published with no answer.
//!
//! `device_metrics` and `utilization` are null: chapter 34 lets a present telemetry group leave
//! them empty, and this backend publishes neither rather than a fabricated number.

use crate::plugin::capability;
use crate::plugin::error::NvidiaRefusal;
use crate::plugin::executor;
use crate::plugin::ffi;
use crate::plugin::model_tables;
use tenta_device::plugin::api::{
    BackendApi, BackendCreateInfo, CapabilityBlobRepr, CoreCompletionCallback, DeviceEntryRepr,
    DeviceListRepr, HealthRepr, MemoryApi, OpenedDeviceIdentityApi, OpenedDeviceIdentityReport,
    OptionalApiTable, PlacementCapabilitiesApi, PluginTables, QueuesEventsApi, TelemetryHealthApi,
    WrongAnswerDeclarationRepr,
};
use tenta_device::plugin::ffi as core_ffi;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::lifecycle::LifecyclePhase;
use tenta_device::plugin::repr::{
    BackendHandle, BackendSubmitIdentity, CacheEncodingRowRepr, DeviceHandle, EventHandle,
    KvBlockBytesRepr, ModelShapeRepr, MutSliceRepr, PlacementCapabilitiesRepr, QueueHandle,
    SecurityEnvelope, SliceRepr, WorkingSetRepr,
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

fn finish<T>(out: *mut T, result: Result<T, NvidiaRefusal>) -> Status {
    match result {
        Ok(value) => answer(out, value),
        Err(refusal) => refusal.cross(),
    }
}

/// Runs `body` only when its answer can be delivered.
fn answering<T>(out: *mut T, body: impl FnOnce() -> Result<T, NvidiaRefusal>) -> Status {
    if !ffi::can_write(out) {
        return Status::INVALID;
    }
    finish(out, body())
}

fn finish_unit(result: Result<(), NvidiaRefusal>) -> Status {
    match result {
        Ok(()) => Status::OK,
        Err(refusal) => refusal.cross(),
    }
}

// ---- core ---------------------------------------------------------------------------------------

extern "C" fn create(info: *const BackendCreateInfo, out: *mut BackendHandle) -> Status {
    crate::plugin::reason::word(|| {
        let Some(info) = ffi::read_in(info) else {
            return Status::INVALID;
        };
        answering(out, || executor::backend().create(&info))
    })
}

extern "C" fn destroy(backend: BackendHandle) -> Status {
    crate::plugin::reason::word(|| finish_unit(executor::backend().destroy(backend)))
}

extern "C" fn probe(backend: BackendHandle, out: *mut DeviceListRepr) -> Status {
    crate::plugin::reason::word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let mut state = executor::backend();
        match state.probe(backend) {
            // The descriptor is over a buffer this plugin owns and never resizes, so it stays
            // valid until `free_device_list`.
            Ok(devices) => answer(
                out,
                DeviceListRepr {
                    devices: SliceRepr::of(devices),
                },
            ),
            Err(refusal) => refusal.cross(),
        }
    })
}

extern "C" fn free_device_list(backend: BackendHandle, _list: DeviceListRepr) -> Status {
    crate::plugin::reason::word(|| finish_unit(executor::backend().free_device_list(backend)))
}

extern "C" fn get_descriptor(device: DeviceHandle, out: *mut DeviceEntryRepr) -> Status {
    crate::plugin::reason::word(|| answering(out, || executor::backend().descriptor(device)))
}

extern "C" fn get_capabilities(device: DeviceHandle, out: *mut CapabilityBlobRepr) -> Status {
    crate::plugin::reason::word(|| {
        // The registered declaration, computed from what this backend does, not a second copy.
        let predicates = capability::declared_predicates().bits();
        let scopes = capability::nvidia_scopes().flags().bits();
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
    crate::plugin::reason::word(|| {
        let Some(security) = ffi::read_in(security) else {
            return Status::INVALID;
        };
        answering(out, || {
            executor::backend().open_device(backend, physical, security)
        })
    })
}

extern "C" fn close_device(device: DeviceHandle) -> Status {
    crate::plugin::reason::word(|| finish_unit(executor::backend().close_device(device)))
}

/// The phase crosses as a `u32`; a number this build does not define is `INVALID`.
extern "C" fn set_lifecycle_phase(backend: BackendHandle, phase: u32) -> Status {
    crate::plugin::reason::word(|| {
        let Some(phase) = LifecyclePhase::from_repr(phase) else {
            return Status::INVALID;
        };
        finish_unit(executor::backend().set_lifecycle_phase(backend, phase))
    })
}

// ---- telemetry and health -----------------------------------------------------------------------

extern "C" fn health(device: DeviceHandle, out: *mut HealthRepr) -> Status {
    crate::plugin::reason::word(|| answering(out, || executor::backend().health(device)))
}

/// Says what this backend was told to do to its own answers: nothing, and it says so.
extern "C" fn wrong_answer_probes(
    device: DeviceHandle,
    names: MutSliceRepr<u8>,
    out: *mut WrongAnswerDeclarationRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let (declared, probes) = match executor::backend().wrong_answer_declaration(device) {
            Ok(found) => found,
            Err(refusal) => return refusal.cross(),
        };
        let text = probes.join(",");
        let bytes = text.as_bytes();
        let fits = bytes.len() <= names.len;
        if fits
            && !bytes.is_empty()
            && ffi::with_out_slice(names, |into| into[..bytes.len()].copy_from_slice(bytes))
                .is_none()
        {
            return Status::INVALID;
        }
        answer(
            out,
            WrongAnswerDeclarationRepr {
                struct_size: std::mem::size_of::<WrongAnswerDeclarationRepr>(),
                declared: u32::from(declared),
                probe_count: probes.len() as u32,
                name_bytes: if fits { bytes.len() } else { 0 },
                required_name_bytes: bytes.len(),
            },
        )
    })
}

extern "C" fn subscribe_events(
    device: DeviceHandle,
    _callback: extern "C" fn(u32, u64) -> Status,
    _context: u64,
) -> Status {
    crate::plugin::reason::word(|| finish_unit(executor::backend().subscribe_events(device)))
}

// ---- memory -------------------------------------------------------------------------------------

extern "C" fn alloc(device: DeviceHandle, bytes: u64, out: *mut u64) -> Status {
    crate::plugin::reason::word(|| answering(out, || executor::backend().alloc(device, bytes)))
}

extern "C" fn free(device: DeviceHandle, allocation: u64) -> Status {
    crate::plugin::reason::word(|| finish_unit(executor::backend().free(device, allocation)))
}

extern "C" fn copy(
    device: DeviceHandle,
    from: u64,
    to: u64,
    bytes: u64,
    out: *mut EventHandle,
) -> Status {
    crate::plugin::reason::word(|| {
        answering(out, || executor::backend().copy(device, from, to, bytes))
    })
}

extern "C" fn residency(
    device: DeviceHandle,
    allocation: u64,
    _mode: u32,
    out: *mut EventHandle,
) -> Status {
    crate::plugin::reason::word(|| {
        answering(out, || executor::backend().residency(device, allocation))
    })
}

extern "C" fn import_external_memory(device: DeviceHandle, external: u64, out: *mut u64) -> Status {
    crate::plugin::reason::word(|| {
        answering(out, || {
            executor::backend().import_external_memory(device, external)
        })
    })
}

/// Copies host bytes into a device allocation. The slice is read inside the call and copied.
extern "C" fn copy_from_host(
    device: DeviceHandle,
    allocation: u64,
    offset: u64,
    source: SliceRepr<u8>,
    out: *mut EventHandle,
) -> Status {
    crate::plugin::reason::word(|| {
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
    crate::plugin::reason::word(|| {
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

extern "C" fn create_queue(device: DeviceHandle, kind: u32, out: *mut QueueHandle) -> Status {
    crate::plugin::reason::word(|| {
        answering(out, || executor::backend().create_queue(device, kind))
    })
}

extern "C" fn destroy_queue(queue: QueueHandle) -> Status {
    crate::plugin::reason::word(|| finish_unit(executor::backend().destroy_queue(queue)))
}

extern "C" fn submit(
    queue: QueueHandle,
    identity: *const BackendSubmitIdentity,
    out: *mut EventHandle,
) -> Status {
    crate::plugin::reason::word(|| {
        if !ffi::can_write(out) {
            return Status::INVALID;
        }
        let Some(value) = ffi::read_in(identity) else {
            return Status::INVALID;
        };
        // A submission whose lease descriptor cannot be read is refused rather than run without
        // the leases it claimed to hold.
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

/// Calls the core's callback outside this plugin's lock and records what it answered.
fn deliver(pending: Option<(CoreCompletionCallback, u32)>, identity: *const BackendSubmitIdentity) {
    if let Some((callback, context)) = pending {
        let answered = callback(identity, context);
        executor::backend().record_callback_status(answered);
    }
}

extern "C" fn query_event(event: EventHandle, out: *mut u32) -> Status {
    crate::plugin::reason::word(|| answering(out, || executor::backend().query_event(event)))
}

extern "C" fn wait_event(event: EventHandle, _timeout: u64) -> Status {
    crate::plugin::reason::word(|| finish_unit(executor::backend().wait_event(event)))
}

extern "C" fn cancel_event(event: EventHandle) -> Status {
    crate::plugin::reason::word(|| finish_unit(executor::backend().cancel_event(event)))
}

extern "C" fn register_callback(
    device: DeviceHandle,
    callback: CoreCompletionCallback,
    context: u64,
) -> Status {
    crate::plugin::reason::word(|| {
        finish_unit(executor::backend().register_callback(device, callback, context))
    })
}

extern "C" fn unregister_callback(device: DeviceHandle, _context: u64) -> Status {
    crate::plugin::reason::word(|| finish_unit(executor::backend().unregister_callback_of(device)))
}

// ---- opened device identity (ADR-0031, group 14) ------------------------------------------------

extern "C" fn get_opened_device_identity(
    device: DeviceHandle,
    out: *mut OpenedDeviceIdentityReport,
) -> Status {
    crate::plugin::reason::word(|| {
        answering(out, || executor::backend().opened_device_identity(device))
    })
}

// ---- placement capabilities (ADR-0039, group 18) -------------------------------------------------

extern "C" fn get_placement_capabilities(
    device: DeviceHandle,
    out: *mut PlacementCapabilitiesRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        answering(out, || executor::backend().placement_capabilities(device))
    })
}

extern "C" fn get_cache_encodings(device: DeviceHandle, out: *mut CacheEncodingRowRepr) -> Status {
    crate::plugin::reason::word(|| answering(out, || executor::backend().cache_encodings(device)))
}

extern "C" fn get_kv_block_bytes(
    device: DeviceHandle,
    shape: *const ModelShapeRepr,
    key_encoding: u32,
    value_encoding: u32,
    out: *mut KvBlockBytesRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Some(shape) = ffi::read_in(shape) else {
            return Status::INVALID;
        };
        answering(out, || {
            executor::backend().kv_block_bytes(device, &shape, key_encoding, value_encoding)
        })
    })
}

extern "C" fn working_set_bytes(
    device: DeviceHandle,
    shape: *const ModelShapeRepr,
    seats: u64,
    positions: u64,
    chunk_tokens: u64,
    out: *mut WorkingSetRepr,
) -> Status {
    crate::plugin::reason::word(|| {
        let Some(shape) = ffi::read_in(shape) else {
            return Status::INVALID;
        };
        answering(out, || {
            executor::backend().working_set_bytes(device, &shape, seats, positions, chunk_tokens)
        })
    })
}

// ---- the tables ---------------------------------------------------------------------------------

fn core_table() -> BackendApi {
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

fn telemetry_table() -> TelemetryHealthApi {
    TelemetryHealthApi {
        struct_size: std::mem::size_of::<TelemetryHealthApi>(),
        device_metrics: None,
        utilization: None,
        health: Some(health),
        subscribe_events: Some(subscribe_events),
        wrong_answer_probes: Some(wrong_answer_probes),
    }
}

fn memory_table() -> MemoryApi {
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

fn queues_table() -> QueuesEventsApi {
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

fn opened_device_identity_table() -> OpenedDeviceIdentityApi {
    OpenedDeviceIdentityApi {
        struct_size: std::mem::size_of::<OpenedDeviceIdentityApi>(),
        get_opened_device_identity: Some(get_opened_device_identity),
    }
}

fn placement_table() -> PlacementCapabilitiesApi {
    PlacementCapabilitiesApi {
        struct_size: std::mem::size_of::<PlacementCapabilitiesApi>(),
        get_placement_capabilities: Some(get_placement_capabilities),
        get_kv_block_bytes: Some(get_kv_block_bytes),
        working_set_bytes: Some(working_set_bytes),
        get_cache_encodings: Some(get_cache_encodings),
    }
}

/// The groups this backend offers: core, telemetry/health, memory, queues/events and the opened
/// device identity. Every other group is absent rather than present and empty;
/// `the_declaration_and_the_offered_groups_are_one_statement` compares this list with the
/// declaration over the whole ABI group table.
#[must_use]
pub fn tables() -> PluginTables {
    PluginTables {
        memory: OptionalApiTable::present(memory_table()),
        queues_events: OptionalApiTable::present(queues_table()),
        opened_device_identity: OptionalApiTable::present(opened_device_identity_table()),
        placement_capabilities: OptionalApiTable::present(placement_table()),
        executable: OptionalApiTable::present(model_tables::executable_table()),
        model_artifact_load: OptionalApiTable::present(model_tables::model_artifact_load_table()),
        model_execution_state: OptionalApiTable::present(
            model_tables::model_execution_state_table(),
        ),
        serving_support: OptionalApiTable::present(model_tables::serving_support_table()),
        model_step_rows: OptionalApiTable::present(model_tables::model_step_rows_table()),
        // ABI 78 group 50: the host's n-gram rows of a step, read by the stream engine (schedule class 5) alone
        step_side_rows: OptionalApiTable::present(model_tables::step_side_rows_table()),
        speculative_verify: OptionalApiTable::present(model_tables::speculative_verify_table()),
        cache_sharing: OptionalApiTable::present(model_tables::cache_sharing_table()),
        recurrent_snapshots: OptionalApiTable::present(model_tables::recurrent_snapshots_table()),
        seat_lifecycle: OptionalApiTable::present(model_tables::seat_lifecycle_table()),
        device_span: OptionalApiTable::present(crate::plugin::span::device_span_table()),
        tensor_span: OptionalApiTable::present(crate::plugin::span::tensor_span_table()),
        tensor_composition: OptionalApiTable::present(
            crate::plugin::composition::tensor_composition_table(),
        ),
        prefix_transfer: OptionalApiTable::present(model_tables::prefix_transfer_table()),
        batched_prefill: OptionalApiTable::present(model_tables::batched_prefill_table()),
        // ABI 72 group 48: one seat's prompt chunks in one word, joined into wide passes by the Stream engine
        prompt_chunk_run: OptionalApiTable::present(model_tables::prompt_chunk_run_table()),
        model_encode: OptionalApiTable::present(crate::plugin::encode::model_encode_table()),
        compute_precision: OptionalApiTable::present(model_tables::compute_precision_table()),
        speech_window: OptionalApiTable::present(crate::plugin::speech::speech_window_table()),
        speech_synthesis: OptionalApiTable::present(crate::plugin::voice::speech_synthesis_table()),
        // ABI 87 group 51: a seated speech model spoken a patch a row (VoxCPM2).
        speech_patches: OptionalApiTable::present(
            crate::plugin::speech_patches::speech_patches_table(),
        ),
        // ABI 36 group 35 (ADR-0064): tickets for the batched step and the encoder.
        async_step: OptionalApiTable::present(crate::plugin::async_step::async_step_table()),
        // ABI 44 group 41: a greedy round queued behind the previous one on a one-card model.
        chained_greedy: OptionalApiTable::present(
            crate::plugin::chained_greedy::chained_greedy_table(),
        ),
        greedy_rows: OptionalApiTable::present(model_tables::greedy_rows_table()),
        // ABI 45 group 42: a step or a verify run answers its sampled pick, drawn on the card.
        sampled_rows: OptionalApiTable::present(model_tables::sampled_rows_table()),
        tensor_graph: OptionalApiTable::present(model_tables::tensor_graph_table()),
        // ABI 67 group 47: two graph calls in flight, each on its seats' own streams.
        tensor_graph_async: OptionalApiTable::present(model_tables::tensor_graph_async_table()),
        tower_attachment: OptionalApiTable::present(model_tables::tower_attachment_table()),
        shared_graph_weights: OptionalApiTable::present(model_tables::shared_graph_weights_table()),
        refusal_reason: OptionalApiTable::present(model_tables::refusal_reason_table()),
        // ABI 49 group 43: a seat's context read out in windows and written back (dense and hybrid engines).
        seat_image: OptionalApiTable::present(model_tables::seat_image_table()),
        // ABI 54 group 44: images moved between the card and registered host regions on the card's transfer stream.
        prefix_transfer_async: OptionalApiTable::present(
            model_tables::prefix_transfer_async_table(),
        ),
        // ABI 66 group 46: the directory a load's key/value disk tier makes its unnamed file in.
        disk_directory: OptionalApiTable::present(model_tables::disk_directory_table()),
        ..PluginTables::minimal(core_table(), telemetry_table())
    }
}
