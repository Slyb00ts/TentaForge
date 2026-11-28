// =============================================================================
// File: matrix.rs
// Description: Chapter 36's backend conformance rows for the groups the NVIDIA plugin offers, run
//              through its raw tables: the rows a machine without a card can hold, and the rows
//              that open a card.
// Example: matrix::without_a_card().all_held()
// =============================================================================

//! Two matrices, split by what they need. [`without_a_card`] holds the table shape, the
//! declaration and every refusal the C surface makes before the driver is reached.
//! [`on_a_card`] probes the machine and opens its first card: memory round trips, copies, freeing,
//! queues, submissions, events, callbacks, the identity report and the lifecycle. Its test is
//! ignored, because opening a card is a GPU process.
//!
//! Every row calls the `#[repr(C)]` tables directly, so it runs in this process only; the reason
//! travels with each row.

use crate::plugin::capability;
use crate::plugin::executor;
use crate::plugin::hosting::NVIDIA_BACKEND_NAME;
use crate::plugin::tables;
use tenta_conformance::backend_matrix::{
    BackendConformanceMatrix, ConformanceArea, MatrixRow, RowOutcome, RowReach,
};
use tenta_device::plugin::api::{
    BackendCreateInfo, CapabilityBlobRepr, DeviceListRepr, HealthRepr, OpenedDeviceIdentityReport,
    PluginTables,
};
use tenta_device::plugin::error::{PluginRefusal, PluginResult};
use tenta_device::plugin::ffi as core_ffi;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::lifecycle::LifecyclePhase;
use tenta_device::plugin::repr::{
    BackendHandle, BackendSubmitIdentity, ContentHashRepr, DeviceHandle, EventHandle, MutSliceRepr,
    OperationAttemptKeyRepr, QueueHandle, SecurityEnvelope, SliceRepr,
};
use tenta_device::plugin::status::Status;
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;

const FIXTURE: &str = "nvidia-tables";
const SECURITY: SecurityEnvelope = SecurityEnvelope {
    security_context: 11,
    tenant: 23,
};
const OTHER_TENANT: SecurityEnvelope = SecurityEnvelope {
    security_context: 11,
    tenant: 24,
};

mod reason {
    pub const TABLES: &str = "the adapter contract does not expose the function table";
    pub const NO_PROBE: &str = "BackendAdapter has no probe or get_descriptor";
    pub const NO_MEMORY: &str =
        "BackendAdapter has no device-to-device copy, residency or import_external_memory";
    pub const NO_EVENTS: &str = "BackendAdapter has no query_event, wait_event or cancel_event";
    pub const NO_CALLBACK: &str = "BackendAdapter has no register_callback or unregister_callback";
    pub const LIFECYCLE: &str = "the draining lifecycle is driven through set_lifecycle_phase";
}

fn held_if(condition: bool) -> RowOutcome {
    if condition {
        RowOutcome::Held
    } else {
        RowOutcome::Unrefused
    }
}

fn refused_with(status: Status, expected: Status) -> RowOutcome {
    if status == expected {
        RowOutcome::Held
    } else if status == Status::OK {
        RowOutcome::Unrefused
    } else {
        RowOutcome::Violated(status.0)
    }
}

fn expect_ok<T>(answer: PluginResult<T>) -> RowOutcome {
    match answer {
        Ok(_) => RowOutcome::Held,
        Err(refusal) => RowOutcome::Violated(refusal.code().0),
    }
}

fn create_info() -> BackendCreateInfo {
    BackendCreateInfo {
        struct_size: std::mem::size_of::<BackendCreateInfo>(),
        abi_version: PLUGIN_ABI_VERSION,
        generation: 1,
        security: SECURITY,
    }
}

fn hash_of(seed: u8) -> ContentHashRepr {
    let mut digest = [0_u8; 32];
    for (index, slot) in digest.iter_mut().enumerate() {
        *slot = seed.wrapping_add(index as u8);
    }
    let name = b"tentaforge.nvidia-matrix";
    let mut schema_name = [0_u8; 32];
    schema_name[..name.len()].copy_from_slice(name);
    ContentHashRepr {
        digest,
        schema_name,
        schema_version: 1,
        schema_name_len: name.len() as u32,
    }
}

fn identity(security: SecurityEnvelope, intent: u64) -> BackendSubmitIdentity {
    BackendSubmitIdentity {
        struct_size: std::mem::size_of::<BackendSubmitIdentity>(),
        submission_intent: intent,
        snapshot_hash: hash_of(9),
        attempt: OperationAttemptKeyRepr {
            operation_kind: 1,
            sequence: 1,
            incarnation: 1,
            recovery_domain: 1,
            portable_identity: hash_of(3),
        },
        state_read_lease_ids: SliceRepr::empty(),
        security,
    }
}

fn create(tables: &PluginTables) -> PluginResult<BackendHandle> {
    let create = tables.core.create.ok_or(PluginRefusal::MissingOutput {
        function: GroupFunction::Create,
    })?;
    let info = create_info();
    core_ffi::call_out(GroupFunction::Create, BackendHandle::NULL, |out| {
        create(&info, out)
    })
}

/// The rows a machine without a card holds. Drives the global plugin state; the caller holds the
/// plugin lock and resets it.
pub(crate) fn without_a_card() -> BackendConformanceMatrix {
    let tables = tables::tables();
    let mut matrix = BackendConformanceMatrix::new(NVIDIA_BACKEND_NAME, "abi-tables, no card");
    let mut push = |area, requirement, test, outcome| {
        matrix.push(MatrixRow::new(
            area,
            requirement,
            test,
            FIXTURE,
            RowReach::AbiTableOnly(reason::TABLES),
            outcome,
        ));
    };
    push(
        ConformanceArea::CapabilityVerifier,
        "the registry admits the declaration with exactly the offered groups",
        "registration_admits_this_backend",
        expect_ok(crate::plugin::hosting::register(
            &mut tenta_device::plugin::registry::AdapterRegistry::new(),
            &tables,
        )),
    );
    push(
        ConformanceArea::TelemetryHealth,
        "the two optional metrics are null and health is not",
        "optional_metrics_are_null",
        held_if(
            tables.telemetry_health.device_metrics.is_none()
                && tables.telemetry_health.utilization.is_none()
                && tables.telemetry_health.health.is_some(),
        ),
    );
    let Some(create_fn) = tables.core.create else {
        return matrix;
    };
    let info = create_info();
    push(
        ConformanceArea::Discovery,
        "a create that cannot answer is refused and publishes nothing",
        "create_without_out_is_refused",
        refused_with(create_fn(&info, std::ptr::null_mut()), Status::INVALID),
    );
    let mut zero = info;
    zero.security.security_context = 0;
    let mut slot = BackendHandle::NULL;
    push(
        ConformanceArea::TenantBindings,
        "a create under a zero security context is refused",
        "create_without_context_is_refused",
        refused_with(create_fn(&zero, &mut slot), Status::DENIED),
    );
    let backend = match create(&tables) {
        Ok(backend) => backend,
        Err(refusal) => {
            push(
                ConformanceArea::Discovery,
                "create answers with a handle",
                "create_answers",
                RowOutcome::Violated(refusal.code().0),
            );
            return matrix;
        }
    };
    if let Some(open) = tables.core.open_device {
        let mut device = DeviceHandle::NULL;
        let zero = SecurityEnvelope {
            security_context: 0,
            tenant: 23,
        };
        push(
            ConformanceArea::TenantBindings,
            "an open under a zero security context is refused",
            "open_without_context_is_refused",
            refused_with(open(backend, 1, &zero, &mut device), Status::DENIED),
        );
        push(
            ConformanceArea::Discovery,
            "physical id zero is no card of this backend",
            "physical_zero_is_refused",
            refused_with(open(backend, 0, &SECURITY, &mut device), Status::INVALID),
        );
    }
    let unknown = DeviceHandle::new(999, backend.generation());
    if let Some(health) = tables.telemetry_health.health {
        let mut answer = HealthRepr {
            struct_size: 0,
            healthy: 0,
            incarnation: 0,
            reset_count: 0,
        };
        push(
            ConformanceArea::TelemetryHealth,
            "health of a device nobody opened is refused",
            "health_of_unknown_device_is_refused",
            refused_with(health(unknown, &mut answer), Status::INVALID),
        );
        let stale = DeviceHandle::new(999, backend.generation() + 1);
        push(
            ConformanceArea::SlotLifecycle,
            "a handle of another generation is refused before anything is looked up",
            "stale_generation_is_refused",
            refused_with(health(stale, &mut answer), Status::STALE_GENERATION),
        );
    }
    if let Some(memory) = tables.memory.as_ref().ok().flatten()
        && let Some(alloc) = memory.alloc
    {
        let mut allocation = 0_u64;
        push(
            ConformanceArea::Memory,
            "an allocation on a device nobody opened is refused",
            "alloc_on_unknown_device_is_refused",
            refused_with(alloc(unknown, 8, &mut allocation), Status::INVALID),
        );
    }
    if let Some(get) = tables
        .opened_device_identity
        .as_ref()
        .ok()
        .flatten()
        .and_then(|table| table.get_opened_device_identity)
    {
        let mut report = OpenedDeviceIdentityReport::UNWRITTEN;
        push(
            ConformanceArea::Discovery,
            "the identity of a device nobody opened is refused",
            "identity_of_unknown_device_is_refused",
            refused_with(get(unknown, &mut report), Status::INVALID),
        );
    }
    if let Some(lifecycle) = tables.core.set_lifecycle_phase {
        push(
            ConformanceArea::SlotLifecycle,
            "a lifecycle phase this build does not define is refused",
            "undefined_phase_is_refused",
            refused_with(lifecycle(backend, u32::MAX), Status::INVALID),
        );
        push(
            ConformanceArea::SlotLifecycle,
            "draining refuses new work, then quiesces, then releases, then detaches",
            "draining_then_detach",
            draining_row(&tables, backend, None),
        );
    }
    matrix
}

/// Drives the backend through every phase; with a device, the allocation refused while draining.
fn draining_row(
    tables: &PluginTables,
    backend: BackendHandle,
    device: Option<DeviceHandle>,
) -> RowOutcome {
    let Some(lifecycle) = tables.core.set_lifecycle_phase else {
        return RowOutcome::NotRun("the core table is incomplete");
    };
    if lifecycle(backend, LifecyclePhase::Draining.as_repr()) != Status::OK {
        return RowOutcome::Unrefused;
    }
    if let (Some(device), Some(memory)) = (device, tables.memory.as_ref().ok().flatten())
        && let Some(alloc) = memory.alloc
    {
        let mut allocation = 0_u64;
        if alloc(device, 8, &mut allocation) != Status::DRAINING {
            return RowOutcome::Unrefused;
        }
    }
    let phases = [
        LifecyclePhase::Quiesced,
        LifecyclePhase::Released,
        LifecyclePhase::Detached,
    ];
    held_if(
        phases
            .iter()
            .all(|phase| lifecycle(backend, phase.as_repr()) == Status::OK),
    )
}

static CALLBACKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

extern "C" fn counting(_identity: *const BackendSubmitIdentity, _context: u32) -> Status {
    CALLBACKS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    Status::OK
}

/// The rows that open the machine's first card. Drives the global plugin state; the caller holds
/// the plugin lock and resets it.
pub(crate) fn on_a_card() -> BackendConformanceMatrix {
    let tables = tables::tables();
    let mut matrix = BackendConformanceMatrix::new(NVIDIA_BACKEND_NAME, "abi-tables, one card");
    let mut push = |area, requirement, test, reason, outcome| {
        matrix.push(MatrixRow::new(
            area,
            requirement,
            test,
            FIXTURE,
            RowReach::AbiTableOnly(reason),
            outcome,
        ));
    };
    let (Ok(backend), Some(probe), Some(free_list), Some(open)) = (
        create(&tables),
        tables.core.probe,
        tables.core.free_device_list,
        tables.core.open_device,
    ) else {
        return matrix;
    };
    let empty = DeviceListRepr {
        devices: SliceRepr::empty(),
    };
    let listed =
        core_ffi::call_out_unwitnessed(GroupFunction::Probe, empty, |out| probe(backend, out))
            .and_then(|list| core_ffi::read_slice(GroupFunction::Probe, list.devices));
    let first = listed
        .as_ref()
        .ok()
        .and_then(|devices| devices.first().map(|entry| entry.physical_device));
    push(
        ConformanceArea::Discovery,
        "probe lists the cards from physical id one",
        "probe_lists_the_cards",
        reason::NO_PROBE,
        held_if(
            listed.as_ref().is_ok_and(|devices| {
                devices
                    .iter()
                    .enumerate()
                    .all(|(index, entry)| entry.physical_device == index as u64 + 1)
            }) && first == Some(1),
        ),
    );
    let returned = free_list(backend, empty) == Status::OK;
    let Some(physical) = first.filter(|_| returned) else {
        return matrix;
    };
    let device = match core_ffi::call_out(GroupFunction::OpenDevice, DeviceHandle::NULL, |out| {
        open(backend, physical, &SECURITY, out)
    }) {
        Ok(device) => device,
        Err(refusal) => {
            push(
                ConformanceArea::Discovery,
                "the first card opens",
                "open_first_card",
                reason::NO_PROBE,
                RowOutcome::Violated(refusal.code().0),
            );
            return matrix;
        }
    };
    if let Some(get) = tables.core.get_capabilities {
        let answer = core_ffi::call_out_unwitnessed(
            GroupFunction::GetCapabilities,
            CapabilityBlobRepr {
                struct_size: 0,
                predicates: 0,
                compliance_scopes: 0,
                reserved: 0,
            },
            |out| get(device, out),
        );
        push(
            ConformanceArea::CapabilityVerifier,
            "reported predicates and compliance scopes are exactly the declared set",
            "capabilities_are_exact",
            reason::TABLES,
            held_if(answer.is_ok_and(|blob| {
                blob.predicates == capability::declared_predicates().bits()
                    && blob.compliance_scopes == capability::nvidia_scopes().flags().bits()
            })),
        );
    }
    if let Some(get) = tables
        .opened_device_identity
        .as_ref()
        .ok()
        .flatten()
        .and_then(|table| table.get_opened_device_identity)
    {
        let report = core_ffi::call_out_unwitnessed(
            GroupFunction::GetOpenedDeviceIdentity,
            OpenedDeviceIdentityReport::UNWRITTEN,
            |out| get(device, out),
        );
        let expected = executor::backend().opened_device_identity(device).ok();
        push(
            ConformanceArea::Discovery,
            "the opened identity is the card's PCI address, admitted by the report's own rule",
            "identity_is_the_cards_pci_address",
            reason::TABLES,
            held_if(
                report
                    .as_ref()
                    .is_ok_and(|report| report.admit().is_ok() && Some(*report) == expected),
            ),
        );
    }
    push(
        ConformanceArea::Memory,
        "host bytes reach device memory at an offset and come back unchanged",
        "host_round_trip",
        reason::TABLES,
        round_trip_row(&tables, device),
    );
    push(
        ConformanceArea::Memory,
        "a copy moves the bytes of one allocation into another, and a freed one is refused",
        "copy_and_free",
        reason::NO_MEMORY,
        copy_row(&tables, device),
    );
    push(
        ConformanceArea::Memory,
        "importing external memory is refused, because no shared address space was declared",
        "import_external_memory_is_refused",
        reason::NO_MEMORY,
        import_row(&tables, device),
    );
    push(
        ConformanceArea::Events,
        "a submission answers a complete event, a repeat the same event and one callback",
        "submission_events_and_callback",
        reason::NO_CALLBACK,
        submission_row(&tables, device),
    );
    push(
        ConformanceArea::TenantBindings,
        "a submission under another tenant is refused",
        "submission_other_tenant_is_refused",
        reason::NO_EVENTS,
        foreign_submission_row(&tables, device),
    );
    push(
        ConformanceArea::SlotLifecycle,
        "draining refuses new work, then quiesces, then releases, then detaches",
        "draining_then_detach_on_a_card",
        reason::LIFECYCLE,
        draining_row(&tables, backend, Some(device)),
    );
    matrix
}

fn allocate(tables: &PluginTables, device: DeviceHandle, bytes: u64) -> PluginResult<u64> {
    let alloc = tables
        .memory
        .as_ref()
        .ok()
        .flatten()
        .and_then(|memory| memory.alloc)
        .ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::Alloc,
        })?;
    core_ffi::call_out(GroupFunction::Alloc, 0, |out| alloc(device, bytes, out))
}

fn write(
    tables: &PluginTables,
    device: DeviceHandle,
    allocation: u64,
    offset: u64,
    bytes: &[u8],
) -> Status {
    let Some(copy_from_host) = tables
        .memory
        .as_ref()
        .ok()
        .flatten()
        .and_then(|memory| memory.copy_from_host)
    else {
        return Status::UNSUPPORTED;
    };
    let mut event = EventHandle::NULL;
    copy_from_host(device, allocation, offset, SliceRepr::of(bytes), &mut event)
}

fn read(
    tables: &PluginTables,
    device: DeviceHandle,
    allocation: u64,
    offset: u64,
    into: &mut [u8],
) -> Status {
    let Some(copy_to_host) = tables
        .memory
        .as_ref()
        .ok()
        .flatten()
        .and_then(|memory| memory.copy_to_host)
    else {
        return Status::UNSUPPORTED;
    };
    let mut event = EventHandle::NULL;
    let slice = MutSliceRepr {
        ptr: into.as_mut_ptr(),
        len: into.len(),
    };
    copy_to_host(device, allocation, offset, slice, &mut event)
}

fn free(tables: &PluginTables, device: DeviceHandle, allocation: u64) -> Status {
    tables
        .memory
        .as_ref()
        .ok()
        .flatten()
        .and_then(|memory| memory.free)
        .map_or(Status::UNSUPPORTED, |free| free(device, allocation))
}

fn round_trip_row(tables: &PluginTables, device: DeviceHandle) -> RowOutcome {
    let Ok(allocation) = allocate(tables, device, 4096) else {
        return RowOutcome::Unrefused;
    };
    let payload: Vec<u8> = (0..=255).collect();
    let mut back = vec![0_u8; payload.len()];
    let moved = write(tables, device, allocation, 1000, &payload) == Status::OK
        && read(tables, device, allocation, 1000, &mut back) == Status::OK
        && back == payload;
    let past_end = write(tables, device, allocation, 4000, &payload) == Status::INVALID;
    held_if(moved && past_end && free(tables, device, allocation) == Status::OK)
}

fn copy_row(tables: &PluginTables, device: DeviceHandle) -> RowOutcome {
    let Some(copy) = tables
        .memory
        .as_ref()
        .ok()
        .flatten()
        .and_then(|memory| memory.copy)
    else {
        return RowOutcome::NotRun("the memory table is incomplete");
    };
    let (Ok(source), Ok(target)) = (
        allocate(tables, device, 1 << 20),
        allocate(tables, device, 1 << 20),
    ) else {
        return RowOutcome::Unrefused;
    };
    let payload = vec![0xa5_u8; 1 << 20];
    let mut event = EventHandle::NULL;
    let copied = write(tables, device, source, 0, &payload) == Status::OK
        && copy(device, source, target, 1 << 20, &mut event) == Status::OK;
    let mut back = vec![0_u8; 1 << 20];
    let read_back = read(tables, device, target, 0, &mut back) == Status::OK && back == payload;
    let freed = free(tables, device, source) == Status::OK;
    let refused = copy(device, source, target, 16, &mut event) == Status::INVALID;
    held_if(copied && read_back && freed && refused && free(tables, device, target) == Status::OK)
}

fn import_row(tables: &PluginTables, device: DeviceHandle) -> RowOutcome {
    let Some(import) = tables
        .memory
        .as_ref()
        .ok()
        .flatten()
        .and_then(|memory| memory.import_external_memory)
    else {
        return RowOutcome::NotRun("the memory table is incomplete");
    };
    let mut allocation = 0_u64;
    refused_with(import(device, 7, &mut allocation), Status::INVALID)
}

fn queue_on(tables: &PluginTables, device: DeviceHandle) -> PluginResult<QueueHandle> {
    let create = tables
        .queues_events
        .as_ref()
        .ok()
        .flatten()
        .and_then(|queues| queues.create_queue)
        .ok_or(PluginRefusal::MissingOutput {
            function: GroupFunction::CreateQueue,
        })?;
    core_ffi::call_out(GroupFunction::CreateQueue, QueueHandle::NULL, |out| {
        create(device, 0, out)
    })
}

fn submission_row(tables: &PluginTables, device: DeviceHandle) -> RowOutcome {
    let Some(queues) = tables.queues_events.as_ref().ok().flatten() else {
        return RowOutcome::NotRun("the queues/events group is absent");
    };
    let (
        Some(submit),
        Some(query),
        Some(wait),
        Some(cancel),
        Some(register),
        Some(unregister),
        Some(destroy),
    ) = (
        queues.submit,
        queues.query_event,
        queues.wait_event,
        queues.cancel_event,
        queues.register_callback,
        queues.unregister_callback,
        queues.destroy_queue,
    )
    else {
        return RowOutcome::NotRun("the queues/events table is incomplete");
    };
    let Ok(queue) = queue_on(tables, device) else {
        return RowOutcome::Unrefused;
    };
    let before = CALLBACKS.load(std::sync::atomic::Ordering::SeqCst);
    if register(device, counting, 0) != Status::OK {
        return RowOutcome::Unrefused;
    }
    let identity = identity(SECURITY, 77);
    let (mut first, mut again) = (EventHandle::NULL, EventHandle::NULL);
    let submitted = submit(queue, &identity, &mut first) == Status::OK
        && submit(queue, &identity, &mut again) == Status::OK
        && first == again;
    let mut complete = 0_u32;
    let answered = query(first, &mut complete) == Status::OK && complete == 1;
    let cancel_refused = cancel(first) == Status::INVALID;
    let retired = wait(first, 0) == Status::OK;
    let once = CALLBACKS.load(std::sync::atomic::Ordering::SeqCst) == before + 1;
    let cleaned = unregister(device, 0) == Status::OK && destroy(queue) == Status::OK;
    held_if(submitted && answered && cancel_refused && retired && once && cleaned)
}

fn foreign_submission_row(tables: &PluginTables, device: DeviceHandle) -> RowOutcome {
    let Some(queues) = tables.queues_events.as_ref().ok().flatten() else {
        return RowOutcome::NotRun("the queues/events group is absent");
    };
    let (Some(submit), Some(destroy)) = (queues.submit, queues.destroy_queue) else {
        return RowOutcome::NotRun("the queues/events table is incomplete");
    };
    let Ok(queue) = queue_on(tables, device) else {
        return RowOutcome::Unrefused;
    };
    let mut event = EventHandle::NULL;
    let outcome = refused_with(
        submit(queue, &identity(OTHER_TENANT, 78), &mut event),
        Status::DENIED,
    );
    if destroy(queue) != Status::OK {
        return RowOutcome::Unrefused;
    }
    outcome
}

#[test]
fn the_card_free_matrix_holds() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let found = without_a_card();
    assert!(found.rows().len() >= 12, "{}", found.render());
    assert!(found.all_held(), "{}", found.render());
    executor::reset();
}

#[test]
#[ignore = "opens a NVIDIA card"]
fn the_card_matrix_holds() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let found = on_a_card();
    assert!(found.rows().len() >= 9, "{}", found.render());
    assert!(found.all_held(), "{}", found.render());
    executor::reset();
}
