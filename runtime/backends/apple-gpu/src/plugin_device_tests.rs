// =============================================================================
// File: plugin_device_tests.rs
// Description: The plugin on the Metal device, through the adapter contract the core uses:
//              registration from the device's facts, memory, queues and events, placement.
// Example: cargo test -p tenta-backend-apple-gpu --features apple-gpu plugin_device -- --include-ignored
// =============================================================================

use std::sync::{MutexGuard, PoisonError};

use crate::capability;
use crate::device_tests::DEVICE;
use crate::executor;
use crate::hosting;
use crate::platform;
use crate::plugin;
use tenta_device::plugin::api::BackendCreateInfo;
use tenta_device::plugin::conformance::{CheckOutcome, placement_capabilities_check};
use tenta_device::plugin::error::ActiveResource;
use tenta_device::plugin::groups::CapabilityPredicate;
use tenta_device::plugin::hosting::{BackendAdapter, InProcessAdapter};
use tenta_device::plugin::registry::AdapterRegistry;
use tenta_device::plugin::repr::{
    BackendHandle, BackendSubmitIdentity, ContentHashRepr, DeviceHandle, EventHandle,
    KvBlockBytesRepr, OperationAttemptKeyRepr, QueueHandle, SecurityEnvelope, SliceRepr,
};
use tenta_device::plugin::status::Status;
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;

const SECURITY: SecurityEnvelope = SecurityEnvelope {
    security_context: 11,
    tenant: 23,
};

/// One test at a time: the plugin is process-global and the device's allocation counter counts the
/// whole process, which the kernel tests read too.
struct Turn {
    _device: MutexGuard<'static, ()>,
    _plugin: MutexGuard<'static, ()>,
}

fn turn() -> Turn {
    let plugin = executor::plugin_lock();
    let device = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    executor::reset();
    Turn {
        _device: device,
        _plugin: plugin,
    }
}

fn opened(adapter: &mut InProcessAdapter) -> (BackendHandle, DeviceHandle, u64) {
    let backend = adapter
        .create(BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: u32::try_from(adapter.generation()).expect("a small generation"),
            security: SECURITY,
        })
        .expect("created");
    let physical = hosting::default_physical_device().expect("the M4");
    let device = adapter
        .open_device(backend, physical, SECURITY)
        .expect("opened");
    (backend, device, physical)
}

fn identity(intent: u64) -> BackendSubmitIdentity {
    BackendSubmitIdentity {
        struct_size: std::mem::size_of::<BackendSubmitIdentity>(),
        submission_intent: intent,
        snapshot_hash: ContentHashRepr {
            digest: [1; 32],
            schema_name: [2; 32],
            schema_version: 1,
            schema_name_len: 4,
        },
        attempt: OperationAttemptKeyRepr {
            operation_kind: 1,
            sequence: 1,
            incarnation: 1,
            recovery_domain: 1,
            portable_identity: ContentHashRepr {
                digest: [3; 32],
                schema_name: [4; 32],
                schema_version: 1,
                schema_name_len: 4,
            },
        },
        state_read_lease_ids: SliceRepr::empty(),
        security: SECURITY,
    }
}

/// **This Mac's device registers, and what crosses is what its facts declare**: the probe lists
/// the device by its `registryID`, `get_capabilities` answers the predicates and scopes the
/// registry admitted, and a physical device that is not this one is refused.
#[test]
#[ignore = "opens the Metal device"]
fn the_m4_registers_and_reports_its_own_declaration() {
    let _turn = turn();
    let facts = platform::default_device_facts().expect("the M4 is served");
    assert!(facts.unified_memory && facts.apple_family >= 7);
    let admitted =
        hosting::register(&mut AdapterRegistry::new(), &plugin::tables()).expect("registers");
    let mut adapter = hosting::in_process_adapter(admitted.generation()).expect("adapter");
    let (backend, device, physical) = opened(&mut adapter);
    assert_eq!(physical, facts.registry_id);
    let listed = adapter.probe(backend).expect("a list");
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].physical_device, facts.registry_id);
    assert_eq!(
        adapter
            .descriptor(device)
            .expect("a descriptor")
            .physical_device,
        facts.registry_id
    );
    let blob = adapter.capabilities(device).expect("capabilities");
    let declared = capability::declared_predicates(Some(&facts));
    assert_eq!(blob.predicate_bits(), declared.bits());
    assert_eq!(
        blob.compliance_scopes,
        capability::apple_scopes(Some(&facts)).flags().bits()
    );
    for predicate in [
        CapabilityPredicate::MemoryAndCopy,
        CapabilityPredicate::MemoryCapabilities,
        CapabilityPredicate::PlacementCapabilities,
    ] {
        assert!(declared.holds(predicate), "{predicate:?}");
    }
    // PM answer Q4: the executable group, under `CoreInference(llm-decoder:1)`.
    assert!(declared.holds(CapabilityPredicate::AnyCoreInference));
    assert_eq!(adapter.health(device).expect("health").healthy, 1);
    assert!(
        adapter
            .open_device(backend, physical ^ 1, SECURITY)
            .is_err(),
        "another physical device"
    );
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
}

/// **Bytes cross both ways and stay where they were put**: host to buffer at an offset, buffer to
/// buffer, buffer to host; every range outside a buffer, an empty buffer and one above the device
/// maximum are refused; a freed handle is gone; a buffer still held keeps its device open.
#[test]
#[ignore = "opens the Metal device"]
fn memory_carries_bytes_and_refuses_what_it_cannot() {
    let _turn = turn();
    let facts = platform::default_device_facts().expect("the M4");
    let mut adapter = hosting::in_process_adapter(1).expect("adapter");
    let (backend, device, _) = opened(&mut adapter);
    let source: Vec<u8> = (0..5000_u32).map(|value| (value * 7 % 251) as u8).collect();
    let first = adapter.alloc(device, 8192).expect("a buffer");
    let second = adapter.alloc(device, 8192).expect("a buffer");
    // The host holds every event until it is waited, and refuses to free a buffer an unwaited
    // event depends on; so every copy is waited, as a caller of the ABI must.
    let written = adapter
        .copy_from_host(device, first, 100, &source)
        .expect("in");
    adapter.wait_event(written, 0).expect("waited");
    let mut copied = vec![0_u8; 8192];
    let event = adapter
        .copy_to_host(device, first, 0, &mut copied)
        .expect("out");
    assert_eq!(
        adapter.query_event(event).expect("queried"),
        1,
        "complete on return"
    );
    adapter.wait_event(event, 0).expect("waited");
    assert_eq!(&copied[100..5100], &source[..]);
    assert!(
        copied[..100].iter().all(|byte| *byte == 0),
        "fresh memory is zero"
    );
    assert!(copied[5100..].iter().all(|byte| *byte == 0));
    // Buffer to buffer, through the ABI's `copy`, which the adapter contract does not carry.
    let memory = plugin::memory_table();
    let copy = memory.copy.expect("copy");
    let mut event = tenta_device::plugin::repr::EventHandle::new(0, 0);
    assert_eq!(
        copy(device, first, second, 8192, &raw mut event),
        Status::OK
    );
    let mut back = vec![0_u8; 5000];
    let read = adapter
        .copy_to_host(device, second, 100, &mut back)
        .expect("out");
    adapter.wait_event(read, 0).expect("waited");
    assert_eq!(back, source);

    for refused in [
        adapter
            .copy_from_host(device, first, 8192 - 10, &source)
            .err(),
        adapter.copy_to_host(device, first, 8193, &mut back).err(),
        adapter
            .copy_to_host(device, first, u64::MAX, &mut back)
            .err(),
        adapter.alloc(device, 0).err(),
        adapter.alloc(device, facts.max_buffer_bytes + 1).err(),
    ] {
        let refusal = refused.expect("refused");
        assert_eq!(refusal.status(), Status::INVALID, "{refusal:?}");
    }
    assert_eq!(
        copy(device, first, second, 8193, &raw mut event),
        Status::INVALID,
        "past the end of the buffers"
    );
    assert!(adapter.close_device(device).is_err(), "buffers are held");
    adapter.free(device, first).expect("freed");
    assert!(
        adapter.free(device, first).is_err(),
        "a handle is not reused"
    );
    adapter.free(device, second).expect("freed");
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
}

/// **The opened-identity word names the device that was opened** (ADR-0031, ABI 29): the report is
/// admitted by the device crate, is an Apple registry ID, and that ID is the one the device itself
/// reports; two reads agree; a handle that was never opened is refused `INVALID` (unfenced) and
/// the next read still answers.
///
/// **Mutation.** Answer the registry ID of another device, or zero: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_opened_identity_is_the_registry_id_of_the_device_that_was_opened() {
    let _turn = turn();
    let facts = platform::default_device_facts().expect("the M4");
    let mut adapter = hosting::in_process_adapter(1).expect("adapter");
    let (backend, device, _) = opened(&mut adapter);
    let first = adapter.opened_device_identity(device).expect("a report");
    assert_eq!(first.admit(), Ok(()));
    assert_eq!(
        first.identity_kind,
        tenta_device::plugin::api::IDENTITY_KIND_APPLE_REGISTRY
    );
    assert_eq!(first.registry_id(), Some(facts.registry_id));
    assert_ne!(facts.registry_id, 0);
    assert_eq!(
        adapter.opened_device_identity(device).expect("a report"),
        first,
        "the same device, the same identity"
    );
    assert!(
        adapter.opened_device_identity(DeviceHandle::NULL).is_err(),
        "a handle that was never opened has no identity"
    );
    assert_eq!(
        adapter.opened_device_identity(device).expect("a report"),
        first,
        "a refusal fences nothing"
    );
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
}

/// **The placement group answers for this device and counts what is placed on it**: check 24
/// holds (the report drops by at least the mebibyte held, the sizing words refuse `INVALID`, the
/// undefined tag is refused), the report is one tier of the device's working set, and one held
/// buffer lowers the free figure by exactly its page-rounded size — the device counter's own move.
///
/// `device_free` is the working set less the device's own count and never the OS free list; the
/// OS figure gates only the first resident-control preparation, which counts reclaimable pages
/// since the ADR-0039 amendment of 2026-10-09.
#[test]
#[ignore = "opens the Metal device"]
fn the_placement_report_counts_what_the_device_holds() {
    let _turn = turn();
    let facts = platform::default_device_facts().expect("the M4");
    let mut adapter = hosting::in_process_adapter(1).expect("adapter");
    let (backend, device, _) = opened(&mut adapter);
    let declared = capability::declared_predicates(Some(&facts)).bits();
    assert_eq!(
        placement_capabilities_check(&mut adapter, device, declared).expect("the check ran"),
        CheckOutcome::Held
    );
    let idle = adapter.placement_capabilities(device).expect("a report");
    assert_eq!(idle.admit(), Ok(()));
    assert_eq!(idle.tier_count, 1);
    assert_eq!(idle.device_total, facts.recommended_working_set_bytes);
    let page = idle.allocation_granule;
    let held = adapter.alloc(device, 3 * page + 1).expect("a buffer");
    let while_held = adapter.placement_capabilities(device).expect("a report");
    assert_eq!(idle.device_free - while_held.device_free, 4 * page);
    adapter.free(device, held).expect("freed");
    let after = adapter.placement_capabilities(device).expect("a report");
    assert_eq!(after.device_free, idle.device_free, "all of it came back");
    // ABI 19: the Metal engine's block and pass, and its one cache pair, beside each other.
    assert_eq!(
        (idle.block_positions, idle.prefill_chunk_positions),
        (16, 512)
    );
    let row = adapter.cache_encodings(device).expect("a row");
    assert_eq!(row.pairs, 1 | (1 << 8), "fp16/fp16 and fp8-e4m3/fp8-e4m3");
    let shape = tenta_device::plugin::conformance::conformance_shape();
    let block = adapter
        .kv_block_bytes(
            device,
            &shape,
            KvBlockBytesRepr::ENCODING_FP16,
            KvBlockBytesRepr::ENCODING_FP16,
        )
        .expect("a dense shape's block in fp16");
    assert_eq!(
        (block.block_positions, block.cache_layers),
        (16, shape.layers)
    );
    assert_eq!(block.key_bytes_per_block, shape.kv_elements * 16 * 2);
    let refusal = adapter
        .kv_block_bytes(
            device,
            &shape,
            KvBlockBytesRepr::ENCODING_INT4,
            KvBlockBytesRepr::ENCODING_FP16,
        )
        .expect_err("no int4 keys");
    assert_eq!(refusal.status(), Status::INVALID);
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
}

/// Counts deliveries of the completion callback.
static DELIVERED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

extern "C" fn completion(_identity: *const BackendSubmitIdentity, _context: u32) -> Status {
    DELIVERED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    Status::OK
}

/// **A submission runs on the device and is answered once**: `submit` commits a command buffer to
/// the Metal queue and waits for it; its event is complete, `wait_event` retires the request, a
/// repeat of the identity gives the same event and no second callback, another tenant is
/// `DENIED`, and `cancel_event` is refused because nothing is ever in flight.
#[test]
#[ignore = "opens the Metal device"]
fn a_submission_runs_on_the_device_and_is_answered_once() {
    let _turn = turn();
    DELIVERED.store(0, std::sync::atomic::Ordering::SeqCst);
    let mut adapter = hosting::in_process_adapter(1).expect("adapter");
    let (backend, device, _) = opened(&mut adapter);
    let queues = plugin::queues_table();
    let register = queues.register_callback.expect("register");
    assert_eq!(register(device, completion, 5), Status::OK);
    let queue = adapter.create_queue(device, 0).expect("a queue");
    let first = adapter.submit(queue, &identity(7), &[]).expect("submitted");
    assert_eq!(DELIVERED.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(adapter.query_event(first).expect("queried"), 1);
    assert_eq!(executor::backend().held(ActiveResource::Request), 1);
    let again = adapter
        .submit(queue, &identity(7), &[])
        .expect("deduplicated");
    assert_eq!(again, first);
    assert_eq!(DELIVERED.load(std::sync::atomic::Ordering::SeqCst), 1);
    adapter.wait_event(first, 0).expect("waited");
    assert_eq!(executor::backend().held(ActiveResource::Request), 0);
    let second = adapter.submit(queue, &identity(8), &[]).expect("submitted");
    assert_ne!(second, first);
    adapter.wait_event(second, 0).expect("waited");
    let mut stranger = identity(9);
    stranger.security.tenant += 1;
    let refusal = adapter
        .submit(queue, &stranger, &[])
        .expect_err("another tenant");
    assert_eq!(refusal.status(), Status::DENIED);
    assert!(adapter.cancel_event(second).is_err());
    adapter.destroy_queue(queue).expect("destroyed");
    assert!(
        adapter.close_device(device).is_err(),
        "the callback is held"
    );
    let unregister = queues.unregister_callback.expect("unregister");
    assert_eq!(unregister(device, 5), Status::OK);
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
}

// ---- the raw C surface, below the host's own checks ----------------------------------------------

/// A backend and a device made through the plugin's own `extern "C"` table, so the plugin's checks
/// are reached without the host's in front of them.
fn raw_opened() -> (BackendHandle, DeviceHandle) {
    let core = plugin::core_table();
    let info = BackendCreateInfo {
        struct_size: std::mem::size_of::<BackendCreateInfo>(),
        abi_version: PLUGIN_ABI_VERSION,
        generation: 1,
        security: SECURITY,
    };
    let mut backend = BackendHandle::NULL;
    assert_eq!(
        (core.create.expect("create"))(&info, &raw mut backend),
        Status::OK
    );
    let physical = hosting::default_physical_device().expect("the M4");
    let mut device = DeviceHandle::NULL;
    assert_eq!(
        (core.open_device.expect("open"))(backend, physical, &SECURITY, &raw mut device),
        Status::OK
    );
    (backend, device)
}

fn set_phase(
    backend: BackendHandle,
    phase: tenta_device::plugin::lifecycle::LifecyclePhase,
) -> Status {
    (plugin::core_table().set_lifecycle_phase.expect("phase"))(backend, phase.as_repr())
}

fn raw_submit(queue: QueueHandle, identity: &BackendSubmitIdentity) -> (Status, EventHandle) {
    let mut event = EventHandle::NULL;
    let status = (plugin::queues_table().submit.expect("submit"))(queue, identity, &raw mut event);
    (status, event)
}

fn raw_queue(device: DeviceHandle) -> QueueHandle {
    let mut queue = QueueHandle::NULL;
    assert_eq!(
        (plugin::queues_table().create_queue.expect("queue"))(device, 0, &raw mut queue),
        Status::OK
    );
    queue
}

/// A subscriber the telemetry call is offered; never invoked.
extern "C" fn subscriber(_kind: u32, _context: u64) -> Status {
    Status::OK
}

/// **Every offered function the ABI classes new work is refused `DRAINING` once the backend is
/// draining**, and the set driven is the set the tables offer — so a function added later cannot
/// acquire an exemption by nobody noticing it. Health reports the backend unhealthy, and what ends
/// the wait (`wait_event`, `free`) is still served. Ported from the CPU backend's test.
///
/// **Mutation.** Drop `admit_call` from any new-work function (`alloc` among them), or report a
/// draining backend healthy: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn every_offered_new_work_function_is_refused_while_draining() {
    use tenta_device::plugin::groups::{DrainingAdmission, GroupFunction, PLUGIN_FUNCTION_GROUPS};
    use tenta_device::plugin::lifecycle::LifecyclePhase;
    use tenta_device::plugin::repr::{ModelShapeRepr, PlacementCapabilitiesRepr, WorkingSetRepr};
    let _turn = turn();
    let tables = plugin::tables();
    use tenta_device::plugin::repr::{
        ArtifactRepr, ModelHandle, ModelLoadContextRepr, ModelLoadHandle,
        ModelLoadWorkspacePairRepr, WorkspaceHandle,
    };
    let (core, memory, queues, telemetry, placement, model, executable) = (
        plugin::core_table(),
        plugin::memory_table(),
        plugin::queues_table(),
        plugin::telemetry_table(),
        plugin::placement_capabilities_table(),
        plugin::model_table(),
        plugin::executable_table(),
    );
    let streaming = plugin::weight_streaming_table();
    // Groups 15 and 16 (TF-P02-077 slice S2).
    let (seats, serving) = (
        plugin::model_execution_state_table(),
        plugin::serving_support_table(),
    );
    // Group 17 (ADR-0038).
    let stepper = tables.model_step_rows.table;
    // Group 20 (ADR-0043).
    let encoder = tables.model_encode.table;
    // Group 22 (ADR-0038 amendment).
    let verifier = tables.speculative_verify.table;
    // Group 31 (ADR-0058).
    let batched = tables.batched_prefill.table;
    // Group 28 (ADR-0052).
    let sharing = tables.cache_sharing.table;
    // Group 29 (ADR-0053).
    let snapshots = tables.recurrent_snapshots.table;
    // Group 30 (ADR-0054).
    let transfer = tables.prefix_transfer.table;
    let seat_image = tables.seat_image.table;
    // Group 44 (ADR-0069 step 3).
    let moves = tables.prefix_transfer_async.table;
    let precision = tables.compute_precision.table;
    let speech = tables.speech_window.table;
    let synthesis = tables.speech_synthesis.table;
    let graphs = plugin::tensor_graph_table();
    let asynchronous = plugin::async_step_table();
    let tower_attachment = tables.tower_attachment.table;
    let greedy = tables.greedy_rows.table;
    let sampled_rows = tables.sampled_rows.table;
    let shared_weights = tables.shared_graph_weights.table;
    let seat_lifecycle = tables.seat_lifecycle.table;
    // Group 41 (ADR-0013 amendments of ABI 44 and 70) and group 48 (ABI 72).
    let chained = tables.chained_greedy.table;
    let chunk_run = tables.prompt_chunk_run.table;
    // Groups 50 (ABI 78 and 79) and 51 (ABI 87).
    let side_rows = tables.step_side_rows.table;
    let speech_patches = tables.speech_patches.table;
    let (backend, device) = raw_opened();
    let mut allocation = 0_u64;
    assert_eq!(
        (memory.alloc.expect("alloc"))(device, 64, &raw mut allocation),
        Status::OK
    );
    let queue = raw_queue(device);
    let (submitted, event) = raw_submit(queue, &identity(7));
    assert_eq!(submitted, Status::OK);
    assert_eq!(set_phase(backend, LifecyclePhase::Draining), Status::OK);

    let info = BackendCreateInfo {
        struct_size: std::mem::size_of::<BackendCreateInfo>(),
        abi_version: PLUGIN_ABI_VERSION,
        generation: 1,
        security: SECURITY,
    };
    let shape: ModelShapeRepr = tenta_device::plugin::conformance::conformance_shape();
    let physical = hosting::default_physical_device().expect("the M4");
    let payload = [1_u8; 8];
    let mut readback = [0_u8; 8];
    let mut raw_out = 0_u64;
    let mut event_out = EventHandle::NULL;
    // Well-formed enough to be read; the phase is refused before anything in them is.
    let model_context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: SECURITY,
        device_incarnation: device.generation(),
        source_operation: tenta_device::plugin::repr::SourceOperationContext {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::SourceOperationContext>()
                as u64,
            revision: 1,
            reserved: 0,
            endpoint_id: 1,
            parent_incarnation: 1,
            row_id: 0,
            row_incarnation: 0,
            transport_incarnation: 1,
            operation_nonce: 0,
        },
    };
    let seat_context = tenta_device::plugin::repr::SeatContextRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::SeatContextRepr>(),
        security: SECURITY,
        device_incarnation: device.generation(),
        model: ModelHandle::NULL,
        workspace: WorkspaceHandle::NULL,
        slot: 0,
        reserved: 0,
    };
    let prefix_context = tenta_device::plugin::repr::PrefixContextRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::PrefixContextRepr>(),
        security: SECURITY,
        device_incarnation: device.generation(),
        model: ModelHandle::NULL,
        workspace: WorkspaceHandle::NULL,
        slot: 0,
        reserved: 0,
        handle: 0,
        positions: 16,
        was_at: 0,
        at: 0,
    };
    let model_snapshot = crate::model_load_tests::a_snapshot(
        &crate::model_load_tests::a_manifest(crate::model_load_tests::DENSE, &[1; 64], &[2; 64]),
        crate::model_load_tests::DENSE,
    );
    let model_policy = tenta_device::plugin::repr::WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::WorkspacePolicyRepr>(),
        pool_kind: 0,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: 0,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 1,
        seats_reserved: 0,
        selected_context: 64,
        prefill_chunk_tokens: 64,
    };
    static PARENT: u8 = 1;
    let endpoint = tenta_device::plugin::repr::SourceParentEndpoint {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::SourceParentEndpoint>(),
        revision: 1,
        reserved: 0,
        context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
        callback: None,
    };
    let bind_info = tenta_device::plugin::api::BindInfoRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::api::BindInfoRepr>(),
        constraint_profile: model_snapshot.profile,
        carries_exact_requirement: 0,
        security: SECURITY,
        allocations: SliceRepr::empty(),
    };
    let mut call = |function: GroupFunction| -> Status {
        match function {
            GroupFunction::Create => {
                let mut out = BackendHandle::NULL;
                (core.create.expect("f"))(&info, &raw mut out)
            }
            GroupFunction::OpenDevice => {
                let mut out = DeviceHandle::NULL;
                (core.open_device.expect("f"))(backend, physical, &SECURITY, &raw mut out)
            }
            GroupFunction::Alloc => (memory.alloc.expect("f"))(device, 16, &raw mut raw_out),
            GroupFunction::Copy => {
                (memory.copy.expect("f"))(device, allocation, allocation, 8, &raw mut event_out)
            }
            GroupFunction::Residency => {
                (memory.residency.expect("f"))(device, allocation, 0, &raw mut event_out)
            }
            GroupFunction::ImportExternalMemory => {
                (memory.import_external_memory.expect("f"))(device, 7, &raw mut raw_out)
            }
            GroupFunction::CopyFromHost => (memory.copy_from_host.expect("f"))(
                device,
                allocation,
                0,
                SliceRepr::of(&payload),
                &raw mut event_out,
            ),
            GroupFunction::CopyToHost => (memory.copy_to_host.expect("f"))(
                device,
                allocation,
                0,
                tenta_device::plugin::repr::MutSliceRepr::of(&mut readback),
                &raw mut event_out,
            ),
            GroupFunction::CreateQueue => {
                let mut out = QueueHandle::NULL;
                (queues.create_queue.expect("f"))(device, 0, &raw mut out)
            }
            GroupFunction::Submit => raw_submit(queue, &identity(8)).0,
            GroupFunction::RegisterCallback => {
                (queues.register_callback.expect("f"))(device, completion, 1)
            }
            GroupFunction::SubscribeEvents => {
                (telemetry.subscribe_events.expect("f"))(device, subscriber, 0)
            }
            GroupFunction::WrongAnswerProbes => {
                let mut out = tenta_device::plugin::api::WrongAnswerDeclarationRepr {
                    struct_size: 0,
                    declared: 0,
                    probe_count: 0,
                    name_bytes: 0,
                    required_name_bytes: 0,
                };
                (telemetry.wrong_answer_probes.expect("f"))(
                    device,
                    tenta_device::plugin::repr::MutSliceRepr::of(&mut readback),
                    &raw mut out,
                )
            }
            GroupFunction::GetPlacementCapabilities => {
                let mut out = PlacementCapabilitiesRepr::UNWRITTEN;
                (placement.get_placement_capabilities.expect("f"))(device, &raw mut out)
            }
            GroupFunction::GetKvBlockBytes => {
                let mut out = KvBlockBytesRepr {
                    struct_size: 0,
                    key_encoding: 0,
                    value_encoding: 0,
                    block_positions: 0,
                    cache_layers: 0,
                    key_bytes_per_block: 0,
                    value_bytes_per_block: 0,
                    key_slack_bytes: 0,
                    value_slack_bytes: 0,
                    most_pool_bytes: 0,
                };
                (placement.get_kv_block_bytes.expect("f"))(
                    device,
                    &shape,
                    KvBlockBytesRepr::ENCODING_FP16,
                    KvBlockBytesRepr::ENCODING_FP16,
                    &raw mut out,
                )
            }
            GroupFunction::WorkingSetBytes => {
                let mut out = WorkingSetRepr::UNWRITTEN;
                (placement.working_set_bytes.expect("f"))(device, &shape, 1, 256, 256, &raw mut out)
            }
            // ABI group 13: every call that opens or extends a load is new work.
            GroupFunction::InstallSourceParent => (model.install_source_parent.expect("f"))(
                device,
                &endpoint,
                &model_context.source_operation,
            ),
            GroupFunction::BeginModelLoad => {
                let mut out = ModelLoadWorkspacePairRepr {
                    struct_size: 0,
                    load: ModelLoadHandle::NULL,
                    workspace: WorkspaceHandle::NULL,
                };
                (model.begin_model_load.expect("f"))(
                    device,
                    &model_context,
                    &ArtifactRepr::of(identity(9).snapshot_hash, &payload),
                    &model_snapshot,
                    &model_policy,
                    &raw mut out,
                )
            }
            GroupFunction::WriteModelChunk => (model.write_model_chunk.expect("f"))(
                ModelLoadHandle::NULL,
                &model_context,
                0,
                0,
                SliceRepr::of(&payload),
                identity(9).snapshot_hash,
            ),
            GroupFunction::SealModel => {
                let mut out = ModelHandle::NULL;
                (model.seal_model.expect("f"))(
                    ModelLoadHandle::NULL,
                    WorkspaceHandle::NULL,
                    &model_context,
                    &raw mut out,
                )
            }
            GroupFunction::AttachWorkspace => {
                let mut out = WorkspaceHandle::NULL;
                (model.attach_workspace.expect("f"))(
                    ModelHandle::NULL,
                    &model_context,
                    &model_policy,
                    &raw mut out,
                )
            }
            // ABI group 19 (TF-P02-077 Q9): setting a load's tiers is new work.
            GroupFunction::SetWeightTiers => (streaming.set_weight_tiers.expect("f"))(
                ModelLoadHandle::NULL,
                &model_context,
                &tenta_device::plugin::repr::WeightTiersRepr::host_only(1 << 20),
            ),
            // ABI 66 group 46: setting a load's disk directory is new work.
            GroupFunction::SetDiskDirectory => (plugin::disk_directory_table()
                .set_disk_directory
                .expect("f"))(
                ModelLoadHandle::NULL,
                &model_context,
                &tenta_device::plugin::repr::DiskDirectoryRepr::of(env!("CARGO_MANIFEST_DIR"))
                    .expect("an absolute directory"),
            ),
            GroupFunction::StreamingWindowBytes => {
                let mut out = tenta_device::plugin::repr::StreamingWindowRepr {
                    struct_size: 0,
                    slots: 0,
                    unit_bytes: 0,
                    window_bytes: 0,
                    units: 0,
                    resident_bytes: 0,
                };
                (streaming.streaming_window_bytes.expect("f"))(
                    device,
                    &shape,
                    &ArtifactRepr::of(identity(9).snapshot_hash, &payload),
                    2,
                    &raw mut out,
                )
            }
            // ABI group 4 (PM answer Q4): every call that makes or runs an executable is new work.
            GroupFunction::CompileRegion | GroupFunction::LoadRegion => {
                let mut out = tenta_device::plugin::repr::ExecutableHandle::NULL;
                let compile = if function == GroupFunction::CompileRegion {
                    executable.compile_region.expect("f")
                } else {
                    executable.load_region.expect("f")
                };
                compile(device, &ArtifactRepr::NULL, &raw mut out)
            }
            GroupFunction::Bind => (executable.bind.expect("f"))(
                tenta_device::plugin::repr::ExecutableHandle::NULL,
                &bind_info,
            ),
            GroupFunction::PrepareRebind => {
                let mut out = tenta_device::plugin::repr::ExecutableHandle::NULL;
                (executable.prepare_rebind.expect("f"))(
                    tenta_device::plugin::repr::ExecutableHandle::NULL,
                    &bind_info,
                    &raw mut out,
                )
            }
            GroupFunction::PublishRebind => (executable.publish_rebind.expect("f"))(
                tenta_device::plugin::repr::ExecutableHandle::NULL,
                tenta_device::plugin::repr::ExecutableHandle::NULL,
            ),
            GroupFunction::Execute => {
                let execute_info = tenta_device::plugin::api::ExecuteInfoRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::api::ExecuteInfoRepr>(),
                    identity: identity(10),
                    exact_preconditions: SliceRepr::empty(),
                    publication_contracts: SliceRepr::empty(),
                    inputs: SliceRepr::empty(),
                    outputs: SliceRepr::empty(),
                };
                let mut out = tenta_device::plugin::api::ExecuteResultRepr::unwritten();
                (executable.execute.expect("f"))(
                    tenta_device::plugin::repr::ExecutableHandle::NULL,
                    &execute_info,
                    &raw mut out,
                )
            }
            // ABI groups 15 and 16 (TF-P02-077 slice S2): binding, promising, parking, admitting,
            // writing prefix bytes, a batched decode and a store budget are new work.
            GroupFunction::BindModel => (seats.bind_model.expect("f"))(
                tenta_device::plugin::repr::ExecutableHandle::NULL,
                &seat_context,
            ),
            GroupFunction::ReserveSeat => {
                let mut out = tenta_device::plugin::repr::SeatReservationRepr {
                    struct_size: 0,
                    granted: 0,
                    prompt_word: 0,
                    blocks_wanted: 0,
                    blocks_available: 0,
                };
                (seats.reserve_seat.expect("f"))(&seat_context, 16, &raw mut out)
            }
            GroupFunction::ParkPrefix => {
                let mut out = 0_u32;
                (seats.park_prefix.expect("f"))(&prefix_context, &raw mut out)
            }
            GroupFunction::AdmitParkedPrefix
            | GroupFunction::RestorePrefixBytes
            | GroupFunction::GraftPrefixBytes => {
                let mut out = 0_u32;
                let word = match function {
                    GroupFunction::AdmitParkedPrefix => seats.admit_parked_prefix,
                    GroupFunction::RestorePrefixBytes => seats.restore_prefix_bytes,
                    _ => seats.graft_prefix_bytes,
                };
                (word.expect("f"))(&prefix_context, SliceRepr::of(&payload), &raw mut out)
            }
            GroupFunction::DecodeBatched => {
                let steps = [tenta_device::plugin::repr::BatchedStepRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::BatchedStepRepr>(),
                    slot: 0,
                    token: 1,
                    position: 0,
                }];
                let mut presence = [0_u8; 1];
                let mut out = 0_u64;
                (seats.decode_batched.expect("f"))(
                    tenta_device::plugin::repr::ExecutableHandle::NULL,
                    &seat_context,
                    SliceRepr::of(&steps),
                    tenta_device::plugin::repr::MutSliceRepr::of(&mut presence),
                    &raw mut out,
                )
            }
            // ABI group 17 (ADR-0038): a step runs a decode, which is new work.
            GroupFunction::StepRows => {
                let steps = [tenta_device::plugin::repr::BatchedStepRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::BatchedStepRepr>(),
                    slot: 0,
                    token: 1,
                    position: 0,
                }];
                let mut row = [0.0_f32; 1];
                let destinations = [tenta_device::plugin::repr::MutSliceRepr::of(&mut row)];
                let mut presence = [0_u8; 1];
                let mut out = 0_u64;
                (stepper.step_rows.expect("f"))(
                    tenta_device::plugin::repr::ExecutableHandle::NULL,
                    &seat_context,
                    SliceRepr::of(&steps),
                    SliceRepr::of(&destinations),
                    tenta_device::plugin::repr::MutSliceRepr::of(&mut presence),
                    &raw mut out,
                )
            }
            GroupFunction::SetPrefixStoreBudget => {
                (serving.set_prefix_store_budget.expect("f"))(&seat_context, 1 << 20)
            }
            // ABI group 20 (ADR-0043): an encode runs a forward pass, which is new work.
            GroupFunction::Encode => {
                let mut out = 0_u64;
                (encoder.encode.expect("f"))(
                    tenta_device::plugin::repr::ExecutableHandle::NULL,
                    &seat_context,
                    SliceRepr::empty(),
                    SliceRepr::empty(),
                    &raw mut out,
                )
            }
            // ABI group 22: a verify runs a forward pass over proposed tokens, which is new work.
            GroupFunction::VerifyRows => {
                let mut out = 0_u64;
                let tokens = [1_u32];
                let runs = [tenta_device::plugin::repr::VerifyRunRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::VerifyRunRepr>(),
                    slot: 0,
                    reserved: 0,
                    first_position: 0,
                    tokens: SliceRepr::of(&tokens),
                }];
                let mut row = [0.0_f32; 1];
                let rows = [tenta_device::plugin::repr::MutSliceRepr::of(&mut row)];
                (verifier.verify_rows.expect("f"))(
                    tenta_device::plugin::repr::ExecutableHandle::NULL,
                    &seat_context,
                    SliceRepr::of(&runs),
                    SliceRepr::of(&rows),
                    &raw mut out,
                )
            }
            // ABI group 31: a batched prefill runs prompt chunks, which is new work.
            GroupFunction::PrefillRows => {
                let mut out = 0_u64;
                let tokens = [1_u32];
                let chunks = [tenta_device::plugin::repr::PrefillChunkRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::PrefillChunkRepr>(
                    ),
                    slot: 0,
                    decides: 1,
                    first_position: 0,
                    tokens: SliceRepr::of(&tokens),
                    prompt_end: 1,
                }];
                let mut row = [0.0_f32; 1];
                let rows = [tenta_device::plugin::repr::MutSliceRepr::of(&mut row)];
                (batched.prefill_rows.expect("f"))(
                    tenta_device::plugin::repr::ExecutableHandle::NULL,
                    &seat_context,
                    SliceRepr::of(&chunks),
                    SliceRepr::of(&rows),
                    &raw mut out,
                )
            }
            // ABI group 22's drafter words: lending a drafter and drafting are new work.
            GroupFunction::AttachDrafter => {
                (verifier.attach_drafter.expect("f"))(&seat_context, &seat_context)
            }
            GroupFunction::Draft => {
                let mut out = 0_u64;
                let mut proposals = [0_u32; 1];
                (verifier.draft.expect("f"))(
                    tenta_device::plugin::repr::ExecutableHandle::NULL,
                    &seat_context,
                    1,
                    tenta_device::plugin::repr::MutSliceRepr::of(&mut proposals),
                    &raw mut out,
                )
            }
            // ABI group 28: publishing and attaching map blocks, which is new work.
            GroupFunction::PublishPrefix | GroupFunction::AttachPrefix => {
                let share = tenta_device::plugin::repr::PrefixShareRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::PrefixShareRepr>(),
                    security: SECURITY,
                    device_incarnation: device.generation(),
                    model: tenta_device::plugin::repr::ModelHandle::NULL,
                    workspace: tenta_device::plugin::repr::WorkspaceHandle::NULL,
                    slot: 0,
                    scope: 0,
                    handle: 1,
                    positions: 16,
                    owner_tenant: 1,
                    owner_context: 1,
                };
                if function == GroupFunction::PublishPrefix {
                    let mut out = 0_u32;
                    (sharing.publish_prefix.expect("f"))(&share, &raw mut out)
                } else {
                    let mut out = 0_u64;
                    (sharing.attach_prefix.expect("f"))(&share, &raw mut out)
                }
            }
            // ABI group 29: a budget configures the store, which is new work.
            GroupFunction::SetSnapshotBudget => {
                (snapshots.set_snapshot_budget.expect("f"))(&seat_context, 1 << 20)
            }
            // ABI group 30: an import writes blocks into a seat, which is new work.
            GroupFunction::ImportPrefix => {
                let image = tenta_device::plugin::repr::PrefixTransferRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::PrefixTransferRepr>(
                    ),
                    share: tenta_device::plugin::repr::PrefixShareRepr {
                        struct_size: std::mem::size_of::<tenta_device::plugin::repr::PrefixShareRepr>(
                        ),
                        security: SECURITY,
                        device_incarnation: device.generation(),
                        model: tenta_device::plugin::repr::ModelHandle::NULL,
                        workspace: tenta_device::plugin::repr::WorkspaceHandle::NULL,
                        slot: 0,
                        scope: 0,
                        handle: 1,
                        positions: 16,
                        owner_tenant: 1,
                        owner_context: 1,
                    },
                    offset: 0,
                    image_bytes: 4,
                };
                let bytes = [0_u8; 4];
                let mut out = 0_u64;
                (transfer.import_prefix.expect("f"))(&image, SliceRepr::of(&bytes), &raw mut out)
            }
            // ABI group 43: an import writes a seat image into a seat, which is new work.
            GroupFunction::ImportSeat => {
                let image = tenta_device::plugin::repr::SeatImageRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::SeatImageRepr>(),
                    seat: seat_context,
                    start: 0,
                    len: 16,
                    offset: 0,
                    image_bytes: 4,
                    flags: 0,
                    reserved: 0,
                };
                let bytes = [0_u8; 4];
                let mut out = tenta_device::plugin::repr::SeatImageAnswerRepr::UNWRITTEN;
                (seat_image.import_seat.expect("f"))(&image, SliceRepr::of(&bytes), &raw mut out)
            }
            // ABI group 44 (ADR-0069 step 3): a region registered and every enqueued move are new work; the region is
            // whole pages, so only the phase refuses it.
            GroupFunction::RegisterRegion => {
                let page = executor::transfer_async_words::TRANSFER_PAGE_BYTES;
                let mut bytes = vec![0_u8; 2 * page];
                let at = bytes.as_ptr().align_offset(page);
                let region = tenta_device::plugin::repr::MutSliceRepr {
                    ptr: bytes[at..].as_mut_ptr(),
                    len: page,
                };
                let mut out = 0_u64;
                (moves.register_region.expect("f"))(&seat_context, region, &raw mut out)
            }
            GroupFunction::EnqueueExportPrefix | GroupFunction::EnqueueImportPrefix => {
                let image = tenta_device::plugin::repr::PrefixTransferRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::PrefixTransferRepr>(
                    ),
                    share: tenta_device::plugin::repr::PrefixShareRepr {
                        struct_size: std::mem::size_of::<tenta_device::plugin::repr::PrefixShareRepr>(
                        ),
                        security: SECURITY,
                        device_incarnation: device.generation(),
                        model: tenta_device::plugin::repr::ModelHandle::NULL,
                        workspace: tenta_device::plugin::repr::WorkspaceHandle::NULL,
                        slot: 0,
                        scope: 0,
                        handle: 1,
                        positions: 16,
                        owner_tenant: 1,
                        owner_context: 1,
                    },
                    offset: 0,
                    image_bytes: 4,
                };
                let segments: [tenta_device::plugin::repr::TransferSegmentRepr; 0] = [];
                let enqueue = if function == GroupFunction::EnqueueExportPrefix {
                    moves.enqueue_export_prefix
                } else {
                    moves.enqueue_import_prefix
                };
                (enqueue.expect("f"))(&image, SliceRepr::of(&segments), 1)
            }
            GroupFunction::EnqueueExportSeat | GroupFunction::EnqueueImportSeat => {
                let image = tenta_device::plugin::repr::SeatImageRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::SeatImageRepr>(),
                    seat: seat_context,
                    start: 0,
                    len: 16,
                    offset: 0,
                    image_bytes: 4,
                    flags: 0,
                    reserved: 0,
                };
                let segments: [tenta_device::plugin::repr::TransferSegmentRepr; 0] = [];
                let enqueue = if function == GroupFunction::EnqueueExportSeat {
                    moves.enqueue_export_seat
                } else {
                    moves.enqueue_import_seat
                };
                (enqueue.expect("f"))(&image, SliceRepr::of(&segments), 1)
            }
            // ABI group 32 (ADR-0060): a window encoded into a seat is new work.
            GroupFunction::EncodeFeatures => {
                let values = [0.0_f32; 1];
                let window = tenta_device::plugin::repr::FeatureWindowRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::FeatureWindowRepr>(
                    ),
                    bins: 1,
                    frames: 1,
                    frames_data: SliceRepr::of(&values),
                    flags: 0,
                    grid_width: 0,
                    grid_height: 0,
                };
                let mut out = 0_u64;
                (speech.encode_features.expect("f"))(
                    tenta_device::plugin::repr::ExecutableHandle::NULL,
                    &seat_context,
                    &window,
                    &raw mut out,
                )
            }
            // ABI group 24 (ADR-0050): a plan shapes a load, which is new work.
            GroupFunction::SetPrecisionPlan => {
                let plan = [tenta_device::plugin::repr::PrecisionRoleRepr::request(
                    tenta_device::plugin::repr::precision_role::KV_CACHE_KEY,
                    tenta_device::plugin::repr::PrecisionRoleRepr::PREFERRED,
                    tenta_device::plugin::repr::PrecisionRoleRepr::NATIVE,
                    [0; 4],
                )];
                let mut answered = [tenta_device::plugin::repr::PrecisionRoleRepr::UNWRITTEN];
                let mut arena = 0_u64;
                (precision.set_precision_plan.expect("f"))(
                    ModelLoadHandle::NULL,
                    &model_context,
                    SliceRepr::of(&plan),
                    tenta_device::plugin::repr::MutSliceRepr::of(&mut answered),
                    &raw mut arena,
                )
            }
            // ABI group 34 (ADR-0013 amendment of 2026-11-01): a synthesis runs a voice, which is new work.
            GroupFunction::Synthesize => {
                let ids = [1_u32];
                let request = tenta_device::plugin::repr::SynthesisRequestRepr {
                    struct_size: std::mem::size_of::<
                        tenta_device::plugin::repr::SynthesisRequestRepr,
                    >(),
                    ids: SliceRepr::of(&ids),
                    noise_scale: 0.0,
                    length_scale: 1.0,
                    noise_w: 0.0,
                    reserved: 0,
                    seed: 0,
                };
                let mut out_samples = [0.0_f32; 1];
                let mut written = 0_u64;
                (synthesis.synthesize.expect("f"))(
                    ModelHandle::NULL,
                    &model_context,
                    &request,
                    tenta_device::plugin::repr::MutSliceRepr::of(&mut out_samples),
                    &raw mut written,
                )
            }
            // ABI group 21 (ADR-0045): a graph load is new work.
            GroupFunction::BeginGraphLoad => (graphs.begin_graph_load.expect("f"))(
                device,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            ),
            GroupFunction::RunGraph => (graphs.run_graph.expect("f"))(
                &seat_context,
                SliceRepr::empty(),
                std::ptr::null_mut(),
            ),
            // ABI 67 group 47: a graph call in flight is new work.
            GroupFunction::EnqueueGraph => (plugin::tensor_graph_async_table()
                .enqueue_graph
                .expect("f"))(
                &seat_context, SliceRepr::empty(), 1
            ),
            // ABI group 33 (ADR-0063): a greedy step, chunk or verify run is new work.
            GroupFunction::StepGreedy => {
                let steps = [tenta_device::plugin::repr::BatchedStepRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::BatchedStepRepr>(),
                    slot: 0,
                    token: 1,
                    position: 0,
                }];
                let flags = [0_u8];
                let mut row = [0.0_f32; 1];
                let destinations = [tenta_device::plugin::repr::MutSliceRepr::of(&mut row)];
                let mut presence = [0_u8; 1];
                let mut out = 0_u64;
                (greedy.step_greedy.expect("f"))(
                    tenta_device::plugin::repr::ExecutableHandle::NULL,
                    &seat_context,
                    SliceRepr::of(&steps),
                    SliceRepr::of(&flags),
                    SliceRepr::of(&destinations),
                    tenta_device::plugin::repr::MutSliceRepr::empty(),
                    tenta_device::plugin::repr::MutSliceRepr::of(&mut presence),
                    &raw mut out,
                )
            }
            GroupFunction::PrefillGreedy => {
                let mut out = 0_u64;
                let tokens = [1_u32];
                let chunks = [tenta_device::plugin::repr::PrefillChunkRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::PrefillChunkRepr>(
                    ),
                    slot: 0,
                    decides: 1,
                    first_position: 0,
                    tokens: SliceRepr::of(&tokens),
                    prompt_end: 1,
                }];
                let flags = [0_u8];
                let mut row = [0.0_f32; 1];
                let rows = [tenta_device::plugin::repr::MutSliceRepr::of(&mut row)];
                (greedy.prefill_greedy.expect("f"))(
                    tenta_device::plugin::repr::ExecutableHandle::NULL,
                    &seat_context,
                    SliceRepr::of(&chunks),
                    SliceRepr::of(&flags),
                    SliceRepr::of(&rows),
                    tenta_device::plugin::repr::MutSliceRepr::empty(),
                    &raw mut out,
                )
            }
            GroupFunction::VerifyGreedy => {
                let mut out = 0_u64;
                let tokens = [1_u32];
                let runs = [tenta_device::plugin::repr::VerifyRunRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::VerifyRunRepr>(),
                    slot: 0,
                    reserved: 0,
                    first_position: 0,
                    tokens: SliceRepr::of(&tokens),
                }];
                let flags = [0_u8];
                let mut row = [0.0_f32; 1];
                let rows = [tenta_device::plugin::repr::MutSliceRepr::of(&mut row)];
                (greedy.verify_greedy.expect("f"))(
                    tenta_device::plugin::repr::ExecutableHandle::NULL,
                    &seat_context,
                    SliceRepr::of(&runs),
                    SliceRepr::of(&flags),
                    SliceRepr::of(&rows),
                    tenta_device::plugin::repr::MutSliceRepr::empty(),
                    &raw mut out,
                )
            }
            // ABI group 42 (ADR-0013 amendment of 2026-11-10): a sampled step or verify run is new
            // work.
            GroupFunction::StepSampled => {
                let steps = [tenta_device::plugin::repr::BatchedStepRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::BatchedStepRepr>(),
                    slot: 0,
                    token: 1,
                    position: 0,
                }];
                let kinds = [0_u8];
                let params = [tenta_device::plugin::repr::SamplingParamsRepr::default()];
                let mut row = [0.0_f32; 1];
                let destinations = [tenta_device::plugin::repr::MutSliceRepr::of(&mut row)];
                let mut presence = [0_u8; 1];
                let mut out = 0_u64;
                (sampled_rows.step_sampled.expect("f"))(
                    tenta_device::plugin::repr::ExecutableHandle::NULL,
                    &seat_context,
                    SliceRepr::of(&steps),
                    SliceRepr::of(&kinds),
                    SliceRepr::of(&params),
                    SliceRepr::of(&destinations),
                    tenta_device::plugin::repr::MutSliceRepr::empty(),
                    tenta_device::plugin::repr::MutSliceRepr::empty(),
                    tenta_device::plugin::repr::MutSliceRepr::of(&mut presence),
                    &raw mut out,
                )
            }
            GroupFunction::VerifySampled => {
                let mut out = 0_u64;
                let tokens = [1_u32];
                let runs = [tenta_device::plugin::repr::VerifyRunRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::VerifyRunRepr>(),
                    slot: 0,
                    reserved: 0,
                    first_position: 0,
                    tokens: SliceRepr::of(&tokens),
                }];
                let kinds = [0_u8];
                let params = [tenta_device::plugin::repr::SamplingParamsRepr::default()];
                let mut row = [0.0_f32; 1];
                let rows = [tenta_device::plugin::repr::MutSliceRepr::of(&mut row)];
                (sampled_rows.verify_sampled.expect("f"))(
                    tenta_device::plugin::repr::ExecutableHandle::NULL,
                    &seat_context,
                    SliceRepr::of(&runs),
                    SliceRepr::of(&kinds),
                    SliceRepr::of(&params),
                    SliceRepr::of(&rows),
                    tenta_device::plugin::repr::MutSliceRepr::empty(),
                    tenta_device::plugin::repr::MutSliceRepr::empty(),
                    &raw mut out,
                )
            }
            // ABI group 36 (ADR-0013 amendment of 2026-11-01): pairing a tower is new work.
            GroupFunction::AttachTower => {
                (tower_attachment.attach_tower.expect("f"))(&seat_context, &seat_context)
            }
            // ABI group 37 (ADR-0013 amendment): a weights share is new work.
            GroupFunction::ShareGraphWeights => (shared_weights.share_graph_weights.expect("f"))(
                tenta_device::plugin::repr::ModelLoadHandle::NULL,
                ModelHandle::NULL,
                &model_context,
            ),
            // ABI group 38 (ADR-0013 amendment of 2026-11-03): taking a seat is new work.
            GroupFunction::AcquireSeat => {
                let mut taken = tenta_device::plugin::repr::SeatAcquireRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::SeatAcquireRepr>(),
                    seat: 0,
                    exhausted: 0,
                };
                (seat_lifecycle.acquire_seat.expect("f"))(&seat_context, &raw mut taken)
            }
            // ABI group 35 (ADR-0064): a step or an encode enqueued is new work.
            GroupFunction::EnqueueStepRows => {
                let steps = [tenta_device::plugin::repr::BatchedStepRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::BatchedStepRepr>(),
                    slot: 0,
                    token: 1,
                    position: 0,
                }];
                (asynchronous.enqueue_step_rows.expect("f"))(
                    tenta_device::plugin::repr::ExecutableHandle::NULL,
                    &seat_context,
                    SliceRepr::of(&steps),
                    1,
                )
            }
            GroupFunction::EnqueueEncodeFeatures => {
                let values = [0.0_f32; 1];
                let window = tenta_device::plugin::repr::FeatureWindowRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::FeatureWindowRepr>(
                    ),
                    bins: 1,
                    frames: 1,
                    frames_data: SliceRepr::of(&values),
                    flags: 0,
                    grid_width: 0,
                    grid_height: 0,
                };
                (asynchronous.enqueue_encode_features.expect("f"))(
                    tenta_device::plugin::repr::ExecutableHandle::NULL,
                    &seat_context,
                    &window,
                    1,
                )
            }
            // ABI group 41: a chained round enqueued, greedy or with sampled picks, is new work.
            GroupFunction::EnqueueStepGreedy | GroupFunction::EnqueueStepPicks => {
                let steps = [tenta_device::plugin::repr::ChainedStepRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::ChainedStepRepr>(),
                    slot: 0,
                    token: 1,
                    position: 0,
                    token_source: 0,
                    reserved: 0,
                }];
                if function == GroupFunction::EnqueueStepGreedy {
                    (chained.enqueue_step_greedy.expect("f"))(
                        tenta_device::plugin::repr::ExecutableHandle::NULL,
                        &seat_context,
                        SliceRepr::of(&steps),
                        1,
                    )
                } else {
                    let kinds = [1_u8];
                    let params = [tenta_device::plugin::repr::SamplingParamsRepr {
                        temperature: 1.0,
                        top_p: 1.0,
                        top_k: 0,
                        soft_cap: 0.0,
                        seed: 1,
                        position: 0,
                    }];
                    (chained.enqueue_step_picks.expect("f"))(
                        tenta_device::plugin::repr::ExecutableHandle::NULL,
                        &seat_context,
                        SliceRepr::of(&steps),
                        SliceRepr::of(&kinds),
                        SliceRepr::of(&params),
                        1,
                    )
                }
            }
            // ABI group 48: a seat's prompt chunks in one word are new work.
            GroupFunction::PrefillChunkRun => {
                let mut completed = 0_u64;
                let tokens = [1_u32];
                let chunks = [tenta_device::plugin::repr::PrefillChunkRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::PrefillChunkRepr>(
                    ),
                    slot: 0,
                    decides: 1,
                    first_position: 0,
                    tokens: SliceRepr::of(&tokens),
                    prompt_end: 1,
                }];
                let mut row = [0.0_f32; 1];
                let rows = [tenta_device::plugin::repr::MutSliceRepr::of(&mut row)];
                (chunk_run.prefill_chunk_run.expect("f"))(
                    tenta_device::plugin::repr::ExecutableHandle::NULL,
                    &seat_context,
                    SliceRepr::of(&chunks),
                    SliceRepr::of(&rows),
                    &raw mut completed,
                )
            }
            // ABI group 50: a step's side rows are its input, staged before it or behind it.
            GroupFunction::StageSideRows | GroupFunction::StageSideRowsBehind => {
                let steps = [tenta_device::plugin::repr::BatchedStepRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::BatchedStepRepr>(),
                    slot: 0,
                    token: 1,
                    position: 0,
                }];
                let bytes = [0_u8; 1];
                let staged = tenta_device::plugin::repr::StepSideRowsRepr {
                    struct_size: std::mem::size_of::<tenta_device::plugin::repr::StepSideRowsRepr>(
                    ),
                    rows: SliceRepr::of(&steps),
                    bytes: SliceRepr::of(&bytes),
                    heads: 1,
                    row_bytes: 1,
                };
                if function == GroupFunction::StageSideRows {
                    (side_rows.stage_side_rows.expect("f"))(&seat_context, &staged)
                } else {
                    (side_rows.stage_side_rows_behind.expect("f"))(&seat_context, 1, &staged)
                }
            }
            // ABI group 51: a reference, a prompt and a patch are new work, each refused before its rows are read.
            GroupFunction::EncodeReference => {
                let samples = [0.0_f32; 1];
                let mut latents = [0.0_f32; 1];
                let mut patches = 0_u64;
                (speech_patches.encode_reference.expect("f"))(
                    ModelHandle::NULL,
                    &model_context,
                    SliceRepr::of(&samples),
                    tenta_device::plugin::repr::MutSliceRepr::of(&mut latents),
                    &raw mut patches,
                )
            }
            GroupFunction::PrefillSpeech => (speech_patches.prefill_speech.expect("f"))(
                tenta_device::plugin::repr::ExecutableHandle::NULL,
                &seat_context,
                SliceRepr::empty(),
                tenta_device::plugin::repr::MutSliceRepr::empty(),
            ),
            GroupFunction::StepSpeechRows => (speech_patches.step_speech_rows.expect("f"))(
                tenta_device::plugin::repr::ExecutableHandle::NULL,
                &seat_context,
                SliceRepr::empty(),
                SliceRepr::empty(),
                tenta_device::plugin::repr::MutSliceRepr::empty(),
            ),
            other => panic!("{other} is offered new work this test does not drive"),
        }
    };
    let mut driven = Vec::new();
    for entry in PLUGIN_FUNCTION_GROUPS {
        if !tables.offers(entry.group()).expect("valid tables") {
            continue;
        }
        for function in entry.functions() {
            if tables.present(*function).expect("valid tables") == Some(true)
                && function.draining_admission() == DrainingAdmission::NewWork
            {
                assert_eq!(
                    call(*function),
                    Status::DRAINING,
                    "{function} served while draining"
                );
                driven.push(*function);
            }
        }
    }
    for function in [
        GroupFunction::Alloc,
        GroupFunction::Submit,
        GroupFunction::OpenDevice,
        GroupFunction::BeginModelLoad,
        GroupFunction::WriteModelChunk,
        GroupFunction::CompileRegion,
        GroupFunction::Execute,
        GroupFunction::Encode,
    ] {
        assert!(
            driven.contains(&function),
            "{function} is not classed new work"
        );
    }
    let mut health = tenta_device::plugin::api::HealthRepr {
        struct_size: 0,
        healthy: 1,
        incarnation: 0,
        reset_count: 0,
    };
    assert_eq!(
        (telemetry.health.expect("health"))(device, &raw mut health),
        Status::OK
    );
    assert_eq!(
        health.healthy, 0,
        "a draining backend reports itself unhealthy"
    );
    // What ends the wait is served.
    assert_eq!((queues.wait_event.expect("wait"))(event, 0), Status::OK);
    assert_eq!((memory.free.expect("free"))(device, allocation), Status::OK);
    assert_eq!((queues.destroy_queue.expect("destroy"))(queue), Status::OK);
    assert_eq!(set_phase(backend, LifecyclePhase::Quiesced), Status::OK);
    executor::reset();
}

/// **The lifecycle goes in order and a quiesce waits for what is held**: `Active` and phases out of
/// order are refused; `Quiesced` is `BUSY` while a request — and the state read leases it pinned —
/// is outstanding, and served once `wait_event` retired them; `Released` then `Detached` follow.
///
/// **Mutation.** Release a submission's leases before its request is retired, let a quiesce pass
/// with a held request, or take a phase out of order: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_lifecycle_goes_in_order_and_a_quiesce_waits_for_held_work() {
    use tenta_device::plugin::lifecycle::LifecyclePhase;
    let _turn = turn();
    let (backend, device) = raw_opened();
    let queue = raw_queue(device);
    let leases = [41_u64, 42];
    let mut pinned = identity(7);
    pinned.state_read_lease_ids = SliceRepr::of(&leases);
    let (submitted, event) = raw_submit(queue, &pinned);
    assert_eq!(submitted, Status::OK);
    assert_eq!(executor::backend().held(ActiveResource::Request), 1);
    assert_eq!(
        executor::backend().held(ActiveResource::Lease),
        2,
        "pinned for the request"
    );
    for phase in [
        LifecyclePhase::Active,
        LifecyclePhase::Quiesced,
        LifecyclePhase::Released,
        LifecyclePhase::Detached,
    ] {
        assert_eq!(
            set_phase(backend, phase),
            Status::INVALID,
            "{phase} from Active"
        );
    }
    assert_eq!(set_phase(backend, LifecyclePhase::Draining), Status::OK);
    assert_eq!(
        set_phase(backend, LifecyclePhase::Quiesced),
        Status::BUSY,
        "a request is held"
    );
    assert_eq!(
        set_phase(backend, LifecyclePhase::Detached),
        Status::INVALID
    );
    assert_eq!(
        (plugin::queues_table().wait_event.expect("wait"))(event, 0),
        Status::OK
    );
    assert_eq!(executor::backend().held(ActiveResource::Request), 0);
    assert_eq!(executor::backend().held(ActiveResource::Lease), 0);
    assert_eq!(set_phase(backend, LifecyclePhase::Quiesced), Status::OK);
    assert_eq!(
        set_phase(backend, LifecyclePhase::Detached),
        Status::INVALID,
        "before Released"
    );
    assert_eq!(set_phase(backend, LifecyclePhase::Released), Status::OK);
    assert_eq!(set_phase(backend, LifecyclePhase::Detached), Status::OK);
    executor::reset();
}

/// **The plugin's own identity checks**, reached below the host: a submission with the wrong
/// struct size or no intent is `INVALID`, one under another security context or tenant is
/// `DENIED`; a device opened under a zero context or tenant is `DENIED`.
///
/// **Mutation.** Drop `admit_identity` from `submit`, or the zero-envelope check from
/// `open_device`: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_plugin_checks_identities_itself() {
    let _turn = turn();
    let (backend, device) = raw_opened();
    let queue = raw_queue(device);
    let mut sized = identity(7);
    sized.struct_size += 8;
    let mut no_intent = identity(7);
    no_intent.submission_intent = 0;
    let mut context = identity(7);
    context.security.security_context += 1;
    let mut tenant = identity(7);
    tenant.security.tenant += 1;
    for (case, submitted, expected) in [
        ("struct size", sized, Status::INVALID),
        ("no intent", no_intent, Status::INVALID),
        ("security context", context, Status::DENIED),
        ("tenant", tenant, Status::DENIED),
    ] {
        assert_eq!(raw_submit(queue, &submitted).0, expected, "{case}");
    }
    assert_eq!(
        executor::backend().held(ActiveResource::Request),
        0,
        "nothing ran"
    );
    let physical = hosting::default_physical_device().expect("the M4");
    let open = plugin::core_table().open_device.expect("open");
    for envelope in [
        SecurityEnvelope {
            security_context: 0,
            ..SECURITY
        },
        SecurityEnvelope {
            tenant: 0,
            ..SECURITY
        },
    ] {
        let mut out = DeviceHandle::NULL;
        assert_eq!(
            open(backend, physical, &envelope, &raw mut out),
            Status::DENIED,
            "{envelope:?}"
        );
    }
    executor::reset();
}

/// **One device list per process, lent and given back once each**: two backends lend the same
/// buffer; `destroy` is `BUSY` while a list is lent; a give-back with nothing lent is `INVALID`.
///
/// **Mutation.** Let `destroy` ignore a lent list, count a give-back below zero, or rebuild the
/// list on `create`: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn device_lists_are_lent_once_and_given_back_once() {
    let _turn = turn();
    let core = plugin::core_table();
    let (backend, _device) = raw_opened();
    let probe = core.probe.expect("probe");
    let free = core.free_device_list.expect("free");
    let mut list = tenta_device::plugin::api::DeviceListRepr {
        devices: SliceRepr::empty(),
    };
    assert_eq!(probe(backend, &raw mut list), Status::OK);
    assert_eq!(list.devices.len, 1);
    let first = list.devices.ptr;
    assert_eq!(
        (core.destroy.expect("destroy"))(backend),
        Status::BUSY,
        "a list is still lent"
    );
    assert_eq!(free(backend, list), Status::OK);
    assert_eq!(free(backend, list), Status::INVALID, "nothing is lent");
    executor::reset();
    let (backend, _device) = raw_opened();
    assert_eq!(probe(backend, &raw mut list), Status::OK);
    assert_eq!(list.devices.ptr, first, "one buffer for the process");
    assert_eq!(free(backend, list), Status::OK);
    executor::reset();
}

/// **The headroom is the kernel's free target, in bytes**: `vm.vm_page_free_target` pages as the
/// `sysctl` tool reads it, times the page — a whole number of granules and at least one. It is
/// the same target the control room keeps back from the reclaimable pages (ADR-0039 amendment of
/// 2026-10-09), so the report and the room never name two different reserves.
///
/// The report is answered only after the backend's first resident-control preparation, so before
/// that amendment this test was refused `BUSY` whenever file cache held the free list at the
/// target; the headroom contract itself is unchanged.
#[test]
#[ignore = "opens the Metal device"]
fn the_headroom_is_the_kernels_free_target_in_bytes() {
    let _turn = turn();
    let mut adapter = hosting::in_process_adapter(1).expect("adapter");
    let (backend, device, _) = opened(&mut adapter);
    let report = adapter.placement_capabilities(device).expect("a report");
    let output = std::process::Command::new("sysctl")
        .args(["-n", "vm.vm_page_free_target"])
        .output()
        .expect("sysctl runs");
    let pages: u64 = String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse()
        .expect("a page count");
    assert_eq!(report.driver_headroom, pages * report.allocation_granule);
    let counts = platform::os_page_counts().expect("the kernel's counters");
    assert_eq!(
        report.driver_headroom,
        counts.free_target * report.allocation_granule,
        "the control room keeps back the same target"
    );
    assert_eq!(report.driver_headroom % report.allocation_granule, 0);
    assert!(report.driver_headroom >= report.allocation_granule);
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
}

#[test]
#[ignore = "opens the Metal device"]
fn retiring_one_backend_preserves_the_other_devices_bytes() {
    let _turn = turn();
    let physical = hosting::default_physical_device().expect("the M4");
    let info = BackendCreateInfo {
        struct_size: std::mem::size_of::<BackendCreateInfo>(),
        abi_version: PLUGIN_ABI_VERSION,
        generation: 1,
        security: SECURITY,
    };
    let mut state = executor::backend();
    let first = state.create(&info).expect("first backend");
    let second = state.create(&info).expect("second backend");
    state.probe(first).expect("first borrowed list");
    assert!(
        state.free_device_list(second).is_err(),
        "a different backend returned the list"
    );
    assert_eq!(
        state.destroy(first).expect_err("its list is held").status(),
        Status::BUSY
    );
    state.free_device_list(first).expect("first list returned");
    let first_device = state
        .open_device(first, physical, SECURITY)
        .expect("first device");
    let second_device = state
        .open_device(second, physical, SECURITY)
        .expect("second device");
    let allocation = state
        .alloc(second_device, 16_384)
        .expect("second allocation");
    let bytes = [19_u8, 23, 31, 47];
    let event = state
        .copy_from_host(second_device, allocation, 0, &bytes)
        .expect("written");
    state.wait_event(event).expect("write completed");
    assert_eq!(
        state
            .destroy(first)
            .expect_err("its device is held")
            .status(),
        Status::BUSY
    );
    state
        .close_device(first_device)
        .expect("first device closed");
    state.destroy(first).expect("first backend retired");
    let mut copied = [0_u8; 4];
    let event = state
        .copy_to_host(second_device, allocation, 0, &mut copied)
        .expect("read survivor");
    state.wait_event(event).expect("read completed");
    assert_eq!(copied, bytes);
    state
        .free(second_device, allocation)
        .expect("surviving bytes freed");
    state
        .close_device(second_device)
        .expect("second device closed");
    state.destroy(second).expect("second backend retired");
}

/// One `vm_stat` line's page count, by its label.
fn vm_stat_pages(output: &str, label: &str) -> u64 {
    output
        .lines()
        .find_map(|line| line.strip_prefix(label))
        .and_then(|rest| rest.trim().trim_end_matches('.').parse().ok())
        .unwrap_or_else(|| panic!("vm_stat reports no {label:?}"))
}

/// **The control room's counters are the ones `vm_stat` names** (ADR-0039 amendment of
/// 2026-10-09): `pageable_external` is `vm_stat`'s "File-backed pages" and `free` its "Pages
/// free", each within the movement between two readings taken around the tool plus a small
/// tolerance.
///
/// **Mutation.** Read `vm.page_pageable_internal_count` or `vm.page_inactive_count` for the
/// file-backed pages: the comparison fails.
#[test]
#[ignore = "requires the Apple GPU; compares the kernel counters with the vm_stat tool"]
fn the_control_room_counters_are_the_ones_vm_stat_reports() {
    const TOLERANCE: u64 = 2_000;
    // On Darwin 27 (M5 Max, 128 GB) `vm_stat` reports "Pages free" a steady offset above
    // `vm.page_free_count`, while "File-backed pages" agrees to the page: about 15,000 pages
    // (240 MB) when this was written on 2026-10-20; on macOS 27.0.1 (26A434) on 2026-12-03 it read
    // 27,359 with 3.35 million pages free, 26,601 to 26,645 with about 12,600 free (the speculative
    // count 9,818) and 26,748 to 27,129 with 27,000 to 31,000 free (speculative 3,220), so it is an
    // offset of the tool's, not outside load. The
    // counter is the conservative side (the room it gives is the smaller), so the free reading
    // may sit above the counters by this much, never below them.
    const FREE_EXCESS: u64 = 32_000;
    let within = |label: &str, seen: u64, first: u64, second: u64, excess: u64| {
        let (low, high) = (first.min(second), first.max(second));
        assert!(
            seen + TOLERANCE >= low && seen <= high + TOLERANCE + excess,
            "{label}: vm_stat {seen}, counters {first}..{second}"
        );
    };
    for _ in 0..3 {
        let first = platform::os_page_counts().expect("the kernel's counters");
        let output = std::process::Command::new("vm_stat")
            .output()
            .expect("vm_stat runs");
        let second = platform::os_page_counts().expect("the kernel's counters");
        let text = String::from_utf8_lossy(&output.stdout);
        let file_backed = vm_stat_pages(&text, "File-backed pages:");
        let free = vm_stat_pages(&text, "Pages free:");
        eprintln!(
            "file_backed vm_stat={file_backed} counters={}..{}; free vm_stat={free} counters={}..{}",
            first.pageable_external, second.pageable_external, first.free, second.free
        );
        within(
            "file-backed",
            file_backed,
            first.pageable_external,
            second.pageable_external,
            0,
        );
        within("free", free, first.free, second.free, FREE_EXCESS);
    }
}

/// **The refusal-reason group answers for the opened device** (ABI 42, group 39): a device that has refused nothing answers an admitted
/// record with code `NONE` and no text.
#[test]
#[ignore = "opens the Metal device"]
fn the_opened_device_answers_a_refusal_reason_of_none() {
    let _turn = turn();
    let mut adapter = hosting::in_process_adapter(1).expect("adapter");
    let (backend, device, _) = opened(&mut adapter);
    let record = adapter.refusal_reason(device).expect("a record");
    assert_eq!(record.admit(), Ok(()));
    assert_eq!(
        (record.code, record.detail_len),
        (tenta_device::plugin::repr::RefusalReasonRepr::NONE, 0)
    );
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
}
