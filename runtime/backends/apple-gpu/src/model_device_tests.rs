// =============================================================================
// File: model_device_tests.rs
// Description: ABI group 13 on the Metal device, through the adapter the core hosts a plugin
//              with: the arena charged at begin and given back on abort, on a poisoning refusal
//              and on a refused seal; profiles and arenas this backend cannot serve refused before
//              anything is allocated; a device held open by a load.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu model_device -- --include-ignored
// =============================================================================

//! The manifests here are synthetic (one weights tensor, one constants tensor, under the dense
//! profile), so no load here can seal: the seal decodes ADR-0016's per-model metadata, which only
//! a real model has. The `model-load` example loads and seals a real model through the same path.

use std::sync::{MutexGuard, PoisonError};

use crate::device::MetalDevice;
use crate::device_tests::DEVICE;
use crate::executor;
use crate::hosting;
use crate::model_load_tests::{
    DENSE, LEAF, a_manifest, a_manifest_spanning, a_snapshot, flat_hash, leaf_bytes, reference,
    repr, write_hash,
};
use tenta_device::plugin::api::BackendCreateInfo;
use tenta_device::plugin::error::PluginRefusal;
use tenta_device::plugin::hosting::{
    BackendAdapter, InProcessAdapter, SourceModelBeginReply, SourceParentInstallReply,
    TrustedModelTransport,
};
use tenta_device::plugin::registry::AdapterRegistry;
use tenta_device::plugin::repr::{
    BackendHandle, DeviceHandle, ModelLoadContextRepr, ModelLoadWorkspacePairRepr,
    SecurityEnvelope, SourceOperationContext, SourceParentEndpoint, SourceParentReply,
    SourceParentRequest, WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_execution_artifact::{COMPONENT_CONSTANTS, COMPONENT_WEIGHTS, ExecutionManifest};

const SECURITY: SecurityEnvelope = SecurityEnvelope {
    security_context: 11,
    tenant: 23,
};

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

fn source(row: u64) -> SourceOperationContext {
    SourceOperationContext {
        struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
        revision: 1,
        reserved: 0,
        endpoint_id: 1,
        parent_incarnation: 1,
        row_id: row,
        row_incarnation: row,
        transport_incarnation: 1,
        operation_nonce: row,
    }
}

extern "C" fn never_called(
    _context: *mut core::ffi::c_void,
    _request: *const SourceParentRequest,
    _reply: *mut SourceParentReply,
) -> Status {
    Status::INVALID
}

/// An adapter over this backend's tables, a device opened on it, and a source parent installed.
fn opened() -> (InProcessAdapter, BackendHandle, DeviceHandle) {
    let admitted = hosting::register(&mut AdapterRegistry::new(), &crate::plugin::tables())
        .expect("registers");
    let mut adapter = hosting::in_process_adapter(admitted.generation()).expect("adapter");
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
    // A static, so the endpoint's context outlives every call that could reach it.
    static PARENT: u8 = 1;
    let endpoint = SourceParentEndpoint {
        struct_size: std::mem::size_of::<SourceParentEndpoint>(),
        revision: 1,
        reserved: 0,
        context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
        callback: Some(never_called),
    };
    let installation = SourceOperationContext {
        row_id: 0,
        row_incarnation: 0,
        operation_nonce: 0,
        ..source(1)
    };
    let mut reply: Option<SourceParentInstallReply> = None;
    adapter
        .install_source_parent(device, &endpoint, &installation, &mut reply)
        .expect("installed");
    (adapter, backend, device)
}

fn context(device: DeviceHandle, row: u64) -> ModelLoadContextRepr {
    ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: SECURITY,
        device_incarnation: device.generation(),
        source_operation: source(row),
    }
}

fn policy() -> WorkspacePolicyRepr {
    WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 1,
        seats_reserved: 0,
        selected_context: 512,
        prefill_chunk_tokens: 64,
    }
}

fn begin(
    adapter: &mut InProcessAdapter,
    device: DeviceHandle,
    manifest: &ExecutionManifest,
    profile: &str,
    row: u64,
) -> Result<ModelLoadWorkspacePairRepr, PluginRefusal> {
    let mut reply: Option<SourceModelBeginReply> = None;
    adapter.begin_model_load(
        device,
        &context(device, row),
        &manifest.encode().expect("encoded"),
        repr(&manifest.content_address().expect("an address")),
        &a_snapshot(manifest, profile),
        &policy(),
        &mut reply,
    )
}

/// The device's own allocation count, read through a second handle on the same `MTLDevice`.
fn counted(counter: &MetalDevice) -> u64 {
    counter.device_allocated_bytes() as u64
}

fn page() -> u64 {
    crate::platform::page_bytes().expect("a page")
}

/// **The arena is charged at begin, in whole pages, before any chunk, and given back on abort**:
/// the device's own counter moves by exactly the page-rounded arena and returns.
///
/// **Mutation.** Allocate the arena at the first write instead of at begin, or keep it after an
/// abort: one of the two counter comparisons fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_arena_is_charged_at_begin_and_given_back_on_abort() {
    let _turn = turn();
    let counter = MetalDevice::open_default().expect("the M4");
    let (mut adapter, backend, device) = opened();
    let weights = leaf_bytes(3 * LEAF + 100, 1);
    let constants = leaf_bytes(64, 2);
    let manifest = a_manifest(DENSE, &weights, &constants);
    let arena = (weights.len() as u64).div_ceil(256) * 256 + constants.len() as u64;
    let before = counted(&counter);
    let pair = begin(&mut adapter, device, &manifest, DENSE, 2).expect("begun");
    assert_eq!(counted(&counter) - before, arena.div_ceil(page()) * page());
    assert_eq!(executor::backend().model_records(), (1, 0, 1));
    adapter
        .abort_model_load(pair.load, pair.workspace, &context(device, 2))
        .expect("aborted");
    assert_eq!(counted(&counter), before, "the arena is given back");
    assert_eq!(executor::backend().model_records(), (0, 0, 1));
    adapter
        .abort_model_load(pair.load, pair.workspace, &context(device, 2))
        .expect("stable abort");
    adapter
        .release_workspace(pair.workspace, &context(device, 2))
        .expect("independent workspace release");
    assert_eq!(executor::backend().model_records(), (0, 0, 0));
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
}

/// **The quota counts owned slots, shared by every device front**: 1024 aborted loads whose
/// workspaces are still held fill it, and Begin 1025 is refused before any arena effect. A device
/// close retires only that device's records.
///
/// **Mutation.** Treat an aborted load with a held workspace as reclaimable, or let Begin allocate
/// its arena before admitting a slot: the quota+1 refusal or the counter comparison fails.
#[test]
#[ignore = "opens the Metal device"]
fn acknowledgement_quota_is_shared_and_a_device_close_retires_only_its_owners() {
    let _turn = turn();
    let counter = MetalDevice::open_default().expect("the M4");
    let (mut adapter, backend, first) = opened();
    let second = adapter
        .open_device(
            backend,
            hosting::default_physical_device().expect("M4"),
            SECURITY,
        )
        .expect("second device front");
    let manifest = a_manifest(DENSE, &leaf_bytes(LEAF, 1), &leaf_bytes(64, 2));
    let wire = manifest.encode().expect("manifest");
    let snapshot = a_snapshot(&manifest, DENSE);
    let hash = repr(&manifest.content_address().expect("address"));
    let before = counted(&counter);
    let mut held = Vec::new();
    for n in 0..1024 {
        let device = if n % 2 == 0 { first } else { second };
        let owner = context(device, n + 2);
        let pair = executor::backend()
            .begin_model_load(device, &owner, &wire, hash, &snapshot, &policy())
            .expect("admitted control slot");
        let mut wrong = owner;
        wrong.source_operation.row_id += 1024;
        assert!(
            executor::backend()
                .abort_model_load(pair.load, pair.workspace, &wrong)
                .is_err()
        );
        let mut renewed = owner;
        renewed.source_operation.operation_nonce += 4096;
        let mut malformed = owner;
        malformed.source_operation.operation_nonce = 0;
        assert_eq!(
            executor::backend().abort_model_load(pair.load, pair.workspace, &malformed),
            Err(crate::refusal::AppleRefusal::MalformedStruct(
                "ModelLoadContextRepr"
            ))
        );
        for _ in 0..2 {
            executor::backend()
                .abort_model_load(pair.load, pair.workspace, &renewed)
                .expect("stable abort");
        }
        assert!(
            executor::backend()
                .release_workspace(pair.workspace, &wrong)
                .is_err()
        );
        assert_eq!(counted(&counter), before, "arena dropped before refund");
        held.push((device, pair, owner));
    }
    let backings = executor::backend().resident_control_backings();
    assert!(backings.iter().all(|bytes| *bytes > 0));
    let owner = context(second, 2048);
    assert_eq!(
        executor::backend().begin_model_load(second, &owner, &wire, hash, &snapshot, &policy()),
        Err(crate::refusal::AppleRefusal::StillHeld(
            crate::refusal::AppleHandleKind::Model
        ))
    );
    assert_eq!(counted(&counter), before, "quota+1 allocated no arena");
    assert_eq!(
        executor::backend().resident_control_backings(),
        backings,
        "no table growth"
    );
    for (device, pair, owner) in &held {
        executor::backend()
            .abort_model_load(pair.load, pair.workspace, owner)
            .expect("the refused Begin left every acknowledgement stable");
        if *device == first {
            executor::backend()
                .release_workspace(pair.workspace, owner)
                .expect("first device workspace owner release");
        }
    }
    assert!(
        executor::backend().close_device(second).is_err(),
        "the second device still holds its workspaces"
    );
    adapter
        .close_device(first)
        .expect("first terminal owners retire");
    let pair = executor::backend()
        .begin_model_load(second, &owner, &wire, hash, &snapshot, &policy())
        .expect("retired device returned control slots");
    executor::backend()
        .abort_model_load(pair.load, pair.workspace, &owner)
        .expect("remaining device owner");
    executor::backend()
        .release_workspace(pair.workspace, &owner)
        .expect("remaining workspace");
    for (_, pair, owner) in held.iter().filter(|(device, _, _)| *device == second) {
        executor::backend()
            .release_workspace(pair.workspace, owner)
            .expect("second device workspace owner release");
    }
    assert_eq!(
        executor::backend().resident_control_backings(),
        backings,
        "terminal retirement retained actual backing"
    );
    adapter
        .close_device(second)
        .expect("second terminal owners retire");
    adapter
        .destroy(backend)
        .expect("last backend drops global backing");
    assert_eq!(executor::backend().resident_control_backings(), [0; 6]);
    eprintln!(
        "resident control quota=1024 devices=2 backings_bytes={backings:?} quota+1=BUSY no_arena_effect stable_abort actual_drop_then_refund"
    );
}

/// **Terminal slots recycle on one open device, oldest first and only on demand**: 3 × 1024 + 5
/// begin/abort/release cycles succeed beside one live load. Until its slot is needed a terminal
/// acknowledgement answers exactly as before (stable Abort, poisoned Seal); once recycled its
/// handles name nothing, and they never act on the live load or on the slot's new occupant.
///
/// **Mutation.** Keep terminal slots until device close (the defect), recycle the newest slot,
/// recycle a live load's slot, or let a stale handle resolve to a recycled slot: the
/// cycle count, the victim-order, the live-load or the occupant assertions fail.
#[test]
#[ignore = "opens the Metal device"]
#[allow(clippy::too_many_lines)]
fn terminal_slots_recycle_past_the_quota_on_one_open_device() {
    use crate::refusal::{AppleHandleKind, AppleRefusal};
    let _turn = turn();
    let counter = MetalDevice::open_default().expect("the M4");
    let (mut adapter, backend, device) = opened();
    let manifest = a_manifest(DENSE, &leaf_bytes(LEAF, 1), &leaf_bytes(64, 2));
    let wire = manifest.encode().expect("manifest");
    let snapshot = a_snapshot(&manifest, DENSE);
    let hash = repr(&manifest.content_address().expect("address"));
    let begin_raw = |row: u64| {
        executor::backend().begin_model_load(
            device,
            &context(device, row),
            &wire,
            hash,
            &snapshot,
            &policy(),
        )
    };
    let finish = |pair: &ModelLoadWorkspacePairRepr, row: u64| {
        executor::backend()
            .abort_model_load(pair.load, pair.workspace, &context(device, row))
            .expect("abort");
        executor::backend()
            .release_workspace(pair.workspace, &context(device, row))
            .expect("workspace release");
    };
    // One live load is never recyclable and must survive every recycle around it.
    let live = begin_raw(1).expect("the live load");
    let charged = counted(&counter);
    let backings = executor::backend().resident_control_backings();
    let first = begin_raw(2).expect("the first terminal load");
    finish(&first, 2);
    let second = begin_raw(3).expect("the second terminal load");
    finish(&second, 3);
    for row in 4..1025 {
        let pair = begin_raw(row).expect("a free slot");
        finish(&pair, row);
    }
    // 1024 slots owned: the live load and 1023 terminal acknowledgements, all still answering.
    assert_eq!(executor::backend().model_records(), (1, 0, 1));
    for _ in 0..2 {
        executor::backend()
            .abort_model_load(first.load, first.workspace, &context(device, 2))
            .expect("stable abort before recycling");
    }
    assert_eq!(
        executor::backend().seal_model(first.load, first.workspace, &context(device, 2)),
        Err(AppleRefusal::ModelLoadPoisoned)
    );
    // Begin 1025 recycles the oldest terminal slot — the first, never the live load.
    let occupant = begin_raw(5000).expect("a recycled slot");
    assert_ne!(
        occupant.load.0.raw, first.load.0.raw,
        "no handle is reissued"
    );
    assert_ne!(occupant.workspace.0.raw, first.workspace.0.raw);
    assert_eq!(
        executor::backend().abort_model_load(first.load, first.workspace, &context(device, 2)),
        Err(AppleRefusal::UnknownHandle(AppleHandleKind::Model)),
        "a recycled handle names nothing"
    );
    assert_eq!(
        executor::backend().seal_model(first.load, first.workspace, &context(device, 2)),
        Err(AppleRefusal::UnknownHandle(AppleHandleKind::Model))
    );
    assert_eq!(
        executor::backend().release_workspace(first.workspace, &context(device, 2)),
        Err(AppleRefusal::UnknownHandle(AppleHandleKind::Model))
    );
    // A stale handle paired with the new occupant's workspace is refused and changes nothing.
    assert_eq!(
        executor::backend().abort_model_load(first.load, occupant.workspace, &context(device, 2)),
        Err(AppleRefusal::UnknownHandle(AppleHandleKind::Model))
    );
    assert_eq!(executor::backend().model_records(), (2, 0, 2));
    // The second terminal slot is not yet recycled and keeps its exact answers.
    executor::backend()
        .abort_model_load(second.load, second.workspace, &context(device, 3))
        .expect("stable abort of a retained terminal slot");
    assert_eq!(
        executor::backend().seal_model(second.load, second.workspace, &context(device, 3)),
        Err(AppleRefusal::ModelLoadPoisoned)
    );
    assert_eq!(
        executor::backend().release_workspace(second.workspace, &context(device, 3)),
        Err(AppleRefusal::UnknownHandle(AppleHandleKind::Model)),
        "a released workspace answers as it did before recycling"
    );
    // The occupant still loads: a refused stale abort did not abort it.
    finish(&occupant, 5000);
    for row in 5001..(5001 + 2 * 1024 + 4) {
        let pair = begin_raw(row).expect("terminal slots keep recycling");
        finish(&pair, row);
    }
    assert_eq!(
        executor::backend().abort_model_load(second.load, second.workspace, &context(device, 3)),
        Err(AppleRefusal::UnknownHandle(AppleHandleKind::Model))
    );
    // The live load is untouched: it still accepts its abort as a Loading session.
    assert_eq!(executor::backend().model_records(), (1, 0, 1));
    assert_eq!(counted(&counter), charged, "only the live arena is held");
    assert_eq!(
        executor::backend().resident_control_backings(),
        backings,
        "recycling neither grows nor refunds the fixed backing"
    );
    // A table of 1023 held workspaces beside the live load leaves nothing to recycle.
    let mut held = Vec::new();
    let mut refused = false;
    for _ in 0..1025 {
        match begin_raw(9000 + held.len() as u64) {
            Ok(pair) => {
                executor::backend()
                    .abort_model_load(
                        pair.load,
                        pair.workspace,
                        &context(device, 9000 + held.len() as u64),
                    )
                    .expect("abort with a held workspace");
                held.push(pair);
            }
            Err(refusal) => {
                assert_eq!(refusal, AppleRefusal::StillHeld(AppleHandleKind::Model));
                refused = true;
                break;
            }
        }
    }
    assert!(
        refused,
        "the held table never refused a Begin within 1025 attempts"
    );
    assert_eq!(
        held.len(),
        1023,
        "every terminal slot was recycled before refusing"
    );
    assert_eq!(
        counted(&counter),
        charged,
        "the refused Begin allocated no arena"
    );
    for (index, pair) in held.iter().enumerate() {
        executor::backend()
            .release_workspace(pair.workspace, &context(device, 9000 + index as u64))
            .expect("held workspace release");
    }
    finish(&live, 1);
    assert_eq!(executor::backend().model_records(), (0, 0, 0));
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
    assert_eq!(executor::backend().resident_control_backings(), [0; 6]);
    eprintln!(
        "terminal slot recycle cycles={} live_load=kept victim=oldest stale=UnknownHandle retained_terminal=stable backings={backings:?} verdict=pass",
        3 * 1024 + 5
    );
}

/// **A write the manifest does not declare gives the arena back at the refusal**, before any
/// abort; the load then refuses every further write and its seal.
///
/// **Mutation.** Let `poison` keep the arena: the counter stays charged after the refusal.
#[test]
#[ignore = "opens the Metal device"]
fn a_poisoning_refusal_gives_the_arena_back_at_once() {
    let _turn = turn();
    let counter = MetalDevice::open_default().expect("the M4");
    let (mut adapter, backend, device) = opened();
    let weights = leaf_bytes(2 * LEAF, 3);
    let manifest = a_manifest(DENSE, &weights, &leaf_bytes(64, 4));
    let before = counted(&counter);
    let pair = begin(&mut adapter, device, &manifest, DENSE, 2).expect("begun");
    let load_context = context(device, 2);
    let mut changed = weights.clone();
    changed[LEAF + 5] ^= 1;
    let refusal = adapter
        .write_model_chunk(
            pair.load,
            &load_context,
            COMPONENT_WEIGHTS,
            0,
            &changed,
            write_hash(&changed),
        )
        .expect_err("leaf 1 is not the manifest's");
    assert_eq!(refusal.status(), Status::INVALID, "{refusal}");
    assert_eq!(counted(&counter), before, "released at the refusal");
    assert!(
        adapter
            .write_model_chunk(
                pair.load,
                &load_context,
                COMPONENT_WEIGHTS,
                0,
                &weights,
                write_hash(&weights),
            )
            .is_err(),
        "a poisoned load takes nothing"
    );
    adapter
        .abort_model_load(pair.load, pair.workspace, &load_context)
        .expect("aborted");
    adapter
        .release_workspace(pair.workspace, &load_context)
        .expect("workspace released");
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
}

/// **A seal the load cannot finish gives the arena back**: every weights and constants byte is in,
/// but no ADR-0016 metadata was sent, so there is nothing to seal against. The refused seal keeps
/// its poisoned acknowledgement for replay (ADR-0012), which holds nothing physical: once the
/// workspace is released the device closes without an abort, as the host's retained seal refusal
/// requires.
///
/// **Mutation.** Let a poisoned acknowledgement hold its device: the close is refused `BUSY`.
#[test]
#[ignore = "opens the Metal device"]
fn a_refused_seal_gives_the_arena_back() {
    let _turn = turn();
    let counter = MetalDevice::open_default().expect("the M4");
    let (mut adapter, backend, device) = opened();
    let weights = leaf_bytes(LEAF + 7, 5);
    let constants = leaf_bytes(64, 6);
    let manifest = a_manifest(DENSE, &weights, &constants);
    let before = counted(&counter);
    let pair = begin(&mut adapter, device, &manifest, DENSE, 2).expect("begun");
    let load_context = context(device, 2);
    adapter
        .write_model_chunk(
            pair.load,
            &load_context,
            COMPONENT_WEIGHTS,
            0,
            &weights,
            write_hash(&weights),
        )
        .expect("the whole tensor");
    adapter
        .write_model_chunk(
            pair.load,
            &load_context,
            COMPONENT_CONSTANTS,
            0,
            &constants,
            flat_hash(&constants),
        )
        .expect("the constants");
    assert!(
        adapter
            .seal_model(pair.load, pair.workspace, &load_context)
            .is_err()
    );
    assert_eq!(
        counted(&counter),
        before,
        "the refused seal dropped the arena"
    );
    assert_eq!(
        executor::backend().seal_model(pair.load, pair.workspace, &load_context),
        Err(crate::refusal::AppleRefusal::ModelLoadPoisoned),
        "the refused seal is retained as a poisoned acknowledgement"
    );
    // The host holds a workspace through its load's seal reservation (hosting.rs): the load is
    // aborted first, which retires the reservation, and only then is the workspace released.
    adapter
        .abort_model_load(pair.load, pair.workspace, &load_context)
        .expect("aborted");
    adapter
        .release_workspace(pair.workspace, &load_context)
        .expect("released");
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
}

/// **Refused seals recycle on one open device**: a host that keeps each definite seal refusal for
/// replay never aborts it, so 2 × 1024 + 5 begin/refused-seal/workspace-release cycles must keep
/// admitting Begins beside one live load. Until its slot is needed a poisoned acknowledgement
/// answers its seal replay with `ModelLoadPoisoned`; once recycled it answers
/// `UnknownHandle(Model)`, still a refusal, and never reaches the slot's new occupant.
///
/// **Mutation.** Keep poisoned slots until device close (the defect): Begin 1025 is refused
/// `StillHeld`. Recycle a poisoned slot whose workspace is still held, or the live load's: the
/// held-table refusal or the live-load assertions fail.
#[test]
#[ignore = "opens the Metal device"]
#[allow(clippy::too_many_lines)]
fn refused_seals_recycle_past_the_quota_on_one_open_device() {
    use crate::refusal::{AppleHandleKind, AppleRefusal};
    const CYCLES: u64 = 2 * 1024 + 5;
    let _turn = turn();
    let counter = MetalDevice::open_default().expect("the M4");
    let (mut adapter, backend, device) = opened();
    let manifest = a_manifest(DENSE, &leaf_bytes(LEAF, 1), &leaf_bytes(64, 2));
    let wire = manifest.encode().expect("manifest");
    let snapshot = a_snapshot(&manifest, DENSE);
    let hash = repr(&manifest.content_address().expect("address"));
    let begin_raw = |row: u64| {
        executor::backend().begin_model_load(
            device,
            &context(device, row),
            &wire,
            hash,
            &snapshot,
            &policy(),
        )
    };
    // Nothing was written, so the seal is definitely refused and the load is poisoned.
    let refuse_seal = |pair: &ModelLoadWorkspacePairRepr, row: u64| {
        assert!(
            executor::backend()
                .seal_model(pair.load, pair.workspace, &context(device, row))
                .is_err(),
            "a seal with no weights is refused"
        );
        assert_eq!(
            executor::backend().seal_model(pair.load, pair.workspace, &context(device, row)),
            Err(AppleRefusal::ModelLoadPoisoned),
            "the refused seal is kept for replay"
        );
    };
    let live = begin_raw(1).expect("the live load");
    let charged = counted(&counter);
    let backings = executor::backend().resident_control_backings();
    let first = begin_raw(2).expect("the first refused seal");
    refuse_seal(&first, 2);
    executor::backend()
        .release_workspace(first.workspace, &context(device, 2))
        .expect("workspace release");
    // Fill the table with refused seals whose workspaces are released, never aborting any.
    for row in 3..1025 {
        let pair = begin_raw(row).expect("a free slot");
        refuse_seal(&pair, row);
        executor::backend()
            .release_workspace(pair.workspace, &context(device, row))
            .expect("workspace release");
    }
    assert_eq!(executor::backend().model_records(), (1, 0, 1));
    assert_eq!(
        counted(&counter),
        charged,
        "every refused seal dropped its arena"
    );
    // Begin 1025 recycles the oldest poisoned slot — the first, never the live load.
    let occupant = begin_raw(5000).expect("a recycled poisoned slot");
    assert_ne!(
        occupant.load.0.raw, first.load.0.raw,
        "no handle is reissued"
    );
    assert_ne!(occupant.workspace.0.raw, first.workspace.0.raw);
    assert_eq!(
        executor::backend().seal_model(first.load, first.workspace, &context(device, 2)),
        Err(AppleRefusal::UnknownHandle(AppleHandleKind::Model)),
        "a recycled poisoned handle's replay is still a refusal"
    );
    assert_eq!(
        executor::backend().abort_model_load(first.load, first.workspace, &context(device, 2)),
        Err(AppleRefusal::UnknownHandle(AppleHandleKind::Model))
    );
    // A stale handle paired with the new occupant's workspace is refused and changes nothing.
    assert_eq!(
        executor::backend().seal_model(first.load, occupant.workspace, &context(device, 2)),
        Err(AppleRefusal::UnknownHandle(AppleHandleKind::Model))
    );
    assert_eq!(
        executor::backend().abort_model_load(first.load, occupant.workspace, &context(device, 2)),
        Err(AppleRefusal::UnknownHandle(AppleHandleKind::Model))
    );
    assert_eq!(
        executor::backend().model_records(),
        (2, 0, 2),
        "the occupant is still a Loading session"
    );
    executor::backend()
        .abort_model_load(occupant.load, occupant.workspace, &context(device, 5000))
        .expect("the occupant's own abort");
    executor::backend()
        .release_workspace(occupant.workspace, &context(device, 5000))
        .expect("the occupant's workspace");
    // Bounded: a regression refuses a Begin and fails here instead of looping.
    for row in 5001..(5001 + CYCLES) {
        let pair = begin_raw(row).expect("poisoned slots keep recycling");
        refuse_seal(&pair, row);
        executor::backend()
            .release_workspace(pair.workspace, &context(device, row))
            .expect("workspace release");
    }
    assert_eq!(executor::backend().model_records(), (1, 0, 1));
    assert_eq!(counted(&counter), charged, "only the live arena is held");
    assert_eq!(
        executor::backend().resident_control_backings(),
        backings,
        "recycling neither grows nor refunds the fixed backing"
    );
    // Poisoned slots whose workspaces are still held are not reclaimable.
    let mut held = Vec::new();
    let mut refused = false;
    for _ in 0..1025 {
        let row = 9000 + held.len() as u64;
        match begin_raw(row) {
            Ok(pair) => {
                refuse_seal(&pair, row);
                held.push(pair);
            }
            Err(refusal) => {
                assert_eq!(refusal, AppleRefusal::StillHeld(AppleHandleKind::Model));
                refused = true;
                break;
            }
        }
    }
    assert!(
        refused,
        "the held table never refused a Begin within 1025 attempts"
    );
    assert_eq!(
        held.len(),
        1023,
        "every released poisoned slot was recycled first"
    );
    assert_eq!(
        counted(&counter),
        charged,
        "the refused Begin allocated no arena"
    );
    for (index, pair) in held.iter().enumerate() {
        executor::backend()
            .release_workspace(pair.workspace, &context(device, 9000 + index as u64))
            .expect("held workspace release");
    }
    executor::backend()
        .abort_model_load(live.load, live.workspace, &context(device, 1))
        .expect("the live load is untouched");
    executor::backend()
        .release_workspace(live.workspace, &context(device, 1))
        .expect("the live workspace");
    assert_eq!(executor::backend().model_records(), (0, 0, 0));
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
    assert_eq!(executor::backend().resident_control_backings(), [0; 6]);
    eprintln!(
        "refused seal recycle cycles={} live_load=kept victim=oldest stale=UnknownHandle held_poisoned=StillHeld backings={backings:?} verdict=pass",
        CYCLES + 1024
    );
}

/// **A load still Loading holds its device even with its workspace released**: the close is
/// refused `BUSY` (`StillHeld(Model)`), raw and through the host, and the device closes once the
/// load is aborted.
///
/// **Mutation.** Let only an unreleased workspace hold the device, or let a released workspace
/// make a Loading slot terminal: the close succeeds and the assertion fails.
#[test]
#[ignore = "opens the Metal device"]
fn a_loading_load_holds_its_device_after_its_workspace_is_released() {
    let _turn = turn();
    let counter = MetalDevice::open_default().expect("the M4");
    let (mut adapter, backend, device) = opened();
    let manifest = a_manifest(DENSE, &leaf_bytes(LEAF, 1), &leaf_bytes(64, 2));
    let before = counted(&counter);
    let pair = begin(&mut adapter, device, &manifest, DENSE, 2).expect("begun");
    let load_context = context(device, 2);
    adapter
        .release_workspace(pair.workspace, &load_context)
        .expect("workspace released while loading");
    assert_eq!(executor::backend().model_records(), (1, 0, 0));
    assert_eq!(
        executor::backend().close_device(device),
        Err(crate::refusal::AppleRefusal::StillHeld(
            crate::refusal::AppleHandleKind::Model
        ))
    );
    let refusal = adapter
        .close_device(device)
        .expect_err("the Loading session holds the device");
    assert_eq!(refusal.status(), Status::BUSY, "{refusal}");
    assert!(counted(&counter) > before, "the arena is still held");
    // The host's typed front answers ALREADY_RELEASED for the retired workspace handle, so the
    // abort reaches the plugin directly, as an uncertain-cleanup replay would.
    executor::backend()
        .abort_model_load(pair.load, pair.workspace, &load_context)
        .expect("aborted");
    assert_eq!(counted(&counter), before, "the abort gave the arena back");
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
}

/// **What this backend cannot serve is refused before anything is allocated**: a profile reference
/// that names no registered profile, at the capability question, and a row that still names the
/// dense profile's own encodings.
///
/// **Mutation.** Let the capability question answer for a reference no registry holds: the
/// refusal vanishes.
#[test]
#[ignore = "opens the Metal device"]
fn what_cannot_be_served_is_refused_before_any_allocation() {
    let _turn = turn();
    let counter = MetalDevice::open_default().expect("the M4");
    let (mut adapter, backend, device) = opened();
    let mut unknown = reference("amd-qwen38-mixed");
    unknown.name = tenta_device::plugin::repr::ProfileRefRepr::new(
        "amd-qwen38-future",
        unknown.version,
        unknown.body_hash,
        unknown.schema_ref,
    )
    .expect("a reference")
    .name;
    let before = counted(&counter);
    assert!(
        adapter
            .get_model_load_capability(device, unknown, &source(2))
            .is_err()
    );
    let row = adapter
        .get_model_load_capability(device, reference(DENSE), &source(3))
        .expect("the dense row");
    assert_eq!(row.supported_encodings, 0b1_1101_1001);
    assert_eq!(counted(&counter), before, "nothing was allocated");
    assert_eq!(executor::backend().model_records(), (0, 0, 0));
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
}

/// **An arena past the largest buffer or past what the working set has free waits for its disk
/// tier, and Metal is never asked for it whole** (ADR-0040 amendment of 2026-10-06): the load
/// begins with nothing allocated, and its first write without tiers is refused as the disk tier's
/// and poisons it. Before Q9 both were refused at begin (`INVALID` and `BUSY`); a device with one
/// memory now streams instead.
///
/// **Mutation.** Allocate the arena whole without `placement::admit_allocation`, or let a write
/// place bytes with no tiers set: the counter moves or the write is answered.
#[test]
#[ignore = "opens the Metal device"]
fn an_arena_past_memory_waits_for_its_disk_tier_with_nothing_allocated() {
    let _turn = turn();
    let counter = MetalDevice::open_default().expect("the M4");
    let (mut adapter, backend, device) = opened();
    let facts = crate::platform::default_device_facts().expect("the M4");
    let weights = leaf_bytes(LEAF, 11);
    let constants = leaf_bytes(64, 12);
    // A manifest names an arena of at most `MAX_ARENA_BYTES`: on a machine whose working set is
    // larger than that cap (a 128 GiB Mac), a span past the working set cannot be written at all,
    // and the test checks the spans the codec admits.
    let spans: Vec<(u64, u64)> = [
        (facts.max_buffer_bytes + page(), 2),
        (facts.recommended_working_set_bytes + page(), 3),
    ]
    .into_iter()
    .filter(|(span, _)| *span <= tenta_execution_artifact::MAX_ARENA_BYTES)
    .collect();
    if spans.is_empty() {
        // Said aloud: this machine's limits are past what a manifest can name, so there is no
        // arena "past memory" to build and the test checks nothing here.
        eprintln!(
            "an_arena_past_memory: checks nothing on this machine (buffer limit {} B, working set \
             {} B, both past the {} B manifest cap)",
            facts.max_buffer_bytes,
            facts.recommended_working_set_bytes,
            tenta_execution_artifact::MAX_ARENA_BYTES
        );
        return;
    }
    for (span, seed) in spans {
        let before = counted(&counter);
        let past = a_manifest_spanning(DENSE, &weights, &constants, span);
        let pair = begin(&mut adapter, device, &past, DENSE, seed).expect("begun, not placed");
        assert_eq!(counted(&counter), before, "Metal was never asked");
        let refusal = adapter
            .write_model_chunk(
                pair.load,
                &context(device, seed),
                tenta_execution_artifact::COMPONENT_WEIGHTS,
                0,
                &weights,
                write_hash(&weights),
            )
            .expect_err("no disk tier was set");
        assert_eq!(refusal.status(), Status::INVALID, "{refusal}");
        adapter
            .abort_model_load(pair.load, pair.workspace, &context(device, seed))
            .expect("aborted");
        adapter
            .release_workspace(pair.workspace, &context(device, seed))
            .expect("workspace released");
    }
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
}

/// **A load holds its device open**, at the plugin itself and not only at the host: `close_device`
/// is refused `BUSY` until the load is aborted and its workspace owner is released.
#[test]
#[ignore = "opens the Metal device"]
fn a_load_holds_its_device_open() {
    let _turn = turn();
    let (mut adapter, backend, device) = opened();
    let manifest = a_manifest(DENSE, &leaf_bytes(LEAF, 9), &leaf_bytes(64, 10));
    let pair = begin(&mut adapter, device, &manifest, DENSE, 2).expect("begun");
    assert_eq!(
        executor::backend().close_device(device),
        Err(crate::refusal::AppleRefusal::StillHeld(
            crate::refusal::AppleHandleKind::Model
        ))
    );
    adapter
        .abort_model_load(pair.load, pair.workspace, &context(device, 2))
        .expect("aborted");
    assert_eq!(
        executor::backend().close_device(device),
        Err(crate::refusal::AppleRefusal::StillHeld(
            crate::refusal::AppleHandleKind::Model
        )),
        "abort does not release the independent workspace owner"
    );
    adapter
        .release_workspace(pair.workspace, &context(device, 2))
        .expect("workspace released");
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
}

/// **A load answers only the envelope it was begun under**, at the plugin itself: a call carrying
/// another security context, or the same context and another tenant, can neither write to, abort,
/// count nor release the workspace of a load. Each is refused `DENIED`. And no device opens under a
/// second context while one is open: one security context per process.
///
/// **Mutation.** Drop the envelope comparison from `release_workspace`, from `load_mut` or from
/// `get_workspace_capacity`, or the tenant half of it, or the single-context rule at `open_device`.
#[test]
#[ignore = "opens the Metal device"]
fn another_context_or_tenant_cannot_reach_a_load() {
    let _turn = turn();
    let (mut adapter, backend, device) = opened();
    let weights = leaf_bytes(LEAF, 15);
    let manifest = a_manifest(DENSE, &weights, &leaf_bytes(64, 16));
    let pair = begin(&mut adapter, device, &manifest, DENSE, 2).expect("begun");
    let physical = hosting::default_physical_device().expect("the M4");
    let other_context = SecurityEnvelope {
        security_context: SECURITY.security_context + 1,
        tenant: SECURITY.tenant,
    };
    assert_eq!(
        executor::backend()
            .open_device(backend, physical, other_context)
            .map_err(|refusal| refusal.status()),
        Err(Status::DENIED),
        "a second security context opens no device"
    );
    let other_tenant = SecurityEnvelope {
        security_context: SECURITY.security_context,
        tenant: SECURITY.tenant + 1,
    };
    for intruder in [other_context, other_tenant] {
        let intruding = ModelLoadContextRepr {
            security: intruder,
            ..context(device, 3)
        };
        let denied = |answer: Result<(), crate::refusal::AppleRefusal>| {
            assert_eq!(
                answer.map_err(|refusal| refusal.status()),
                Err(Status::DENIED),
                "{intruder:?}"
            );
        };
        denied(executor::backend().write_model_chunk(
            pair.load,
            &intruding,
            COMPONENT_WEIGHTS,
            0,
            &weights,
            write_hash(&weights),
        ));
        denied(executor::backend().abort_model_load(pair.load, pair.workspace, &intruding));
        denied(
            executor::backend()
                .get_workspace_capacity(pair.workspace, &intruding)
                .map(|_| ()),
        );
        denied(executor::backend().release_workspace(pair.workspace, &intruding));
    }
    assert_eq!(
        executor::backend().model_records(),
        (1, 0, 1),
        "nothing moved"
    );
    adapter
        .abort_model_load(pair.load, pair.workspace, &context(device, 2))
        .expect("aborted by its own envelope");
    adapter
        .release_workspace(pair.workspace, &context(device, 2))
        .expect("workspace released");
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
}

/// The GGUF files under `dir` and one directory below it, largest first.
fn gguf_files(dir: &std::path::Path) -> Vec<(u64, std::path::PathBuf)> {
    let mut files = Vec::new();
    let mut directories = vec![(dir.to_path_buf(), 0)];
    while let Some((directory, depth)) = directories.pop() {
        let Ok(entries) = std::fs::read_dir(&directory) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(metadata) = entry.metadata() else {
                continue;
            };
            if metadata.is_dir() && depth == 0 {
                directories.push((path, 1));
            } else if metadata.is_file() && path.extension().is_some_and(|e| e == "gguf") {
                files.push((metadata.len(), path));
            }
        }
    }
    files.sort_by(|a, b| b.cmp(a));
    files
}

fn counters_line(label: &str, counts: &crate::placement::OsPageCounts, page: u64) -> String {
    let room = crate::placement::reclaimable_room(counts, page).expect("a room");
    format!(
        "{label}: free={} pageable_external={} purgeable={} purgeable_wired={} free_target={} \
         free_only_room={} reclaimable_room={room}",
        counts.free,
        counts.pageable_external,
        counts.purgeable,
        counts.purgeable_wired,
        counts.free_target,
        counts.free.saturating_sub(counts.free_target) * page,
    )
}

/// **Begin is admitted while file cache holds the free list at the kernel's target** (ADR-0039
/// amendment of 2026-10-09): a reader thread streams GGUF files through the file cache, and Begin
/// on a fresh backend incarnation, which prepares the controls against the reclaimable room, is
/// issued at a reading where the free-pages-only rule of the 2026-10-08 resident-controls
/// amendment refuses the six tables' page charge. It is admitted and its arena given back on abort.
///
/// The files are the test models' directory and one directory below it; on the 16 GiB
/// M4 they total more than its memory. The test fails, naming what it read, if the free list
/// never falls to the old refusal within two minutes — then it has shown nothing.
///
/// **Mutation.** Restore the free-pages-only room: Begin is refused `OutOfDeviceMemory` (`BUSY`).
#[test]
#[ignore = "requires the Apple GPU and more GGUF bytes than its memory; reads them to fill the file cache"]
fn begin_is_admitted_after_file_cache_fills_the_free_list() {
    use std::io::Read;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    let _turn = turn();
    let page = page();
    let charge = executor::planned_control_charge(page).expect("a charge");
    assert_eq!(
        charge, 5_357_568,
        "the six fixed tables (327 pages of 16 KiB: 1,024 slots each of the load, acknowledgement, sealed-model, workspace and engine records and of the (u64, u64) table, 128, 9, 125, 8, 55 and 2 pages; 321 before an engine record held its chained rounds' book, 88 bytes a slot (ded115144); 304 at aad2dda5f, before the resident metadata held the post-norm and Gemma 4 layouts (28dd303aa, 6ec73a0d7, 5e69749a4), the load precision the disk tier's seal (0254708a2) and a card's job table what it gave its queue up for (b8c9c83da); 303 at e4f2b5a5a, 284 before ADR-0069 B3's commits, 269 before an engine record held its group 44 moves, 211 and 168 before the records grew, 6,045,696 on the M4 before the engines were boxed)"
    );
    let refused_before = |counts: &crate::placement::OsPageCounts| {
        counts.free.saturating_sub(counts.free_target) * page < charge
    };
    let start = crate::platform::os_page_counts().expect("the kernel's counters");
    eprintln!("{}", counters_line("start", &start, page));
    let dir = std::path::PathBuf::from(tenta_test_models::path(""));
    let files = gguf_files(&dir);
    assert!(!files.is_empty(), "no GGUF files under {}", dir.display());

    let counter = MetalDevice::open_default().expect("the M4");
    let (mut adapter, backend, device) = opened();
    let weights = leaf_bytes(3 * LEAF + 100, 1);
    let constants = leaf_bytes(64, 2);
    let manifest = a_manifest(DENSE, &weights, &constants);
    let arena = (weights.len() as u64).div_ceil(256) * 256 + constants.len() as u64;

    let stop = Arc::new(AtomicBool::new(false));
    let read = Arc::new(AtomicU64::new(0));
    let reader = {
        let (stop, read) = (Arc::clone(&stop), Arc::clone(&read));
        let files = files.clone();
        std::thread::spawn(move || {
            let mut buffer = vec![0_u8; 64 << 20];
            for (_, path) in files.iter().cycle() {
                let mut file = std::fs::File::open(path).expect("a model file");
                loop {
                    if stop.load(Ordering::Relaxed) {
                        return;
                    }
                    let got = file.read(&mut buffer).expect("read");
                    if got == 0 {
                        break;
                    }
                    read.fetch_add(got as u64, Ordering::Relaxed);
                }
            }
        })
    };
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    let at_begin = loop {
        let now = crate::platform::os_page_counts().expect("the kernel's counters");
        if refused_before(&now) || std::time::Instant::now() > deadline {
            break now;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    };
    let before = counted(&counter);
    let begun = begin(&mut adapter, device, &manifest, DENSE, 2);
    let after = crate::platform::os_page_counts().expect("the kernel's counters");
    stop.store(true, Ordering::Relaxed);
    reader.join().expect("the reader");
    eprintln!("read_bytes={}", read.load(Ordering::Relaxed));
    eprintln!("{}", counters_line("at_begin", &at_begin, page));
    eprintln!("{}", counters_line("after_begin", &after, page));
    assert!(
        refused_before(&at_begin),
        "{} bytes of {} files under {} did not bring the free list to the old refusal",
        read.load(Ordering::Relaxed),
        files.len(),
        dir.display()
    );
    let pair = begun.expect("Begin is admitted with the free list at the kernel's target");
    assert!(
        crate::placement::reclaimable_room(&at_begin, page).expect("a room") >= charge,
        "the reclaimable room covers the controls"
    );
    assert_eq!(counted(&counter) - before, arena.div_ceil(page) * page);
    let report = adapter.placement_capabilities(device).expect("a report");
    assert_eq!(report.driver_headroom, at_begin.free_target * page);
    adapter
        .abort_model_load(pair.load, pair.workspace, &context(device, 2))
        .expect("aborted");
    assert_eq!(counted(&counter), before, "the arena is given back");
    adapter
        .release_workspace(pair.workspace, &context(device, 2))
        .expect("workspace released");
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
    eprintln!("verdict=pass begin_admitted=true");
}

/// **The four group 28 words on a share naming no workspace are refused for their ownership, and
/// nothing fences** (conformance check 34, asked of this backend's own adapter): a declared group
/// that answered OK for a workspace that does not exist would be a backend that shares nothing it
/// holds.
///
/// **Mutation.** Answer a miss (0) before the share's workspace is admitted: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn group_28_refuses_a_share_that_names_no_workspace_and_does_not_fence() {
    use tenta_device::plugin::repr::{ModelHandle, PrefixShareRepr, WorkspaceHandle};
    let _turn = turn();
    let (mut adapter, backend, device) = opened();
    let share = |positions| PrefixShareRepr {
        struct_size: std::mem::size_of::<PrefixShareRepr>(),
        security: SECURITY,
        device_incarnation: device.generation(),
        model: ModelHandle::NULL,
        workspace: WorkspaceHandle::NULL,
        slot: 0,
        scope: PrefixShareRepr::SCOPE_CONTEXT,
        handle: 1,
        positions,
        owner_tenant: SECURITY.tenant,
        owner_context: SECURITY.security_context,
    };
    assert!(adapter.publish_prefix(&share(16)).is_err());
    assert!(adapter.attach_prefix(&share(16)).is_err());
    assert!(adapter.drop_prefix(&share(0)).is_err());
    assert!(adapter.get_prefix_holding(&share(0)).is_err());
    assert!(!adapter.terminally_fenced());
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
}

/// **Group 30 names a workspace**: a share that names none is refused for both words, and neither
/// fences the adapter (the conformance suite's check 36).
#[test]
#[ignore = "opens the Metal device"]
fn group_30_refuses_a_share_that_names_no_workspace_and_does_not_fence() {
    use tenta_device::plugin::repr::{
        ModelHandle, PrefixShareRepr, PrefixTransferRepr, WorkspaceHandle,
    };
    let _turn = turn();
    let (mut adapter, backend, device) = opened();
    let share = PrefixShareRepr {
        struct_size: std::mem::size_of::<PrefixShareRepr>(),
        security: SECURITY,
        device_incarnation: device.generation(),
        model: ModelHandle::NULL,
        workspace: WorkspaceHandle::NULL,
        slot: 0,
        scope: 0,
        handle: 1,
        positions: 16,
        owner_tenant: 1,
        owner_context: 1,
    };
    let query = PrefixTransferRepr {
        struct_size: std::mem::size_of::<PrefixTransferRepr>(),
        share,
        offset: 0,
        image_bytes: 0,
    };
    let window = PrefixTransferRepr {
        image_bytes: 4,
        ..query
    };
    assert!(adapter.export_prefix(&query, &mut []).is_err());
    assert!(adapter.import_prefix(&window, &[0; 4]).is_err());
    assert!(!adapter.terminally_fenced());
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
}

/// **Group 29 names a workspace**: a seat context that names none is refused for both words, and
/// neither fences the adapter (the conformance suite's check 35).
#[test]
#[ignore = "opens the Metal device"]
fn group_29_refuses_a_seat_that_names_no_workspace_and_does_not_fence() {
    use tenta_device::plugin::repr::{ModelHandle, SeatContextRepr, WorkspaceHandle};
    let _turn = turn();
    let (mut adapter, backend, device) = opened();
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: SECURITY,
        device_incarnation: device.generation(),
        model: ModelHandle::NULL,
        workspace: WorkspaceHandle::NULL,
        slot: 0,
        reserved: 0,
    };
    assert!(adapter.set_snapshot_budget(&seat, 1 << 20).is_err());
    assert!(adapter.get_snapshot_store(&seat).is_err());
    assert!(!adapter.terminally_fenced());
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
}

/// **Group 38 names a workspace**: the three seat-lifecycle words on a context that names none are
/// refused, as is a slot where none is named yet, and none fences the adapter (the conformance
/// suite's check 45).
///
/// **Mutation.** Answer `get_seat_supply` or `acquire_seat` before the workspace is admitted, or
/// read the slot of a workspace word as a seat: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn group_38_refuses_a_seat_that_names_no_workspace_and_does_not_fence() {
    use tenta_device::plugin::repr::{ModelHandle, SeatContextRepr, WorkspaceHandle};
    let _turn = turn();
    let (mut adapter, backend, device) = opened();
    let seat = |slot| SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: SECURITY,
        device_incarnation: device.generation(),
        model: ModelHandle::NULL,
        workspace: WorkspaceHandle::NULL,
        slot,
        reserved: 0,
    };
    assert!(adapter.acquire_seat(&seat(0)).is_err());
    assert!(adapter.get_seat_supply(&seat(0)).is_err());
    assert!(adapter.retire_seat(&seat(0)).is_err());
    assert!(adapter.acquire_seat(&seat(1)).is_err());
    assert!(adapter.get_seat_supply(&seat(1)).is_err());
    assert!(!adapter.terminally_fenced());
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
}
