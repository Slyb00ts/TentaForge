// =============================================================================
// File: apple_gpu_hosting.rs
// Description: The Apple GPU plugin answers the same in this process and from a worker process
//              over the bridge: the hosting mode is policy, not a change of contract.
// Example: cargo test -p tenta-backend-apple-gpu --features apple-gpu --test apple_gpu_hosting -- --include-ignored
// =============================================================================

//! The worker is a real operating-system process: this test binary, re-executed with an
//! environment variable that makes it a worker, connecting back over TCP on the loopback address
//! and serving the bridge protocol through the same `InProcessAdapter` the core would use. The
//! pattern is `backends/cpu/tests/cpu_conformance.rs`'s.
#![cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]

use std::env;
use std::io;
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};
use tenta_backend_apple_gpu::{capability, executor, hosting, plugin};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_device::plugin::api::BackendCreateInfo;
use tenta_device::plugin::bridge::BridgeClient;
use tenta_device::plugin::conformance::{
    disk_directory_follows_declaration, model_encode_check, placement_capabilities_check,
    weight_streaming_follows_declaration,
};
use tenta_device::plugin::fixture::{WORKER_PROCESS_DEADLINE, WorkerProcessStatus};
use tenta_device::plugin::groups::CapabilityPredicate;
use tenta_device::plugin::hosting::{
    BackendAdapter, HostingMode, SourceModelBeginReply, TrustedModelTransport,
};
use tenta_device::plugin::registry::AdapterRegistry;
use tenta_device::plugin::repr::{
    ContentHashRepr, DeviceHandle, ExecutableHandle, KvBlockBytesRepr, ModelHandle,
    ModelLoadContextRepr, ModelSnapshotRepr, ProfileRefRepr, SeatContextRepr, SecurityEnvelope,
    SourceOperationContext, WorkspaceHandle, WorkspacePolicyRepr,
};
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_execution_artifact::{
    COMPONENT_WEIGHTS, ExecutionManifest, ManifestTensorDescriptor, SpanDescriptor,
    TREE_CHUNK_BYTES, chunk_leaves, resident_profiles, write_tree_hash,
};

const WORKER_PORT: &str = "TF_APPLE_GPU_WORKER_PORT";
const WORKER_GENERATION: &str = "TF_APPLE_GPU_WORKER_GENERATION";
const SECURITY: SecurityEnvelope = SecurityEnvelope {
    security_context: 11,
    tenant: 23,
};

fn start_worker(generation: u64) -> io::Result<(Child, TcpStream)> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let mut child = Command::new(env::current_exe()?)
        .args(["--exact", "worker_main", "--ignored", "--nocapture"])
        .env(WORKER_PORT, port.to_string())
        .env(WORKER_GENERATION, generation.to_string())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    listener.set_nonblocking(true)?;
    let deadline = Instant::now() + WORKER_PROCESS_DEADLINE;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false)?;
                return Ok((child, stream));
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
            Err(error) => return Err(error),
        }
        if child.try_wait()?.is_some() || Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(io::Error::other("the worker did not connect"));
        }
        thread::sleep(Duration::from_millis(10));
    }
}

/// What one hosting mode answers: the declaration, the device report with the free figure left
/// out (two processes read the shared counter at two moments), the drop while four pages are held,
/// check 24's outcome, the bytes of a round trip, and the refusals with their codes.
#[derive(Debug, PartialEq, Eq)]
struct Answers {
    predicates: u128,
    scopes: u32,
    figures: (u32, u64, u64, u64, u64, u64, u64, u64, u64, Option<u64>),
    drop_while_held: u64,
    check_24: String,
    check_25: String,
    round_trip: Vec<u8>,
    refusals: Vec<(u32, String)>,
    model: ModelAnswers,
}

/// What ABI group 13 answers over a synthetic dense manifest: the bytes a begun load holds, the
/// refusal of a changed leaf, and what is held after the abort. The capability question is not
/// here: through the bridge it needs a worker launched with a source-parent registration
/// (ADR-0035), which is host infrastructure this test does not build; `model_device_tests` asks it
/// in-process.
#[derive(Debug, PartialEq, Eq)]
struct ModelAnswers {
    held_by_the_load: u64,
    /// Group 46 on the begun load: a writable directory once, then the second set's refusal.
    disk_directory: (bool, (u32, String)),
    changed_leaf_refusal: (u32, String),
    held_after_abort: u64,
}

fn hash(schema: &str, version: u32, value: u8) -> ContentHash {
    ContentHash::new(
        SchemaId::new(schema, version).expect("a schema"),
        [value; 32],
    )
}

fn wire(hash: &ContentHash) -> ContentHashRepr {
    ContentHashRepr::of(hash).expect("a wire hash")
}

fn profile(name: &str) -> (ProfileRefRepr, tenta_execution_artifact::ProfileDescriptor) {
    let profile = resident_profiles()
        .expect("the registry")
        .iter()
        .find(|profile| profile.name == name)
        .expect("registered");
    (
        ProfileRefRepr::new(
            profile.name,
            profile.version,
            wire(&profile.body_hash),
            wire(&profile.schema_ref),
        )
        .expect("a reference"),
        profile.descriptor(),
    )
}

/// One weights tensor of `weights` and one constants tensor of 64 bytes, under the dense profile.
fn dense_manifest(weights: &[u8]) -> ExecutionManifest {
    let constants = [7_u8; 64];
    let tensor = |name: &str, encoding: u32, span: u32, bytes: &[u8]| ManifestTensorDescriptor {
        role: 0,
        name: name.to_owned(),
        dimensions: vec![bytes.len() as u64],
        encoding,
        span,
        offset: 0,
        length: bytes.len() as u64,
        alignment: 4,
        chunks: chunk_leaves(bytes),
        hash: hash("tentaforge-model-tensor", 2, 0),
        provenance: "fixture".to_owned(),
    };
    let span = |ordinal: u32, arena_offset: u64, length: u64| SpanDescriptor {
        ordinal,
        kind: ordinal,
        arena_offset,
        length,
        alignment: 256,
        hash: hash("tentaforge-model-span", 2, 0),
    };
    ExecutionManifest {
        profile: profile("amd-dense-native").1,
        model_snapshot_hash: hash("tentaforge-model-snapshot", 1, 8),
        binding_schema_id: "decode-v1".to_owned(),
        binding_schema_version: 1,
        binding_schema_hash: hash("tentaforge-binding-schema", 1, 5),
        schedule_class: 0,
        schedule_hash: hash("tentaforge-execution-schedule", 1, 0),
        spans: vec![
            span(0, 0, weights.len() as u64),
            span(1, (weights.len() as u64).div_ceil(256) * 256, 64),
        ],
        tensors: vec![
            tensor("blk.0.attn_q.weight", 3, 0, weights),
            tensor("output_norm.weight", 0, 1, &constants),
        ],
        sections: Vec::new(),
        regions: Vec::new(),
    }
    .with_derived_hashes()
    .expect("derived hashes")
}

fn snapshot(manifest: &ExecutionManifest) -> ModelSnapshotRepr {
    let source = |value: u8| wire(&hash("tentaforge-model-source", 1, value));
    ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: source(1),
        source_artifact_length: 1 << 20,
        profile: profile("amd-dense-native").0,
        shape_hash: source(4),
        shape: tenta_device::plugin::conformance::conformance_shape(),
        pinned_model_hash: source(5),
        pinned_processors_hash: source(6),
        pinned_configuration_hash: source(7),
        snapshot_hash: wire(&manifest.model_snapshot_hash),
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

fn model_answers<A: BackendAdapter + TrustedModelTransport>(
    adapter: &mut A,
    device: DeviceHandle,
) -> ModelAnswers {
    let code = |refusal: tenta_device::plugin::error::PluginRefusal| {
        (refusal.code().0, format!("{:?}", refusal.status()))
    };
    let leaf = TREE_CHUNK_BYTES as usize;
    let weights: Vec<u8> = (0..2 * leaf).map(|index| (index % 251) as u8).collect();
    let manifest = dense_manifest(&weights);
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: SECURITY,
        device_incarnation: device.generation(),
        source_operation: source(4),
    };
    let policy = WorkspacePolicyRepr {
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
    };
    let idle = adapter.placement_capabilities(device).expect("a report");
    let mut begun: Option<SourceModelBeginReply> = None;
    let pair = adapter
        .begin_model_load(
            device,
            &context,
            &manifest.encode().expect("encoded"),
            wire(&manifest.content_address().expect("an address")),
            &snapshot(&manifest),
            &policy,
            &mut begun,
        )
        .expect("begun");
    let loading = adapter.placement_capabilities(device).expect("a report");
    // **Group 46 before the first write** (ADR-0013 amendment of 2026-11-22): a directory an unnamed file can be made in
    // (the build's own scratch directory) is taken once; a second set is `INVALID`.
    let directory = tenta_device::plugin::repr::DiskDirectoryRepr::of(env!("CARGO_TARGET_TMPDIR"))
        .expect("an absolute directory");
    let disk_directory = (
        adapter
            .set_disk_directory(pair.load, &context, &directory)
            .is_ok(),
        code(
            adapter
                .set_disk_directory(pair.load, &context, &directory)
                .expect_err("a second set"),
        ),
    );
    let head = &weights[..leaf];
    let node = |bytes: &[u8]| {
        wire(&write_tree_hash(bytes.len() as u64, &chunk_leaves(bytes)).expect("a node"))
    };
    adapter
        .write_model_chunk(pair.load, &context, COMPONENT_WEIGHTS, 0, head, node(head))
        .expect("leaf 0 is the manifest's");
    let mut changed = weights[leaf..].to_vec();
    changed[9] ^= 1;
    let changed_leaf_refusal = code(
        adapter
            .write_model_chunk(
                pair.load,
                &context,
                COMPONENT_WEIGHTS,
                leaf as u64,
                &changed,
                node(&changed),
            )
            .expect_err("leaf 1 is not the manifest's"),
    );
    adapter
        .abort_model_load(pair.load, pair.workspace, &context)
        .expect("aborted");
    let after = adapter.placement_capabilities(device).expect("a report");
    // The workspace has its own release (ADR-0039 Apple resident controls): an abort leaves it
    // held, and it holds the device open until released.
    adapter
        .release_workspace(pair.workspace, &context)
        .expect("workspace released");
    ModelAnswers {
        held_by_the_load: idle.device_free - loading.device_free,
        disk_directory,
        changed_leaf_refusal,
        held_after_abort: idle.device_free - after.device_free,
    }
}

fn answers<A: BackendAdapter + TrustedModelTransport>(adapter: &mut A) -> Answers {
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
    let blob = adapter.capabilities(device).expect("capabilities");
    assert_eq!(blob.reserved, 0, "ABI 30: the reserved word is zero");
    // The process's first allocation makes the Metal library and its pipelines, once a process, and the device counts
    // them (5.5 MB here) beside the buffer: an allocation given back first leaves the readings below the buffer's alone.
    let granule = adapter
        .placement_capabilities(device)
        .expect("a report")
        .allocation_granule;
    let warm = adapter.alloc(device, granule).expect("a first allocation");
    adapter.free(device, warm).expect("given back");
    let idle = adapter.placement_capabilities(device).expect("a report");
    let held = adapter
        .alloc(device, 3 * idle.allocation_granule + 1)
        .expect("held");
    let while_held = adapter.placement_capabilities(device).expect("a report");
    let message: Vec<u8> = (0..=255).collect();
    let written = adapter
        .copy_from_host(device, held, 7, &message)
        .expect("in");
    adapter.wait_event(written, 0).expect("waited");
    let mut round_trip = vec![0_u8; 256];
    let read = adapter
        .copy_to_host(device, held, 7, &mut round_trip)
        .expect("out");
    adapter.wait_event(read, 0).expect("waited");
    adapter.free(device, held).expect("freed");
    let check_24 = placement_capabilities_check(adapter, device, blob.predicate_bits())
        .expect("the check ran")
        .to_string();
    let shape = tenta_device::plugin::conformance::conformance_shape();
    let code = |refusal: tenta_device::plugin::error::PluginRefusal| {
        (refusal.code().0, format!("{:?}", refusal.status()))
    };
    let refusals = vec![
        code(
            adapter
                .kv_block_bytes(
                    device,
                    &shape,
                    KvBlockBytesRepr::ENCODING_INT4,
                    KvBlockBytesRepr::ENCODING_FP16,
                )
                .expect_err("no int4 keys"),
        ),
        // Since TF-P02-077 slice S2 the engine holds several seats; a workspace of none is
        // still refused.
        code(
            adapter
                .working_set(device, &shape, 0, 4_096, 256)
                .expect_err("no seat"),
        ),
        code(adapter.alloc(device, 0).expect_err("empty")),
    ];
    let model = model_answers(adapter, device);
    // ABI 19's row, asked of the open device: fp16/fp16 and fp8-e4m3/fp8-e4m3 in both hosting modes.
    let pairs = adapter.cache_encodings(device).map(|row| row.pairs).ok();
    assert_eq!(pairs, Some(1 | (1 << 8)));
    // **Check 26, asked of this device** (ADR-0043, ABI 19): the Apple plugin declares no
    // encoder, so neither the word nor its mean-pooling code may be answered, and nothing fences.
    // In this process the host refuses the absent group first (`CapabilityWithoutFunction`), which
    // the check holds. Through a worker the bridge client refuses this seat — it names no workspace
    // — before the group question reaches the worker (`MalformedBuffer`), which the check calls a
    // violation: a refusal-order difference of the two hostings in `tenta-device`, recorded on
    // TF-P02-077, not something this plugin answers. Both modes must refuse; neither may answer.
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: SECURITY,
        device_incarnation: device.generation().max(1),
        model: ModelHandle::NULL,
        workspace: WorkspaceHandle::NULL,
        slot: 0,
        reserved: 0,
    };
    let check_26 = model_encode_check(
        adapter,
        ExecutableHandle::NULL,
        &seat,
        blob.predicate_bits(),
    )
    .to_string();
    // **Check 25's probes, asked of this device** (ADR-0040, group 19 on one memory): the window
    // about opaque bytes under a canonical address is refused `INVALID` (no manifest to read it
    // off), and the window for no slots, about no manifest, the tiers of a load nobody began and the
    // disk share of a seat nobody holds are never answered.
    let opaque = b"plugin-conformance-manifest";
    let address = ContentHashRepr::of(&ContentHash::new(
        SchemaId::new("tentaforge-execution-manifest", 2).expect("a schema"),
        [25; 32],
    ))
    .expect("a wire hash");
    let window = adapter.streaming_window(device, &shape, opaque, address, 2);
    let never = [
        adapter
            .streaming_window(device, &shape, opaque, address, 0)
            .map(|_| ()),
        adapter
            .streaming_window(device, &shape, &[], address, 2)
            .map(|_| ()),
        adapter.set_weight_tiers(
            tenta_device::plugin::repr::ModelLoadHandle::NULL,
            &ModelLoadContextRepr {
                struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
                security: SECURITY,
                device_incarnation: device.generation(),
                source_operation: source(4),
            },
            &tenta_device::plugin::repr::WeightTiersRepr::host_only(1 << 20),
        ),
        adapter.get_weights_on_disk(&seat).map(|_| ()),
    ];
    let check_25 =
        weight_streaming_follows_declaration(true, &window, &never, adapter.terminally_fenced())
            .to_string();
    assert_eq!(check_25, "held", "{window:?} {never:?}");
    // **Check 56, asked of this device** (ABI 66 group 46, declared): the directory of a load nobody began is refused,
    // never `UNSUPPORTED`, and nothing fences.
    let stray = adapter.set_disk_directory(
        tenta_device::plugin::repr::ModelLoadHandle::NULL,
        &ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security: SECURITY,
            device_incarnation: device.generation(),
            source_operation: source(4),
        },
        &tenta_device::plugin::repr::DiskDirectoryRepr::of(env!("CARGO_TARGET_TMPDIR"))
            .expect("an absolute directory"),
    );
    let check_56 =
        disk_directory_follows_declaration(true, &stray, adapter.terminally_fenced()).to_string();
    assert_eq!(check_56, "held", "{stray:?}");
    // The worker mode once refused in another order and answered `violated(15)` here; the hosts
    // now agree, so both modes must hold the check.
    assert_eq!(check_26, "held", "{:?}", adapter.hosting());
    assert!(!adapter.terminally_fenced());
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
    Answers {
        predicates: blob.predicate_bits(),
        scopes: blob.compliance_scopes,
        figures: (
            idle.tier_count,
            idle.device_total,
            idle.host_free,
            idle.host_total,
            idle.allocation_granule,
            idle.alignment,
            idle.driver_headroom,
            idle.block_positions,
            idle.prefill_chunk_positions,
            pairs,
        ),
        drop_while_held: idle.device_free - while_held.device_free,
        check_24,
        check_25,
        round_trip,
        refusals,
        model,
    }
}

/// **The same answers in this process and through a worker process.**
///
/// **Mutation.** Answer anything differently on one side of the bridge — a declaration, a report
/// that ignores what is held, a byte of the round trip, a refusal's code: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_plugin_answers_the_same_in_both_hosting_modes() {
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut registry = AdapterRegistry::new();
    let generation = hosting::register(&mut registry, &plugin::tables())
        .expect("registers")
        .generation();
    let mut adapter = hosting::in_process_adapter(generation).expect("adapter");
    assert_eq!(adapter.hosting(), HostingMode::InProcess);
    let here = answers(&mut adapter);
    executor::reset();

    let generation = hosting::register(&mut registry, &plugin::tables())
        .expect("registers")
        .generation();
    let (mut child, stream) = start_worker(generation).expect("a worker process");
    let mut client = BridgeClient::new(stream, generation);
    assert_eq!(client.hosting(), HostingMode::WorkerProcess);
    let there = answers(&mut client);
    client.shutdown().expect("the worker stopped");
    drop(client);
    let status = child.wait().expect("the worker ended");
    assert_eq!(
        WorkerProcessStatus::of(status),
        WorkerProcessStatus::CleanShutdown
    );

    // **Groups 44 and 47 never cross the worker bridge** (a registered region is the host process's own memory; a
    // graph call's outputs stay on the worker's device until a collect the bridge has no word for, ABI 67): the
    // worker declares every predicate the in-process host does but `prefix-transfer-async` and `tensor-graph-async`,
    // and answers the rest alike
    for (predicate, group) in [
        (CapabilityPredicate::PrefixTransferAsync, 44),
        (CapabilityPredicate::TensorGraphAsync, 47),
    ] {
        let bit = predicate.mask();
        assert_ne!(
            here.predicates & bit,
            0,
            "in process, group {group} is declared"
        );
        assert_eq!(
            there.predicates & bit,
            0,
            "over the bridge, group {group} is absent"
        );
    }
    let bridged = CapabilityPredicate::PrefixTransferAsync.mask()
        | CapabilityPredicate::TensorGraphAsync.mask();
    // **Group 46 does cross it** (opcode 136): bit 54 is declared in both modes and is not masked
    let disk_directory = CapabilityPredicate::DiskDirectory.mask();
    assert_eq!(CapabilityPredicate::DiskDirectory.bit(), 54);
    assert_ne!(
        here.predicates & disk_directory,
        0,
        "in process, group 46 is declared"
    );
    assert_ne!(
        there.predicates & disk_directory,
        0,
        "over the bridge, group 46 is declared"
    );
    let there = Answers {
        predicates: there.predicates | bridged,
        ..there
    };
    assert_eq!(here, there, "the two hosting modes disagree");
    let facts = tenta_backend_apple_gpu::default_device_facts().expect("the M4");
    assert_eq!(
        here.predicates,
        capability::declared_predicates(Some(&facts)).bits()
    );
    assert_eq!(here.check_24, "held");
    assert_eq!(
        here.drop_while_held,
        4 * here.figures.4,
        "four pages, exactly"
    );
    assert_eq!(here.round_trip, (0..=255).collect::<Vec<u8>>());
    assert_eq!(
        here.model.held_by_the_load,
        (2 * TREE_CHUNK_BYTES + 64).div_ceil(here.figures.4) * here.figures.4,
        "the arena, in whole pages, while the load is open"
    );
    assert_eq!(here.model.held_after_abort, 0);
    assert!(
        here.model.disk_directory.0,
        "a writable directory is taken once"
    );
    assert_eq!(
        here.model.disk_directory.1.1,
        format!("{:?}", tenta_device::plugin::status::Status::INVALID),
        "a second set is refused"
    );
    println!("in-process == worker: {here:?}");
}

/// The worker. Ignored, so an ordinary run never enters it; the test above runs it on purpose.
#[test]
#[ignore = "entered only by the test above, as a worker process"]
fn worker_main() {
    let (Ok(port), Ok(generation)) = (env::var(WORKER_PORT), env::var(WORKER_GENERATION)) else {
        std::process::exit(WorkerProcessStatus::ConstructionFailed.code());
    };
    let Ok(generation) = generation.parse::<u64>() else {
        std::process::exit(WorkerProcessStatus::ConstructionFailed.code());
    };
    let Ok(stream) = TcpStream::connect(format!("127.0.0.1:{port}")) else {
        std::process::exit(WorkerProcessStatus::ConstructionFailed.code());
    };
    executor::reset();
    let original = tenta_device::plugin::bridge::WorkerServeBody::holding(
        tenta_device::plugin::bridge::WorkerAdapterInput::Construct,
        stream,
        generation,
    );
    let mut original = std::pin::pin!(original);
    let exit = hosting::serve_worker(original.as_mut());
    // The original worker body stays live until the process exit ends it.
    std::process::exit(WorkerProcessStatus::of_exit(&exit).code());
}
