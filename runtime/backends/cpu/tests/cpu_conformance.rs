// =============================================================================
// File: cpu_conformance.rs
// Description: The CPU backend's conformance matrix, run twice: in this process, and against the
//              same backend hosted in a worker process over the bridge.
// Example: cargo test -p tenta-backend-cpu --test cpu_conformance
// =============================================================================

//! Invariant 52 and chapter 34's last sentence: the hosting mode is policy and the conformance
//! suite passes identically in both. That is a claim about *one* suite producing *the same* rows,
//! so this file runs one function twice and compares the two matrices row by row and in order.
//! Two separate runs could both pass and have exercised different rows, which is why the comparison
//! happens in one place.
//!
//! The worker is a real operating-system process: this test binary, re-executed with an environment
//! variable that tells it to be a worker, connecting back over TCP and serving the bridge protocol
//! through the very same `InProcessAdapter` the core would have used.

use std::env;
use std::io;
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};
use tenta_backend_cpu::{CpuWorld, host, hosting, matrix};
use tenta_conformance::backend_matrix::BackendConformanceMatrix;
use tenta_device::plugin::api::BindInfoRepr;
use tenta_device::plugin::bridge::{BridgeClient, write_frame};
use tenta_device::plugin::error::PluginRefusal;
use tenta_device::plugin::error::RefusalCode;
use tenta_device::plugin::fixture::{WORKER_PROCESS_DEADLINE, WorkerProcessStatus};
use tenta_device::plugin::hosting::{BackendAdapter, GenerationFence, HostingMode};
use tenta_device::plugin::hosting::{
    SourceModelBeginCompletion, SourceParentInstallReply, WorkerTransport,
};
use tenta_device::plugin::registry::AdapterRegistry;
use tenta_device::plugin::repr::ArtifactRepr;
use tenta_device::plugin::repr::{
    ContentHashRepr, EncodeInput, EncodeOutput, ExecutionBufferRepr, ModelLoadContextRepr,
    ModelShapeRepr, ModelSnapshotRepr, ProfileRefRepr, SeatContextRepr, SliceRepr,
    SourceOperationContext, SourceParentEndpoint, SourceParentReply, SourceParentRequest,
    WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;
use tenta_execution_artifact::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, COMPONENT_CONSTANTS, ResidentMetadata,
    ResidentMetadataContext, lookup_resident_profile,
};
use tenta_plan::{BindingSchema, BindingSchemaId, BindingSchemaVersion};
use tenta_schedule::mixed::mixed_plan;
use tenta_schedule::plane::Kind;
use tenta_serving::producer::{ManifestProducer, OriginalModelProduction, ProducedManifest};
use tenta_serving::{AdmittedModel, AdmittedModelSnapshot, FrozenModelProfile};

/// The variable that turns a run of this binary into a worker process.
const WORKER_PORT: &str = "TF_CPU_WORKER_PORT";
/// The trusted generation assigned by the core-owned registry.
const WORKER_GENERATION: &str = "TF_CPU_WORKER_GENERATION";
const WORKER_SOURCE_PARENT: &str = "TF_CPU_WORKER_SOURCE_PARENT";

/// Why a worker process did not become a connected worker.
#[derive(Debug)]
enum WorkerStartError {
    Io(io::Error),
    /// The child ended before connecting; the classified status is the only report it can make.
    ExitedBeforeConnect(WorkerProcessStatus, ExitStatus),
}

impl From<io::Error> for WorkerStartError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

fn spawn_worker(port: Option<u16>, generation: &str, resident_source: bool) -> io::Result<Child> {
    let mut command = Command::new(env::current_exe()?);
    command
        .args(["--exact", "worker_main", "--ignored", "--nocapture"])
        .env_remove(WORKER_PORT)
        .env_remove(WORKER_SOURCE_PARENT)
        .env(WORKER_GENERATION, generation)
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Some(port) = port {
        command.env(WORKER_PORT, port.to_string());
    }
    if resident_source {
        command.env(WORKER_SOURCE_PARENT, "1");
    }
    command.spawn()
}

fn start_worker(generation: u64) -> Result<(Child, TcpStream), WorkerStartError> {
    start_worker_with_generation(&generation.to_string(), false)
}

fn start_worker_with_generation(
    generation: &str,
    resident_source: bool,
) -> Result<(Child, TcpStream), WorkerStartError> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let mut child = spawn_worker(Some(port), generation, resident_source)?;
    match accept_worker(&listener, &mut child) {
        Ok(stream) => Ok((child, stream)),
        Err(error) => {
            if matches!(error, WorkerStartError::Io(_)) {
                let _ = child.kill();
                let _ = child.wait();
            }
            Err(error)
        }
    }
}

/// Accepts the worker's connection while watching the child, so a child that ends before
/// connecting is reported with its status instead of blocking the parent forever.
fn accept_worker(listener: &TcpListener, child: &mut Child) -> Result<TcpStream, WorkerStartError> {
    listener.set_nonblocking(true)?;
    let deadline = Instant::now() + WORKER_PROCESS_DEADLINE;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false)?;
                return Ok(stream);
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
            Err(error) => return Err(error.into()),
        }
        if let Some(status) = child.try_wait()? {
            return Err(WorkerStartError::ExitedBeforeConnect(
                WorkerProcessStatus::of(status),
                status,
            ));
        }
        if Instant::now() >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "the worker did not connect before the deadline",
            )
            .into());
        }
        thread::sleep(Duration::from_millis(10));
    }
}

fn parse_worker_generation(value: Result<String, env::VarError>) -> io::Result<u64> {
    let raw = value.map_err(|error| io::Error::new(io::ErrorKind::NotFound, error.to_string()))?;
    let generation = raw
        .parse::<u64>()
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error.to_string()))?;
    if generation == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "worker generation must be nonzero",
        ));
    }
    Ok(generation)
}

#[test]
fn worker_bootstrap_requires_an_explicit_valid_generation() {
    assert_eq!(
        parse_worker_generation(Ok("2".to_owned())).expect("a valid generation"),
        2
    );
    assert!(parse_worker_generation(Err(env::VarError::NotPresent)).is_err());
    assert!(parse_worker_generation(Ok("invalid".to_owned())).is_err());
    assert!(parse_worker_generation(Ok("0".to_owned())).is_err());
}

/// The generation a core would fence this worker's handles with, from a registry the core owns.
fn worker_generation(registry: &mut AdapterRegistry) -> u64 {
    let tables = tenta_backend_cpu::plugin::tables();
    hosting::register(registry, &tables)
        .expect("the backend registers")
        .generation()
}

fn in_process() -> BackendConformanceMatrix {
    host::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let found = matrix::through_adapter(&mut adapter, &CpuWorld::fixed())
        .expect("the matrix ran in this process");
    host::reset();
    found
}

#[test]
fn conformance_matrix_is_identical_in_process_and_worker() {
    let _lock = host::plugin_lock();
    let here = in_process();
    assert_eq!(here.hosting(), HostingMode::InProcess.as_str());
    assert!(here.all_held(), "in-process:\n{}", here.render());

    // The generation the bridge fences with is the *core's*, so it comes from a registry this test
    // owns rather than from a helper that built a fresh one per call and answered `1` forever.
    let mut registry = AdapterRegistry::new();
    let generation = worker_generation(&mut registry);
    let (child, stream) = start_worker(generation).expect("a worker process");
    let mut client = BridgeClient::new(stream, generation);
    let there = matrix::through_adapter(&mut client, &CpuWorld::fixed())
        .expect("the matrix ran through the bridge");
    client.shutdown().expect("the worker stopped");
    drop(client);
    let status = wait_for_worker(child, WorkerProcessStatus::CleanShutdown);

    assert_eq!(there.hosting(), HostingMode::WorkerProcess.as_str());
    assert!(there.all_held(), "worker:\n{}", there.render());
    assert!(status.success(), "the worker process failed: {status}");

    // Not "both passed": the same requirements, in the same order, with the same outcomes. Two
    // runs that exercised different rows would both be green and would still be a divergence.
    assert_eq!(
        here.outcomes(),
        there.outcomes(),
        "the two hosting modes disagree\nin-process:\n{}\nworker:\n{}",
        here.render(),
        there.render()
    );
    assert_ne!(
        here.hosting(),
        there.hosting(),
        "the two runs were the same hosting mode"
    );
    // The evidence artifact, printed from the run rather than transcribed into it.
    println!("{}", here.render());
    println!("{}", there.render());
    println!("{}", matrix::through_tables(&CpuWorld::fixed()).render());
    host::reset();

    assert!(
        here.rows().len() >= 25,
        "the matrix is thinner than the card's row list: {} rows",
        here.rows().len()
    );
}

/// What one hosting mode answers for the placement group (ADR-0039): the device report with the
/// free figure left out — host memory is the machine's, and two processes read it at two moments —
/// the drop while one granule is held, check 24's outcome, and the refusals of the two sizing
/// words.
#[derive(Debug, PartialEq, Eq)]
struct PlacementAnswers {
    figures: (u32, u64, u64, u64, u64, u64, u64, u64),
    drop_while_held: u64,
    check_24: String,
    refusals: Vec<(u32, String)>,
}

fn placement_answers(adapter: &mut dyn BackendAdapter) -> PlacementAnswers {
    use tenta_device::plugin::repr::KvBlockBytesRepr as Kv;
    let world = CpuWorld::fixed();
    let generation = u32::try_from(adapter.generation()).unwrap_or(1);
    let backend = adapter
        .create(world.create_info(generation))
        .expect("created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");
    let idle = adapter.placement_capabilities(device).expect("a report");
    let allocation = adapter
        .alloc(device, idle.allocation_granule)
        .expect("one granule");
    let held = adapter.placement_capabilities(device).expect("a report");
    adapter.free(device, allocation).expect("freed");
    let check_24 = tenta_device::plugin::conformance::placement_capabilities_check(
        adapter,
        device,
        world.expected_predicates(),
    )
    .expect("the check ran")
    .to_string();
    let shape = tenta_device::plugin::conformance::conformance_shape();
    let code = |refusal: tenta_device::plugin::error::PluginRefusal| {
        (refusal.code().0, format!("{:?}", refusal.status()))
    };
    let refusals = vec![
        code(
            adapter
                .kv_block_bytes(device, &shape, Kv::ENCODING_FP16, Kv::ENCODING_FP16)
                .expect_err("no pool"),
        ),
        code(
            adapter
                .working_set(device, &shape, 2, 4_096, 256)
                .expect_err("no engine"),
        ),
        code(
            adapter
                .kv_block_bytes(device, &shape, 0, Kv::ENCODING_FP16)
                .expect_err("an undefined tag"),
        ),
    ];
    assert!(!adapter.terminally_fenced());
    PlacementAnswers {
        figures: (
            idle.tier_count,
            idle.device_total,
            idle.host_free,
            idle.host_total,
            idle.allocation_granule,
            idle.alignment,
            idle.driver_headroom,
            idle.block_positions,
        ),
        drop_while_held: idle.device_free - held.device_free,
        check_24,
        refusals,
    }
}

/// **The placement group answers the same in this process and through a worker process**
/// (ADR-0039, TF-P02-068 slice S6): the same one-tier device, the same page and reserve, a drop of
/// exactly the granule held, check 24 held, and the same refusals with the same codes — the
/// hosting mode is policy and not a change of contract.
///
/// **Mutation.** Answer any of it differently on one side of the bridge — a report the worker
/// client re-admits and the in-process adapter does not, a free figure that ignores what is held
/// in one mode, a sizing word that answers in one: this fails.
#[test]
fn the_placement_group_answers_the_same_in_both_hosting_modes() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let here = placement_answers(&mut adapter);
    host::reset();

    let mut registry = AdapterRegistry::new();
    let generation = worker_generation(&mut registry);
    let (child, stream) = start_worker(generation).expect("a worker process");
    let mut client = BridgeClient::new(stream, generation);
    let there = placement_answers(&mut client);
    client.shutdown().expect("the worker stopped");
    drop(client);
    let status = wait_for_worker(child, WorkerProcessStatus::CleanShutdown);
    assert!(status.success(), "the worker process failed: {status}");

    assert_eq!(here, there, "the two hosting modes disagree");
    assert_eq!(here.check_24, "held");
    assert_eq!(here.drop_while_held, here.figures.4, "one granule, exactly");
    assert_eq!(here.figures.0, 1, "one tier");
    assert_eq!(here.figures.7, 16, "native FP16 cache block");
    host::reset();
}

/// A worker restart fences every handle and every lease of the incarnation that is gone.
///
/// The name carries the card's acceptance criterion and the criterion names callbacks, so what this
/// test does **not** do has to be said rather than left to the name: no callback is registered here,
/// because there is no way to register one on a worker-hosted plugin. `register_callback` is in the
/// queues/events group this backend may not declare (`abi-gaps.md` G11) and `BackendAdapter` has no
/// method for it either (G5), so the callback half of the criterion is unreachable in worker
/// hosting by construction. What is fenced and asserted here is the backend handle, the device
/// handle and the state handle — the lease that state was holding among them.
#[test]
fn worker_restart_invalidates_handles_leases_and_callbacks() {
    let _lock = host::plugin_lock();
    let world = CpuWorld::fixed();

    // One worker, one incarnation, one handle that works.
    let mut registry = AdapterRegistry::new();
    let first_generation = worker_generation(&mut registry);
    let (mut first, stream) = start_worker(first_generation).expect("a worker process");
    let mut client = BridgeClient::new(stream, first_generation);
    let backend = client
        .create(
            world
                .create_info(u32::try_from(first_generation).expect("the generation fits the ABI")),
        )
        .expect("created");
    let device = client
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");
    let state = client
        .materialize_state(device, matrix::probe_preconditions()[0])
        .expect("a state, which holds a lease in the worker");
    assert_eq!(backend.generation(), first_generation);
    assert!(client.health(device).is_ok());

    // The worker dies. Everything it issued belongs to an incarnation that is gone, and so does the
    // lease that state was holding.
    first.kill().expect("the worker was killed");
    wait_for_terminated_worker(first);

    // `WorkerLost`, not `BridgeProtocol`: this card's contract is that a worker restart is the loss
    // of a `Device`-class device, and that is the refusal that decodes to `Status::DEVICE_LOST`. A
    // protocol error would decode to `Status::INVALID` and read as retryable.
    match client.health(device) {
        Err(refusal) => assert_eq!(
            refusal.code(),
            RefusalCode::WORKER_LOST,
            "a dead worker answered something other than the loss of the device"
        ),
        Ok(_) => panic!("a dead worker answered"),
    }

    // A new incarnation. Every handle and every lease of the previous one is refused against it
    // before the call travels, which is the fence.
    let second_generation = worker_generation(&mut registry);
    let (second, stream) = start_worker(second_generation).expect("a second worker process");
    let mut client = BridgeClient::new(stream, second_generation);
    for stale in [backend.0, device.0, state.0] {
        match GenerationFence::at(second_generation).deliver(stale) {
            Err(refusal) => assert_eq!(refusal.code(), RefusalCode::STALE_GENERATION),
            Ok(_) => panic!("a handle of the previous incarnation survived the restart"),
        }
    }
    let refusal = client
        .health(device)
        .expect_err("a device handle of the previous incarnation was accepted by the new one");
    assert_eq!(refusal.code(), RefusalCode::STALE_GENERATION);

    // And the new incarnation works, so what was fenced was the generation and not the backend.
    let backend =
        client
            .create(world.create_info(
                u32::try_from(second_generation).expect("the generation fits the ABI"),
            ))
            .expect("created");
    let device = client
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");
    assert_eq!(backend.generation(), second_generation);
    assert!(client.health(device).is_ok());

    client.shutdown().expect("the worker stopped");

    drop(client);
    wait_for_worker(second, WorkerProcessStatus::CleanShutdown);
}

#[test]
fn the_security_context_survives_the_ipc_round_trip() {
    let _lock = host::plugin_lock();
    let world = CpuWorld::fixed();
    let mut registry = AdapterRegistry::new();
    let generation = worker_generation(&mut registry);
    let (child, stream) = start_worker(generation).expect("a worker process");
    let mut client = BridgeClient::new(stream, generation);
    let backend = client
        .create(world.create_info(u32::try_from(generation).expect("the generation fits the ABI")))
        .expect("created");
    let device = client
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");
    let region = matrix::matrix_region();
    let bytes = region.canonical_bytes();
    let executable = client
        .compile_region(device, &ArtifactRepr::of(region.content_hash(), &bytes))
        .expect("compiled");
    client
        .bind(executable, &matrix::probe_bind(&world), &[])
        .expect("bound");
    let result = client
        .execute(
            executable,
            &matrix::execute_probe(&world),
            &matrix::probe_preconditions(),
            &matrix::probe_contracts(),
            &[],
            matrix::no_buffers(),
        )
        .expect("executed in the worker");

    // The envelope went down a socket, through the plugin, and came back. Both halves are compared,
    // because a swapped tenant and a swapped context are two different failures.
    world
        .security
        .unchanged(result.observed_security)
        .expect("the context and the tenant survived the round trip");

    // The queues/events group crosses the socket too. Until ABI version 5 this call was refused
    // before it reached the socket at all, because chapter 34 gated the group on an event capability
    // this backend does not have; `TF-P02-072` corrected the condition to the scope that defines the
    // group, and the queue is created in the worker like everything else here.
    let queue = client
        .create_queue(device, 0)
        .expect("the queues/events group crosses the boundary");
    assert!(!queue.is_null(), "the worker answered with a null queue");
    // And a submission carrying somebody else's tenant is refused on the far side rather than run.
    // Both functions that admit a `BackendSubmitIdentity` are checked: `submit`, in the group this
    // ABI version restored, and `execute` below.
    let foreign_submit = client
        .submit(queue, &matrix::foreign_identity(&world), &[])
        .expect_err("another tenant's submission is refused on the queue");
    assert_eq!(foreign_submit.code(), RefusalCode::PLUGIN_REFUSED);
    let foreign = tenta_device::plugin::api::ExecuteInfoRepr {
        identity: matrix::foreign_identity(&world),
        ..matrix::execute_probe(&world)
    };
    let refusal = client
        .execute(
            executable,
            &foreign,
            &matrix::probe_preconditions(),
            &matrix::probe_contracts(),
            &[],
            matrix::no_buffers(),
        )
        .expect_err("another tenant's submission is refused");
    assert_eq!(refusal.code(), RefusalCode::PLUGIN_REFUSED);

    client.shutdown().expect("the worker stopped");

    drop(client);
    wait_for_worker(child, WorkerProcessStatus::CleanShutdown);
}

#[test]
fn lifecycle_transitions_cross_the_ipc_boundary() {
    let _lock = host::plugin_lock();
    let world = CpuWorld::fixed();
    let mut registry = AdapterRegistry::new();
    let generation = worker_generation(&mut registry);
    let (child, stream) = start_worker(generation).expect("a worker process");
    let mut client = BridgeClient::new(stream, generation);
    let backend = client
        .create(world.create_info(u32::try_from(generation).expect("the generation fits the ABI")))
        .expect("created");
    let device = client
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");

    // Moving to Draining crosses the TCP socket to the worker.
    client
        .set_lifecycle_phase(
            backend,
            tenta_device::plugin::lifecycle::LifecyclePhase::Draining,
        )
        .expect("draining transition crosses the IPC boundary");

    // New work (alloc) is refused across the IPC boundary with DRAINING. ADR-0029 makes the
    // worker's unregistered adapter mirror the phase and refuse before the callback, as an
    // unregistered in-process adapter does, so the code is the adapter's, not the plugin's. A
    // registered adapter does not mirror this call and still answers with the plugin's refusal.
    let refusal = client
        .alloc(device, 64)
        .expect_err("new work must be refused while the backend is draining in the worker");
    assert_eq!(refusal.code(), RefusalCode::NOT_ACCEPTING_WORK);
    assert_eq!(
        refusal.status(),
        tenta_device::plugin::status::Status::DRAINING
    );

    client.shutdown().expect("the worker stopped");

    drop(client);
    wait_for_worker(child, WorkerProcessStatus::CleanShutdown);
}

/// Waits for the worker with a deadline and asserts its classified owned-exit status.
///
/// A signal or unrecognised code classifies as `UnknownProcessOutcome` and is reported as that
/// verdict. A timed-out worker is killed and reaped; that forced termination is not release evidence.
///
/// The caller drops its client endpoint first. A worker that did not end on the call it was sent
/// then ends on that close and its status is observed at the next poll, so only a worker that
/// ignores its own endpoint's close is waited for until the deadline.
fn wait_for_worker(mut child: Child, expected: WorkerProcessStatus) -> ExitStatus {
    let deadline = Instant::now() + WORKER_PROCESS_DEADLINE;
    loop {
        match child.try_wait().expect("the worker status is readable") {
            Some(status) => {
                assert_eq!(
                    WorkerProcessStatus::of(status),
                    expected,
                    "the worker returned an unexpected owned-exit status: {status}"
                );
                return status;
            }
            None if Instant::now() >= deadline => {
                child.kill().expect("the timed-out worker is killable");
                let status = child.wait().expect("the timed-out worker was reaped");
                panic!(
                    "the worker did not exit before the deadline and was killed ({status}); \
                     the verdict is {:?}, not release evidence",
                    WorkerProcessStatus::UnknownProcessOutcome
                );
            }
            None => thread::sleep(Duration::from_millis(10)),
        }
    }
}

fn wait_for_terminated_worker(child: Child) {
    let status = wait_for_worker(child, WorkerProcessStatus::UnknownProcessOutcome);
    // A process killed by a signal has no exit code (Unix); `TerminateProcess`, which `Child::kill` calls on Windows, ends it with the code 1.
    let killed = if cfg!(windows) {
        status.code() == Some(1)
    } else {
        status.code().is_none()
    };
    assert!(
        killed,
        "the killed worker unexpectedly returned a process code: {status}"
    );
}

#[cfg(unix)]
#[test]
fn worker_process_statuses_follow_the_owned_exit_table() {
    use std::os::unix::process::ExitStatusExt;
    let exited = |code: i32| ExitStatus::from_raw(code << 8);
    for status in [
        WorkerProcessStatus::CleanShutdown,
        WorkerProcessStatus::PeerClosed,
        WorkerProcessStatus::Refused,
        WorkerProcessStatus::Quarantined,
        WorkerProcessStatus::ConstructionFailed,
    ] {
        assert_eq!(WorkerProcessStatus::of(exited(status.code())), status);
    }
    assert_eq!(WorkerProcessStatus::UnknownProcessOutcome.code(), 24);
    // 24 is the parent's verdict; a child that emits it, a panicking test harness (101) and a
    // signal are all unknown outcomes, never a clean close.
    for raw in [24 << 8, 101 << 8, 1 << 8, 9, 6] {
        assert_eq!(
            WorkerProcessStatus::of(ExitStatus::from_raw(raw)),
            WorkerProcessStatus::UnknownProcessOutcome
        );
    }
}

#[test]
fn a_worker_process_reports_a_peer_close_and_a_clear_refusal_by_its_status() {
    let _lock = host::plugin_lock();
    let mut registry = AdapterRegistry::new();
    // The core closes its endpoint at a frame boundary: a clean peer close, status 20.
    let (child, stream) = start_worker(worker_generation(&mut registry)).expect("a worker process");
    drop(stream);
    let status = wait_for_worker(child, WorkerProcessStatus::PeerClosed);
    assert_eq!(status.code(), Some(20), "{status}");

    // A complete request the worker cannot decode is refused before dispatch with a clear owner:
    // status 21, and not the quarantine status 22.
    let (child, mut stream) =
        start_worker(worker_generation(&mut registry)).expect("a worker process");
    let mut write = tenta_device::plugin::bridge::OriginalFrameIo::holding();
    write_frame(&mut stream, &999_u32.to_le_bytes(), &mut write)
        .expect("the undecodable request was sent");
    drop(stream);
    let status = wait_for_worker(child, WorkerProcessStatus::Refused);
    assert_eq!(status.code(), Some(21), "{status}");
}

#[test]
fn worker_failures_before_adapter_construction_exit_as_construction_failed() {
    let _lock = host::plugin_lock();
    // No port: the child cannot know where the core is.
    let child = spawn_worker(None, "1", false).expect("a worker process");
    wait_for_worker(child, WorkerProcessStatus::ConstructionFailed);
    // A zero generation is refused before the child connects, and the parent is not left waiting.
    match start_worker_with_generation("0", false) {
        Err(WorkerStartError::ExitedBeforeConnect(status, raw)) => assert_eq!(
            status,
            WorkerProcessStatus::ConstructionFailed,
            "unexpected status {raw}"
        ),
        Err(WorkerStartError::Io(error)) => {
            panic!("the worker failed to start for another reason: {error}")
        }
        Ok(_) => panic!("a worker with a zero generation connected"),
    }
    // Nobody listens on the port: the connect failure precedes construction too.
    let port = TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .expect("a free port")
        .port();
    let child = spawn_worker(Some(port), "1", false).expect("a worker process");
    wait_for_worker(child, WorkerProcessStatus::ConstructionFailed);
}

/// The worker. Ignored, so an ordinary run never enters it; the tests above run it on purpose.
#[test]
#[ignore = "entered only by the tests above, as a worker process"]
fn worker_main() {
    let Ok(port) = env::var(WORKER_PORT) else {
        eprintln!("the worker was started without {WORKER_PORT}");
        exit_worker(WorkerProcessStatus::ConstructionFailed);
    };
    let generation = match parse_worker_generation(env::var(WORKER_GENERATION)) {
        Ok(generation) => generation,
        Err(error) => {
            eprintln!("the worker could not parse its trusted generation: {error}");
            exit_worker(WorkerProcessStatus::ConstructionFailed);
        }
    };
    let stream = match TcpStream::connect(format!("127.0.0.1:{port}")) {
        Ok(stream) => stream,
        Err(error) => {
            eprintln!("the worker could not connect to the core: {error}");
            exit_worker(WorkerProcessStatus::ConstructionFailed);
        }
    };
    host::reset();
    // A core that went away — or a worker that is killed — ends the loop rather than failing: there
    // is nobody left to report an error to. The parent decides whether that was expected.
    let mut original = tenta_device::plugin::bridge::WorkerServeBody::holding(
        tenta_device::plugin::bridge::WorkerAdapterInput::Construct,
        stream,
        generation,
    );
    if env::var(WORKER_SOURCE_PARENT).as_deref() == Ok("1") {
        original
            .associate_fixture_source_registration(&SourceOperationContext {
                struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
                revision: 1,
                reserved: 0,
                endpoint_id: 91,
                parent_incarnation: 1,
                row_id: 0,
                row_incarnation: 0,
                transport_incarnation: generation,
                operation_nonce: 0,
            })
            .expect("thread-observed lower-transport fixture registration");
    }
    let mut original = std::pin::pin!(original);
    let exit = hosting::serve_worker(original.as_mut());
    exit_worker(WorkerProcessStatus::of_exit(&exit));
}

/// Ends the child with a status from the table. Only the parent derives `UnknownProcessOutcome`.
fn exit_worker(status: WorkerProcessStatus) -> ! {
    std::process::exit(status.code())
}

extern "C" fn resident_transport_parent_is_not_a_source_authority(
    _context: *mut core::ffi::c_void,
    _request: *const SourceParentRequest,
    _reply: *mut SourceParentReply,
) -> Status {
    Status::INVALID
}

fn resident_snapshot(snapshot: &AdmittedModelSnapshot) -> ModelSnapshotRepr {
    let hash =
        |value: &tenta_serving::ContentHash| ContentHashRepr::of(value).expect("snapshot hash");
    let shape = snapshot.shape();
    assert!(
        shape.recurrence.is_none(),
        "these admitted encoders are attention-only"
    );
    ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: hash(snapshot.source()),
        source_artifact_length: snapshot.source_length(),
        profile: ProfileRefRepr::new(
            &snapshot.profile().name,
            snapshot.profile().version,
            hash(&snapshot.profile().body_hash),
            hash(&snapshot.profile().schema_ref),
        )
        .expect("actual admitted profile"),
        shape_hash: hash(snapshot.shape_hash()),
        shape: ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: shape.layers as u64,
            hidden: shape.hidden as u64,
            feed_forward: shape.feed_forward as u64,
            query_heads: shape.query_heads as u64,
            kv_heads: shape.kv_heads as u64,
            head_dim: shape.head_dim as u64,
            kv_elements: shape.kv_elements as u64,
            rotary_dim: shape.rotary_dim as u64,
            rope_base_bits: shape.rope_base.to_bits(),
            epsilon_bits: shape.epsilon.to_bits(),
            context: shape.context as u64,
            vocabulary: shape.vocabulary as u64,
            recurrence_present: 0,
            recurrence_reserved: 0,
            recurrence_state: 0,
            recurrence_key_heads: 0,
            recurrence_value_heads: 0,
            recurrence_conv_kernel: 0,
            recurrence_full_attention_interval: 0,
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
        },
        pinned_model_hash: hash(snapshot.model_pin()),
        pinned_processors_hash: hash(snapshot.processors_pin()),
        pinned_configuration_hash: hash(snapshot.configuration_pin()),
        snapshot_hash: hash(snapshot.hash()),
    }
}

/// One real input a test asks the sealed encoder for, beside the zero-token `lengths` rows: its
/// tokens and which answer (the last position's hidden state, the mean hidden state, or the
/// selected logits at the given ids).
#[derive(Clone)]
enum Probe {
    Hidden(Vec<u32>),
    Mean(Vec<u32>),
    Selected(Vec<u32>, Vec<u32>),
}

impl Probe {
    fn tokens(&self) -> &[u32] {
        match self {
            Self::Hidden(tokens) | Self::Mean(tokens) | Self::Selected(tokens, _) => tokens,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn resident_answers(
    adapter: &mut dyn WorkerTransport,
    model: &AdmittedModel,
    produced: &ProducedManifest,
    foreign: &ProducedManifest,
    lengths: &[usize],
    probes: &[Probe],
    refused_shapes: bool,
    refused_budget: bool,
) -> Vec<Vec<u32>> {
    let world = CpuWorld::fixed();
    let generation = u32::try_from(adapter.generation()).expect("CPU generation");
    let backend = adapter
        .create(world.create_info(generation))
        .expect("actual backend");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("actual opened device");
    let installation = SourceOperationContext {
        struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
        revision: 1,
        reserved: 0,
        endpoint_id: 91,
        parent_incarnation: 1,
        row_id: 0,
        row_incarnation: 0,
        transport_incarnation: adapter.generation(),
        operation_nonce: 0,
    };
    static PARENT: u8 = 1;
    let endpoint = SourceParentEndpoint {
        struct_size: std::mem::size_of::<SourceParentEndpoint>(),
        revision: 1,
        reserved: 0,
        context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
        callback: Some(resident_transport_parent_is_not_a_source_authority),
    };
    let mut installed = None;
    adapter
        .install_source_parent(device, &endpoint, &installation, &mut installed)
        .expect("actual borrowed transport installation");
    assert!(matches!(
        installed,
        Some(SourceParentInstallReply::Returned(Status::OK))
    ));
    let mut context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: world.security,
        device_incarnation: device.generation(),
        source_operation: SourceOperationContext {
            row_id: 1,
            row_incarnation: 1,
            operation_nonce: 1,
            ..installation
        },
    };
    let admitted = model.snapshot().expect("completed actual snapshot");
    let snapshot = resident_snapshot(&admitted);
    let capability = adapter
        .get_model_load_capability(device, snapshot.profile, &context.source_operation)
        .expect("actual encoder profile capability");
    for tensor in &produced.manifest().tensors {
        assert!(
            capability.advertises(tensor.encoding),
            "hosting={} actual manifest destination {} ({}) must be advertised before Begin",
            adapter.hosting().as_str(),
            tensor.encoding,
            tensor.name
        );
    }
    let positions = lengths
        .iter()
        .copied()
        .chain(probes.iter().map(|probe| probe.tokens().len()))
        .max()
        .expect("nonempty lengths") as u64;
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
        selected_context: positions,
        prefill_chunk_tokens: positions.min(64),
    };
    let free_before = adapter
        .placement_capabilities(device)
        .expect("free before refused Begin");
    assert_eq!(free_before.block_positions, 16);
    let mut refused = None;
    let error = adapter
        .begin_model_load(
            device,
            &context,
            &foreign
                .manifest()
                .encode()
                .expect("actual alternate manifest"),
            ContentHashRepr::of(foreign.content_address()).expect("alternate address"),
            &snapshot,
            &policy,
            &mut refused,
        )
        .expect_err("a genuinely produced alternate schema is unsupported");
    assert!(matches!(
        error,
        PluginRefusal::PluginRefused {
            status: Status::INVALID,
            ..
        }
    ));
    let original = refused.expect("original refused Begin reply retained");
    assert!(matches!(
        original.completion,
        SourceModelBeginCompletion::Returned(Status::INVALID)
    ));
    assert!(original.output.load.is_null());
    assert!(original.output.workspace.is_null());
    assert_eq!(
        adapter
            .placement_capabilities(device)
            .expect("free after refused Begin")
            .device_free,
        free_before.device_free,
        "alternate binding must refund its parser promise without allocating resident arenas"
    );
    assert!(!adapter.terminally_fenced());
    context.source_operation.operation_nonce += 1;
    let mut uncomputed = produced.manifest().clone();
    let tensor = uncomputed
        .tensors
        .iter_mut()
        .filter(|tensor| tensor.span == 0 && tensor.length % 4 == 0)
        .min_by_key(|tensor| tensor.length)
        .expect("actual parameter tensor with a complete F32 extent");
    tensor.encoding = 0;
    tensor.dimensions = vec![tensor.length / 4];
    tensor.chunks = tenta_execution_artifact::chunk_leaves(&vec![0; tensor.length as usize]);
    let uncomputed = uncomputed
        .with_derived_hashes()
        .expect("all destination tree nodes are derived again");
    let encoded = uncomputed
        .encode()
        .expect("the shared manifest grammar admits F32 parameter storage");
    assert_eq!(
        tenta_execution_artifact::ExecutionManifest::decode(&encoded)
            .expect("fully rehashed shared-valid manifest"),
        uncomputed
    );
    assert_eq!(
        uncomputed.model_snapshot_hash,
        produced.manifest().model_snapshot_hash
    );
    assert_ne!(
        uncomputed
            .content_address()
            .expect("changed manifest address"),
        *produced.content_address()
    );
    let mut original = None;
    let refusal = adapter
        .begin_model_load(
            device,
            &context,
            &encoded,
            ContentHashRepr::of(&uncomputed.content_address().expect("rehashed address"))
                .expect("changed address repr"),
            &snapshot,
            &policy,
            &mut original,
        )
        .expect_err("uncomputed F32 parameter storage refuses before resident arena growth");
    assert!(matches!(
        refusal,
        PluginRefusal::PluginRefused {
            status: Status::INVALID,
            ..
        }
    ));
    let original = original.expect("actual unsupported storage reply retained");
    assert!(matches!(
        original.completion,
        SourceModelBeginCompletion::Returned(Status::INVALID)
    ));
    assert_eq!(original.output.struct_size, 0);
    assert!(original.output.load.is_null() && original.output.workspace.is_null());
    assert_eq!(
        adapter
            .placement_capabilities(device)
            .expect("free after unsupported parameter storage")
            .device_free,
        free_before.device_free,
        "the parser promise is refunded and neither resident arena is issued"
    );
    assert!(!adapter.terminally_fenced());
    println!(
        "hosting={} rehashed_F32_weight=INVALID output_canaries=unchanged arenas=absent parser=refunded",
        adapter.hosting().as_str()
    );
    context.source_operation.operation_nonce += 1;
    if refused_budget {
        let mut original = None;
        let error = adapter
            .begin_model_load(
                device,
                &context,
                &produced
                    .manifest()
                    .encode()
                    .expect("actual canonical manifest"),
                ContentHashRepr::of(produced.content_address()).expect("canonical address"),
                &snapshot,
                &policy,
                &mut original,
            )
            .expect_err("the actual complete Qwen4B resident cannot fit one4GiB policy");
        assert!(matches!(
            error,
            PluginRefusal::PluginRefused {
                status: Status::BUSY,
                ..
            }
        ));
        let original = original.expect("original budget refusal");
        assert!(matches!(
            original.completion,
            SourceModelBeginCompletion::Returned(Status::BUSY)
        ));
        assert!(original.output.load.is_null() && original.output.workspace.is_null());
        assert_eq!(
            adapter
                .placement_capabilities(device)
                .expect("free after policy refusal")
                .device_free,
            free_before.device_free
        );
        assert!(!adapter.terminally_fenced());
        println!(
            "hosting={} profile={:?} T={} Begin=BUSY original_cause=complete_budget arenas=absent",
            adapter.hosting().as_str(),
            model.profile(),
            positions
        );
        adapter
            .close_device(device)
            .expect("empty device closes after refusal");
        adapter
            .destroy(backend)
            .expect("empty backend owner retires");
        return Vec::new();
    }
    if produced
        .manifest()
        .tensors
        .iter()
        .any(|tensor| tensor.encoding == 185)
    {
        let actual_hash = snapshot
            .source_artifact_hash
            .to_hash()
            .expect("actual source identity");
        for (domain, version, mutate_digest, length_delta) in [
            ("foreign-artifact", 1, false, 0),
            ("gguf-artifact", 2, false, 0),
            ("gguf-artifact", 1, true, 0),
            ("gguf-artifact", 1, false, 1),
        ] {
            let mut foreign_source = snapshot;
            let mut digest = *actual_hash.digest();
            if mutate_digest {
                digest[31] ^= 1;
            }
            foreign_source.source_artifact_hash =
                ContentHashRepr::of(&tenta_core_types::ContentHash::new(
                    tenta_core_types::SchemaId::new(domain, version).expect("changed hash domain"),
                    digest,
                ))
                .expect("foreign source repr");
            foreign_source.source_artifact_length += length_delta;
            let mut reply = None;
            let refusal = adapter
                .begin_model_load(
                    device,
                    &context,
                    &produced
                        .manifest()
                        .encode()
                        .expect("actual affine manifest"),
                    ContentHashRepr::of(produced.content_address()).expect("affine address"),
                    &foreign_source,
                    &policy,
                    &mut reply,
                )
                .expect_err("affine frozen full identity is required before growth");
            assert!(matches!(
                refusal,
                PluginRefusal::PluginRefused {
                    status: Status::INVALID,
                    ..
                }
            ));
            let original = reply.expect("source refusal reply");
            assert!(matches!(
                original.completion,
                SourceModelBeginCompletion::Returned(Status::INVALID)
            ));
            assert!(original.output.load.is_null() && original.output.workspace.is_null());
            assert_eq!(
                adapter
                    .placement_capabilities(device)
                    .expect("free after foreign affine source")
                    .device_free,
                free_before.device_free
            );
            assert!(!adapter.terminally_fenced());
            context.source_operation.operation_nonce += 1;
        }
    }
    if refused_shapes {
        let page = free_before.allocation_granule;
        let arenas = produced
            .manifest()
            .spans
            .iter()
            .filter(|span| span.ordinal <= 1)
            .map(|span| span.length.div_ceil(page) * page)
            .sum::<u64>();
        for (layers, feed_forward) in [(23, 2048), (24, 4096)] {
            let before_shape = adapter
                .placement_capabilities(device)
                .expect("free before shape admission")
                .device_free;
            let mut inconsistent = snapshot;
            inconsistent.shape.layers = layers;
            inconsistent.shape.feed_forward = feed_forward;
            assert_eq!(inconsistent.shape_hash, snapshot.shape_hash);
            assert_eq!(inconsistent.snapshot_hash, snapshot.snapshot_hash);
            let mut original = None;
            let pending = adapter
                .begin_model_load(
                    device,
                    &context,
                    &produced
                        .manifest()
                        .encode()
                        .expect("unaltered canonical manifest"),
                    ContentHashRepr::of(produced.content_address()).expect("canonical address"),
                    &inconsistent,
                    &policy,
                    &mut original,
                )
                .expect("the structurally valid shape reaches authenticated Seal");
            produced
                .upload::<Box<dyn std::error::Error>>(model, |chunk| {
                    adapter
                        .write_model_chunk(
                            pending.load,
                            &context,
                            chunk.component,
                            chunk.offset,
                            chunk.bytes,
                            ContentHashRepr::of(&chunk.hash)?,
                        )
                        .map_err(|error| error.into())
                })
                .expect("unchanged authenticated model uploads");
            let before_seal = adapter
                .placement_capabilities(device)
                .expect("free before shape Seal")
                .device_free;
            let mut sealed = tenta_device::plugin::repr::ModelHandle::NULL;
            let seal = tenta_backend_cpu::plugin::model_artifact_load_table()
                .seal_model
                .expect("actual native Seal entry");
            assert_eq!(
                seal(pending.load, pending.workspace, &context, &mut sealed),
                Status::INVALID,
                "resident metadata must equal every snapshot shape field"
            );
            assert!(sealed.is_null());
            assert_eq!(
                adapter
                    .placement_capabilities(device)
                    .expect("physical poison drop")
                    .device_free,
                before_seal + arenas,
                "Seal poison refunds exactly the raw arenas and retains control/workspace promises"
            );
            for _ in 0..2 {
                adapter
                    .abort_model_load(pending.load, pending.workspace, &context)
                    .expect("shape-refused load has stable abort");
                assert_eq!(
                    adapter
                        .placement_capabilities(device)
                        .expect("free after abort")
                        .device_free,
                    before_shape - page,
                    "Abort retains one acknowledgment page and its repeat refunds nothing twice"
                );
            }
            assert!(!adapter.terminally_fenced());
            println!(
                "hosting={} shape_layers={} shape_ffn={} Seal=INVALID arenas_refunded={} ack={} abort=stable",
                adapter.hosting().as_str(),
                layers,
                feed_forward,
                arenas,
                page
            );
            context.source_operation.operation_nonce += 1;
        }
    }
    let mut original = None;
    let pair = adapter
        .begin_model_load(
            device,
            &context,
            &produced
                .manifest()
                .encode()
                .expect("actual canonical manifest"),
            ContentHashRepr::of(produced.content_address()).expect("canonical address"),
            &snapshot,
            &policy,
            &mut original,
        )
        .expect("canonical Begin works after the refused alternate schema");
    let constants_extent = produced
        .manifest()
        .spans
        .iter()
        .find(|span| span.ordinal == 1)
        .expect("actual constants span")
        .length as usize;
    let mut constants = vec![0; constants_extent];
    produced
        .upload::<Box<dyn std::error::Error>>(model, |chunk| {
            if chunk.component == COMPONENT_CONSTANTS {
                let start = chunk.offset as usize;
                constants[start..start + chunk.bytes.len()].copy_from_slice(chunk.bytes);
            }
            adapter
                .write_model_chunk(
                    pair.load,
                    &context,
                    chunk.component,
                    chunk.offset,
                    chunk.bytes,
                    ContentHashRepr::of(&chunk.hash)?,
                )
                .map_err(|error| error.into())
        })
        .expect("actual authenticated producer uploads");
    let resident = adapter
        .seal_model(pair.load, pair.workspace, &context)
        .expect("actual seal");
    let executable = adapter
        .compile_region(device, &ArtifactRepr::of(ContentHashRepr::ZERO, &[]))
        .expect("actual native executable");
    let input = adapter.alloc(device, 32).expect("ordinary input binding");
    let width = snapshot.shape.hidden as usize;
    let output = adapter
        .alloc(device, (width * 4) as u64)
        .expect("ordinary output binding");
    let allocations = [
        ExecutionBufferRepr {
            allocation: input,
            offset: 0,
            length: 32,
            slot: 0,
            access: ExecutionBufferRepr::ACCESS_READ,
        },
        ExecutionBufferRepr {
            allocation: output,
            offset: 0,
            length: (width * 4) as u64,
            slot: 1,
            access: ExecutionBufferRepr::ACCESS_WRITE,
        },
    ];
    adapter
        .bind(
            executable,
            &BindInfoRepr {
                struct_size: std::mem::size_of::<BindInfoRepr>(),
                constraint_profile: ProfileRefRepr::new(
                    "decoder",
                    1,
                    ContentHashRepr::ZERO,
                    ContentHashRepr::ZERO,
                )
                .expect("native decoder sentinel"),
                carries_exact_requirement: 0,
                security: world.security,
                allocations: SliceRepr::empty(),
            },
            &allocations,
        )
        .expect("actual stable buffer binding");
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: world.security,
        device_incarnation: device.generation(),
        model: resident,
        workspace: pair.workspace,
        slot: 0,
        reserved: 0,
    };
    adapter
        .bind_model(executable, &seat)
        .expect("actual admitted pair binding");
    let manifest = produced.manifest();
    let source = AdmittedSourceDescriptor {
        identity: admitted.source().clone(),
        length: admitted.source_length(),
    };
    let binding = BindingSchemaExpectation {
        id: manifest.binding_schema_id.clone(),
        version: manifest.binding_schema_version,
        hash: manifest.binding_schema_hash.clone(),
    };
    let metadata = ResidentMetadata::decode(
        produced.metadata(),
        &ResidentMetadataContext {
            profile: lookup_resident_profile(&manifest.profile).expect("actual resident profile"),
            manifest: Some(manifest),
            admitted_source: &source,
            expected_model_snapshot: admitted.hash(),
            expected_binding_schema: &binding,
        },
    )
    .expect("independently admitted actual metadata");
    let plan = mixed_plan(&metadata, &constants, |kind| match kind {
        Kind::Q8 => 272,
        Kind::Q4 => 144,
        Kind::Q5 => 176,
        Kind::Q6 => 210,
        Kind::Affine(setting) if matches!(setting.bits(), 4 | 8) && setting.group() == 64 => {
            setting.step_bytes()
        }
        _ => 0,
    })
    .expect("actual neutral mixed plan");
    let page = free_before.allocation_granule;
    let charge = |bytes: u64| bytes.div_ceil(page) * page;
    let raw_parameters = manifest
        .spans
        .iter()
        .filter(|span| span.ordinal <= 1)
        .map(|span| charge(span.length))
        .sum::<u64>();
    let vectors = charge((plan.vector_values.capacity() as u64) * 4);
    assert!(
        vectors > 0,
        "these actual plans retain decoded parameter vectors"
    );
    let ledger = adapter
        .get_placement_ledger(&seat)
        .expect("actual live parameter ledger");
    assert_eq!(ledger.weights, raw_parameters + vectors);
    assert_eq!(ledger.weights_on_card, raw_parameters + vectors);
    assert_eq!(
        ledger.live_card,
        ledger.weights + ledger.cache + ledger.working
    );
    println!(
        "hosting={} actual_parameter_backing={} raw_parameters={} vectors={} live={}",
        adapter.hosting().as_str(),
        ledger.weights,
        raw_parameters,
        vectors,
        ledger.live_card
    );
    let workspace = adapter
        .get_workspace_capacity(pair.workspace, &context)
        .expect("actual workspace");
    assert_eq!(workspace.served_window, positions);
    assert_eq!(workspace.seats, 1);
    let idle = adapter
        .get_seat_capacity(&seat)
        .expect("actual vacant seat");
    assert_eq!(idle.0.held_blocks, 0);
    assert_eq!(idle.0.minimum_prefill_chunk, 1);
    assert_eq!(idle.0.pool_blocks, positions.div_ceil(16));
    assert_eq!(idle.1.card_free_present, 0);
    assert_eq!(idle.1.kfd_available, 0);
    assert_eq!(idle.1.card_free, 0);
    let mut answers = vec![
        [
            ledger.weights,
            ledger.cache,
            ledger.working,
            ledger.live_card,
        ]
        .into_iter()
        .flat_map(|value| [value as u32, (value >> 32) as u32])
        .collect(),
    ];
    if !model.recognised().family.has_vocabulary_head() {
        let poison = 0x7fc0_a5a5;
        let mut selected = [f32::from_bits(poison)];
        let refusal = adapter
            .encode(
                executable,
                &seat,
                &[EncodeInput {
                    tokens: &[0],
                    output: EncodeOutput::SelectedLogits(&[0]),
                }],
                &mut [&mut selected],
            )
            .expect_err("the actual embedding-only profile has no vocabulary head");
        assert!(matches!(
            refusal,
            PluginRefusal::PluginRefused {
                status: Status::INVALID,
                ..
            }
        ));
        assert_eq!(selected[0].to_bits(), poison);
        assert_eq!(
            adapter
                .get_seat_capacity(&seat)
                .expect("seat after head refusal"),
            idle
        );
        let after = adapter
            .get_placement_ledger(&seat)
            .expect("ledger after head refusal");
        assert_eq!(
            (after.weights, after.cache, after.working, after.live_card),
            (
                ledger.weights,
                ledger.cache,
                ledger.working,
                ledger.live_card
            )
        );
        println!(
            "hosting={} actual_no_vocabulary_head=INVALID canary=unchanged",
            adapter.hosting().as_str()
        );
    }
    for &length in lengths {
        let tokens = vec![0; length];
        let mut values = vec![f32::from_bits(0x7fc0_a5a5); width];
        assert_eq!(
            adapter
                .encode(
                    executable,
                    &seat,
                    &[EncodeInput {
                        tokens: &tokens,
                        output: EncodeOutput::MeanHidden
                    }],
                    &mut [&mut values],
                )
                .expect("actual complete resident encoder"),
            1
        );
        assert!(values.iter().all(|value| value.is_finite()));
        assert!(values.iter().any(|value| *value != 0.0));
        assert_eq!(
            adapter
                .get_seat_capacity(&seat)
                .expect("vacant after actual encode"),
            idle
        );
        println!(
            "hosting={} profile={:?} source={} T={} width={} held=0",
            adapter.hosting().as_str(),
            model.profile(),
            admitted.source(),
            length,
            width
        );
        answers.push(values.iter().map(|value| value.to_bits()).collect());
    }
    for probe in probes {
        let (output, mut values) = match probe {
            Probe::Hidden(_) => (EncodeOutput::Hidden, vec![f32::NAN; width]),
            Probe::Mean(_) => (EncodeOutput::MeanHidden, vec![f32::NAN; width]),
            Probe::Selected(_, ids) => {
                (EncodeOutput::SelectedLogits(ids), vec![f32::NAN; ids.len()])
            }
        };
        assert_eq!(
            adapter
                .encode(
                    executable,
                    &seat,
                    &[EncodeInput {
                        tokens: probe.tokens(),
                        output,
                    }],
                    &mut [&mut values],
                )
                .expect("actual real-token encode"),
            1
        );
        assert!(values.iter().all(|value| value.is_finite()));
        assert_eq!(
            adapter
                .get_seat_capacity(&seat)
                .expect("vacant after a real-token encode"),
            idle
        );
        answers.push(values.iter().map(|value| value.to_bits()).collect());
    }
    if model.recognised().family.has_vocabulary_head() {
        let mut value = [f32::NAN];
        assert_eq!(
            adapter
                .encode(
                    executable,
                    &seat,
                    &[EncodeInput {
                        tokens: &[0],
                        output: EncodeOutput::SelectedLogits(&[0])
                    }],
                    &mut [&mut value]
                )
                .expect("actual declared vocabulary head row"),
            1
        );
        assert!(value[0].is_finite());
        assert_eq!(
            adapter
                .get_seat_capacity(&seat)
                .expect("vacant after selected row"),
            idle
        );
        answers.push(vec![value[0].to_bits()]);
    }
    adapter
        .release_workspace(pair.workspace, &context)
        .expect("actual workspace owner release");
    adapter
        .release_model(resident, &context)
        .expect("actual model owner release");
    adapter
        .unload_region(executable)
        .expect("actual executable pins retire");
    adapter.free(device, input).expect("ordinary input release");
    adapter
        .free(device, output)
        .expect("ordinary output release");
    adapter
        .close_device(device)
        .expect("actual device owner release");
    adapter
        .destroy(backend)
        .expect("actual backend owner release");
    answers
}

#[test]
#[ignore = "requires the exact admitted Gemma and Nemotron Q8 model files"]
fn actual_resident_encoders_answer_identically_in_process_and_worker() {
    let _lock = host::plugin_lock();
    let canonical = ManifestProducer::decoder_binding_schema().expect("canonical binding");
    let alternate = BindingSchema::seal(
        BindingSchemaId::new("foreign-decode").expect("alternate schema id"),
        BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .expect("genuinely sealed alternate schema");
    for (variable, expected, lengths) in [
        (
            "TF_CPU_GEMMA_Q8",
            FrozenModelProfile::EmbeddingGemma2Q8,
            &[1, 256, 512][..],
        ),
        (
            "TF_CPU_NEMOTRON_EMBED_Q8",
            FrozenModelProfile::NemotronEmbed1bQ8,
            &[1][..],
        ),
        (
            "TF_CPU_NEMOTRON_RERANK_Q8",
            FrozenModelProfile::NemotronRerank1bQ8,
            &[1][..],
        ),
    ] {
        let path = env::var_os(variable)
            .unwrap_or_else(|| panic!("set {variable} to the exact admitted model file"));
        let mut production = OriginalModelProduction::prepare(
            tenta_serving::moe_artifact::RoutedEngine::Absent { backend: "cpu" },
            tenta_serving::products::ProductTable::of_backend(
                tenta_serving::graph::CPU_REALIZATION_ID,
                tenta_serving::producer::WeightBridges::NONE,
            ),
        );
        assert!(
            ManifestProducer::admit_and_produce(
                &mut production,
                std::path::Path::new(&path),
                &canonical
            ),
            "actual production refused: {:?}",
            production.refusal()
        );
        let model = production.model().expect("original admitted model");
        assert_eq!(model.profile(), expected);
        let produced = production.produced().expect("actual canonical production");
        let foreign = ManifestProducer::produce(model, &alternate)
            .expect("actual alternate-schema production");
        assert_ne!(
            foreign.manifest().binding_schema_hash,
            produced.manifest().binding_schema_hash
        );
        for length in lengths {
            let lengths = std::slice::from_ref(length);
            host::reset();
            let mut adapter = hosting::in_process_adapter(1).expect("actual in-process adapter");
            let here = resident_answers(
                &mut adapter,
                model,
                produced,
                &foreign,
                lengths,
                &[],
                false,
                false,
            );
            drop(adapter);
            host::reset();
            let mut registry = AdapterRegistry::new();
            let generation = worker_generation(&mut registry);
            let (child, stream) = start_worker_with_generation(&generation.to_string(), true)
                .expect("genuine OS worker process with fixture-authorized source registration");
            let mut client = BridgeClient::new(stream, generation);
            let there = resident_answers(
                &mut client,
                model,
                produced,
                &foreign,
                lengths,
                &[],
                false,
                false,
            );
            client.shutdown().expect("the actual worker stopped");
            drop(client);
            assert!(wait_for_worker(child, WorkerProcessStatus::CleanShutdown).success());
            assert_eq!(
                here, there,
                "actual resident answer bits must agree across hosting modes"
            );
            host::reset();
        }
    }
}

#[test]
#[ignore = "requires the exact admitted canonical Gemma Q8 model file"]
fn actual_gemma_native_seal_refuses_unassociated_snapshot_shapes() {
    let _lock = host::plugin_lock();
    let canonical = ManifestProducer::decoder_binding_schema().expect("canonical binding");
    let alternate = BindingSchema::seal(
        BindingSchemaId::new("foreign-decode").expect("alternate schema id"),
        BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .expect("genuinely sealed alternate schema");
    let path = env::var_os("TF_CPU_GEMMA_Q8").expect("set TF_CPU_GEMMA_Q8 to the exact model file");
    let mut production = OriginalModelProduction::prepare(
        tenta_serving::moe_artifact::RoutedEngine::Absent { backend: "cpu" },
        tenta_serving::products::ProductTable::of_backend(
            tenta_serving::graph::CPU_REALIZATION_ID,
            tenta_serving::producer::WeightBridges::NONE,
        ),
    );
    assert!(ManifestProducer::admit_and_produce(
        &mut production,
        std::path::Path::new(&path),
        &canonical
    ));
    let model = production.model().expect("actual admitted model");
    assert_eq!(model.profile(), FrozenModelProfile::EmbeddingGemma2Q8);
    let produced = production.produced().expect("actual canonical production");
    let foreign = ManifestProducer::produce(model, &alternate).expect("alternate production");
    host::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("actual in-process adapter");
    let answers = resident_answers(
        &mut adapter,
        model,
        produced,
        &foreign,
        &[1],
        &[],
        true,
        false,
    );
    assert_eq!(
        answers
            .last()
            .expect("following canonical MeanHidden")
            .len(),
        512,
        "the following canonical MeanHidden retains its actual hidden width"
    );
    drop(adapter);
    host::reset();
}

#[test]
#[ignore = "requires one exact admitted kind3 Qwen/Jina Q8, Q5_K_M or pinned affine4/8 model"]
fn actual_dense_qwen3_consumers_execute_or_refuse_policy_identically_in_both_hosting_modes() {
    let _lock = host::plugin_lock();
    let path = env::var_os("TF_CPU_DENSE_QWEN3")
        .expect("set TF_CPU_DENSE_QWEN3 to one exact canonical inventory file");
    let canonical = ManifestProducer::decoder_binding_schema().expect("canonical schema");
    let alternate = BindingSchema::seal(
        BindingSchemaId::new("foreign-decode").expect("alternate schema"),
        BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .expect("genuine alternate binding");
    let mut production = OriginalModelProduction::prepare(
        tenta_serving::moe_artifact::RoutedEngine::Absent { backend: "cpu" },
        tenta_serving::products::ProductTable::of_backend(
            tenta_serving::graph::CPU_REALIZATION_ID,
            tenta_serving::producer::WeightBridges::NONE,
        ),
    );
    assert!(
        ManifestProducer::admit_and_produce(
            &mut production,
            std::path::Path::new(&path),
            &canonical
        ),
        "actual producer refusal {:?}",
        production.refusal()
    );
    let model = production.model().expect("actual admitted Qwen/Jina");
    assert!(matches!(
        model.profile(),
        FrozenModelProfile::JinaV5SmallRetrievalQ8
            | FrozenModelProfile::JinaV5SmallTextMatchingQ8
            | FrozenModelProfile::JinaRerankerV3Q8
            | FrozenModelProfile::JinaRerankerV3MlxQ8
            | FrozenModelProfile::Qwen3Reranker06BQ8
            | FrozenModelProfile::Qwen3Reranker4BQ8
            | FrozenModelProfile::Qwen3Reranker4BBf16
            | FrozenModelProfile::JinaV5SmallRetrievalMlx4Bit
            | FrozenModelProfile::JinaV5SmallRetrievalMlx8Bit
            | FrozenModelProfile::JinaV5SmallQ5Km
            | FrozenModelProfile::Qwen3Reranker06BQ5Km
    ));
    let produced = production.produced().expect("actual canonical manifest");
    let foreign = ManifestProducer::produce(model, &alternate).expect("actual alternate manifest");
    let budget_refusal = model.profile() == FrozenModelProfile::Qwen3Reranker4BQ8;
    host::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("in-process CPU adapter");
    let here = resident_answers(
        &mut adapter,
        model,
        produced,
        &foreign,
        &[1],
        &[],
        false,
        budget_refusal,
    );
    drop(adapter);
    host::reset();
    let mut registry = AdapterRegistry::new();
    let generation = worker_generation(&mut registry);
    let (child, stream) = start_worker_with_generation(&generation.to_string(), true)
        .expect("fixture-authorized actual process worker");
    let mut client = BridgeClient::new(stream, generation);
    let there = resident_answers(
        &mut client,
        model,
        produced,
        &foreign,
        &[1],
        &[],
        false,
        budget_refusal,
    );
    client.shutdown().expect("actual worker stopped");
    drop(client);
    assert!(wait_for_worker(child, WorkerProcessStatus::CleanShutdown).success());
    assert_eq!(
        here, there,
        "actual output bits and owned live holdings agree across hosting modes"
    );
    host::reset();
}

// ---- K-quant encoder files against the independent reference (TF-P02-137) ----------------------

/// A local model file: the environment variable when set, else the default path.
fn local_model(variable: &str, default: &str) -> std::path::PathBuf {
    env::var_os(variable).map_or_else(|| std::path::PathBuf::from(default), Into::into)
}

/// The evidence directory of a card, beside the runtime workspace.
fn evidence(path: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../evidence")
        .join(path)
}

fn ids(text: &str) -> Vec<u32> {
    text.split(',')
        .map(|id| id.parse().expect("a token id"))
        .collect()
}

fn cosine(left: &[f32], right: &[f32]) -> f64 {
    let dot: f64 = left
        .iter()
        .zip(right)
        .map(|(a, b)| f64::from(*a) * f64::from(*b))
        .sum();
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (norm(left) * norm(right))
}

/// Produces `path`'s canonical manifest and answers `probes` through the in-process adapter and
/// through a worker process; the two must agree bit for bit. Returns the probe answers.
fn k_quant_answers(
    path: &std::path::Path,
    expected: FrozenModelProfile,
    probes: &[Probe],
) -> Vec<Vec<f32>> {
    let canonical = ManifestProducer::decoder_binding_schema().expect("canonical schema");
    let alternate = BindingSchema::seal(
        BindingSchemaId::new("foreign-decode").expect("alternate schema"),
        BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .expect("genuine alternate binding");
    let mut production = OriginalModelProduction::prepare(
        tenta_serving::moe_artifact::RoutedEngine::Absent { backend: "cpu" },
        tenta_serving::products::ProductTable::of_backend(
            tenta_serving::graph::CPU_REALIZATION_ID,
            tenta_serving::producer::WeightBridges::NONE,
        ),
    );
    assert!(
        ManifestProducer::admit_and_produce(&mut production, path, &canonical),
        "actual producer refusal {:?}",
        production.refusal()
    );
    let model = production.model().expect("actual admitted K-quant model");
    assert_eq!(model.profile(), expected);
    let produced = production.produced().expect("actual canonical manifest");
    let foreign = ManifestProducer::produce(model, &alternate).expect("actual alternate manifest");
    let mut encodings = std::collections::BTreeMap::new();
    for tensor in &produced.manifest().tensors {
        *encodings.entry(tensor.encoding).or_insert(0_usize) += 1;
    }
    println!("profile={expected:?} manifest_encodings={encodings:?}");
    host::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("in-process CPU adapter");
    let started = Instant::now();
    let here = resident_answers(
        &mut adapter,
        model,
        produced,
        &foreign,
        &[1],
        probes,
        false,
        false,
    );
    println!(
        "hosting=in-process profile={expected:?} probes={} elapsed_ms={}",
        probes.len(),
        started.elapsed().as_millis()
    );
    drop(adapter);
    host::reset();
    let mut registry = AdapterRegistry::new();
    let generation = worker_generation(&mut registry);
    let (child, stream) = start_worker_with_generation(&generation.to_string(), true)
        .expect("fixture-authorized actual process worker");
    let mut client = BridgeClient::new(stream, generation);
    let there = resident_answers(
        &mut client,
        model,
        produced,
        &foreign,
        &[1],
        probes,
        false,
        false,
    );
    client.shutdown().expect("actual worker stopped");
    drop(client);
    assert!(wait_for_worker(child, WorkerProcessStatus::CleanShutdown).success());
    assert_eq!(
        here, there,
        "K-quant resident answers and holdings agree across hosting modes bit for bit"
    );
    host::reset();
    // `answers` is the ledger row, one row a zero-token length, then one a probe, then the
    // selected head row when the profile has one.
    let first = 2;
    here[first..first + probes.len()]
        .iter()
        .map(|row| row.iter().map(|bits| f32::from_bits(*bits)).collect())
        .collect()
}

/// **The dense `qwen3` K-quant files run on the native CPU encoder** (TF-P02-137): Jina v5 small
/// `Q5_K_M` (`Q5_K` 121 and `Q6_K` 8 rows) and Qwen3-Reranker 0.6B `Q5_K_M` (its head tied to the
/// `Q6_K` embedding), each in both hosting modes, against the frozen output of the independent
/// reference (`tenta_reference::qwen3`, f64 reductions) on the very same files
/// (`evidence/TF-P02-079/reference-v1`, SHA-256 named in their headers): the last position's
/// hidden state by cosine, the reranker's `yes` and `no` logits by absolute difference.
#[test]
#[ignore = "reads the local Q5_K_M Jina and Qwen3 reranker files (TF_CPU_JINA_Q5KM, TF_CPU_QWEN3_RERANKER_Q5KM)"]
fn actual_dense_qwen3_k_quant_files_answer_the_reference_in_both_hosting_modes() {
    let _lock = host::plugin_lock();
    let tokens = std::fs::read_to_string(evidence("TF-P02-079/eval-set-v1-tokens.txt"))
        .expect("the frozen evaluation tokens");
    let select = |word: &str| -> u32 {
        tokens
            .lines()
            .find_map(|line| line.strip_prefix(&format!("select {word} ")))
            .expect("a select line")
            .trim()
            .parse()
            .expect("a selected id")
    };
    let (yes, no) = (select("yes"), select("no"));

    let embed: Vec<(String, Vec<u32>)> = tokens
        .lines()
        .filter_map(|line| line.strip_prefix("embed "))
        .map(|rest| {
            let (index, list) = rest.split_once(' ').expect("an embed line");
            (index.to_owned(), ids(list))
        })
        .collect();
    let reference =
        std::fs::read_to_string(evidence("TF-P02-079/reference-v1/jina-v5-small-embed.txt"))
            .expect("the frozen Jina reference");
    let expected: Vec<Vec<f32>> = embed
        .iter()
        .map(|(index, _)| {
            let line = reference
                .lines()
                .find(|line| line.starts_with(&format!("embed {index} ")))
                .expect("a reference row");
            line.split_once("hidden=")
                .expect("hidden values")
                .1
                .split(',')
                .map(|hex| f32::from_bits(u32::from_str_radix(hex, 16).expect("hex bits")))
                .collect()
        })
        .collect();
    let probes: Vec<Probe> = embed
        .iter()
        .map(|(_, t)| Probe::Hidden(t.clone()))
        .collect();
    let answers = k_quant_answers(
        &local_model(
            "TF_CPU_JINA_Q5KM",
            tenta_test_models::path("bench/jina-v5-small-retrieval-Q5_K_M.gguf"),
        ),
        FrozenModelProfile::JinaV5SmallQ5Km,
        &probes,
    );
    let mut worst = 1.0_f64;
    for ((index, input), (answer, want)) in embed.iter().zip(answers.iter().zip(&expected)) {
        let value = cosine(answer, want);
        let largest = answer
            .iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        println!(
            "jina-q5km embed {index} tokens={} cosine={value:.9} max_abs_diff={largest:.3e}",
            input.len()
        );
        worst = worst.min(value);
    }
    println!("jina-q5km worst_cosine={worst:.9}");
    assert!(
        worst >= 0.9999,
        "Jina Q5_K_M hidden state against the reference: {worst}"
    );

    let pairs: Vec<(String, Vec<u32>)> = tokens
        .lines()
        .filter_map(|line| line.strip_prefix("rerank "))
        .map(|rest| {
            let mut parts = rest.splitn(3, ' ');
            let case = parts.next().expect("case");
            let document = parts.next().expect("document");
            (
                format!("{case} {document}"),
                ids(parts.next().expect("ids")),
            )
        })
        .collect();
    let reference = std::fs::read_to_string(evidence(
        "TF-P02-079/reference-v1/qwen3-reranker-rerank.txt",
    ))
    .expect("the frozen reranker reference");
    let probes: Vec<Probe> = pairs
        .iter()
        .map(|(_, t)| Probe::Selected(t.clone(), vec![yes, no]))
        .collect();
    let answers = k_quant_answers(
        &local_model(
            "TF_CPU_QWEN3_RERANKER_Q5KM",
            tenta_test_models::path("bench/Qwen3-Reranker-0.6B-q5_k_m.gguf"),
        ),
        FrozenModelProfile::Qwen3Reranker06BQ5Km,
        &probes,
    );
    let mut largest = 0.0_f64;
    for ((case, input), answer) in pairs.iter().zip(&answers) {
        let line = reference
            .lines()
            .find(|line| line.starts_with(&format!("rerank {case} ")))
            .expect("a reference rerank row");
        let field = |name: &str| -> f64 {
            line.split(' ')
                .find_map(|part| part.strip_prefix(&format!("{name}=")))
                .expect("a reference field")
                .parse()
                .expect("a reference number")
        };
        let (want_yes, want_no) = (field("yes"), field("no"));
        let (got_yes, got_no) = (f64::from(answer[0]), f64::from(answer[1]));
        let margin = |y: f64, n: f64| 1.0 / (1.0 + (n - y).exp());
        let difference = (got_yes - want_yes).abs().max((got_no - want_no).abs());
        largest = largest.max(difference);
        println!(
            "reranker-q5km rerank {case} tokens={} yes={got_yes:.6}/{want_yes:.6} no={got_no:.6}/{want_no:.6} \
             score={:.9}/{:.9} max_abs_logit_diff={difference:.3e}",
            input.len(),
            margin(got_yes, got_no),
            margin(want_yes, want_no)
        );
    }
    println!("reranker-q5km largest_logit_diff={largest:.3e}");
    assert!(
        largest <= 0.01,
        "reranker logits against the reference: {largest}"
    );
}

/// **The Gemma text encoder's published K-quant files** (`UD-Q4_K_XL`, `UD-Q5_K_XL`) and the
/// converted `UD-Q6_K_XL` run on the native CPU encoder in both hosting modes, bit-identically,
/// over the first inputs of the frozen Gemma token list; their quality against the reference is
/// the HTTP cell's (`/v1/embeddings` projects and normalizes on the host).
#[test]
#[ignore = "reads the local EmbeddingGemma 2 UD K-quant files (TF_CPU_GEMMA_UD_Q4, _Q5, _Q6)"]
fn actual_gemma_k_quant_files_encode_identically_in_both_hosting_modes() {
    let _lock = host::plugin_lock();
    let tokens = std::fs::read_to_string(evidence("TF-P02-089/tokens-v1.txt"))
        .expect("the frozen Gemma tokens");
    let probes: Vec<Probe> = tokens
        .lines()
        .filter_map(|line| line.strip_prefix("embed "))
        .take(4)
        .map(|rest| Probe::Mean(ids(rest.split_once(' ').expect("an embed line").1)))
        .collect();
    for (variable, default, expected) in [
        (
            "TF_CPU_GEMMA_UD_Q4",
            tenta_test_models::path(
                "tf-model-cache/embeddinggemma2-ud-q4kxl/embeddinggemma-2-UD-Q4_K_XL.gguf",
            ),
            FrozenModelProfile::EmbeddingGemma2UdQ4KXl,
        ),
        (
            "TF_CPU_GEMMA_UD_Q5",
            tenta_test_models::path(
                "tf-model-cache/embeddinggemma2-ud-q5kxl/embeddinggemma-2-UD-Q5_K_XL.gguf",
            ),
            FrozenModelProfile::EmbeddingGemma2UdQ5KXl,
        ),
        (
            "TF_CPU_GEMMA_UD_Q6",
            tenta_test_models::path("bench/embeddinggemma-2-UD-Q6_K_XL-q8-ple.gguf"),
            FrozenModelProfile::EmbeddingGemma2UdQ6KXlQ8Ple,
        ),
    ] {
        let answers = k_quant_answers(&local_model(variable, default), expected, &probes);
        for (probe, answer) in probes.iter().zip(&answers) {
            assert!(answer.iter().any(|value| *value != 0.0));
            println!(
                "profile={expected:?} tokens={} mean_hidden_width={}",
                probe.tokens().len(),
                answer.len()
            );
        }
    }
}

// ---- the vision tower over the worker bridge (ADR-0065, profile kind 10) ------------------------

#[allow(dead_code)]
#[path = "../src/vision_tiny_mmproj.rs"]
mod vision_tiny_mmproj;

/// **Every answer the vision tower's words give, through one hosting mode**: the profile's
/// capability row, the load, the region, the placement ledger's figures, two windows appended into
/// one seat and one into another, each refusal's status, `drop_cross` and a refill, the seat words,
/// and the release. The rows a seat holds are no word's answer, so the comparison is of everything
/// the words say about them.
fn vision_answers(
    adapter: &mut dyn WorkerTransport,
    artifact: &tenta_serving::vision_artifact::VisionArtifact,
    file: &[u8],
) -> Vec<String> {
    use tenta_device::plugin::repr::FeatureWindowInput;
    let world = CpuWorld::fixed();
    let generation = u32::try_from(adapter.generation()).expect("CPU generation");
    let backend = adapter
        .create(world.create_info(generation))
        .expect("the backend");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("the device");
    let installation = SourceOperationContext {
        struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
        revision: 1,
        reserved: 0,
        endpoint_id: 91,
        parent_incarnation: 1,
        row_id: 0,
        row_incarnation: 0,
        transport_incarnation: adapter.generation(),
        operation_nonce: 0,
    };
    static PARENT: u8 = 1;
    let endpoint = SourceParentEndpoint {
        struct_size: std::mem::size_of::<SourceParentEndpoint>(),
        revision: 1,
        reserved: 0,
        context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
        callback: Some(resident_transport_parent_is_not_a_source_authority),
    };
    let mut installed = None;
    adapter
        .install_source_parent(device, &endpoint, &installation, &mut installed)
        .expect("installed");
    assert!(matches!(
        installed,
        Some(SourceParentInstallReply::Returned(Status::OK))
    ));
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: world.security,
        device_incarnation: device.generation(),
        source_operation: SourceOperationContext {
            row_id: 1,
            row_incarnation: 1,
            operation_nonce: 1,
            ..installation
        },
    };
    let mut answers = Vec::new();
    let snapshot = artifact.load_snapshot().expect("the snapshot");
    let capability = adapter
        .get_model_load_capability(device, snapshot.profile, &context.source_operation)
        .expect("the tower's capability row");
    answers.push(format!(
        "capability encodings={:#x} classes={:#x}",
        capability.supported_encodings, capability.supported_schedule_classes
    ));
    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 2,
        seats_reserved: 0,
        selected_context: 64,
        prefill_chunk_tokens: 64,
    };
    let manifest = &artifact.manifest;
    let mut original = None;
    let pair = adapter
        .begin_model_load(
            device,
            &context,
            &manifest.encode().expect("encoded"),
            ContentHashRepr::of(&manifest.content_address().expect("an address")).expect("a hash"),
            &snapshot,
            &policy,
            &mut original,
        )
        .expect("begun");
    artifact
        .for_each_chunk(file, |component, offset, bytes, chunk| {
            adapter
                .write_model_chunk(
                    pair.load,
                    &context,
                    component,
                    offset,
                    bytes,
                    ContentHashRepr::of(&chunk).expect("a hash"),
                )
                .expect("a chunk written");
            Ok(())
        })
        .expect("the artifact's chunks");
    let model = adapter
        .seal_model(pair.load, pair.workspace, &context)
        .expect("sealed");
    let executable = adapter
        .compile_region(device, &ArtifactRepr::of(ContentHashRepr::ZERO, &[]))
        .expect("a resident executable");
    let input = adapter.alloc(device, 64).expect("an input");
    let output = adapter.alloc(device, 64).expect("an output");
    let allocations = [
        ExecutionBufferRepr::new(input, 0, 64, 0, ExecutionBufferRepr::ACCESS_READ),
        ExecutionBufferRepr::new(output, 0, 64, 1, ExecutionBufferRepr::ACCESS_WRITE),
    ];
    adapter
        .bind(
            executable,
            &BindInfoRepr {
                struct_size: std::mem::size_of::<BindInfoRepr>(),
                constraint_profile: ProfileRefRepr::new(
                    "decoder",
                    1,
                    ContentHashRepr::ZERO,
                    ContentHashRepr::ZERO,
                )
                .expect("the decoder profile"),
                carries_exact_requirement: 0,
                security: world.security,
                allocations: SliceRepr::empty(),
            },
            &allocations,
        )
        .expect("bound");
    let seat = |slot: u32| SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: world.security,
        device_incarnation: device.generation(),
        model,
        workspace: pair.workspace,
        slot,
        reserved: 0,
    };
    adapter
        .bind_model(executable, &seat(0))
        .expect("the executable bound to the tower");
    answers.push(format!(
        "region {:?}",
        adapter.get_cross_region(&seat(0)).expect("the region")
    ));
    let ledger = adapter.get_placement_ledger(&seat(0)).expect("the ledger");
    answers.push(format!(
        "ledger weights={} cache={} working={} total={} consistent={}",
        ledger.weights, ledger.cache, ledger.working, ledger.on_card_total, ledger.consistent
    ));
    let patch = vision_tiny_mmproj::TINY.4 as usize;
    let values = (3 * patch * patch) as u32;
    let first = vision_tiny_mmproj::synthetic_patches(4, 2, patch);
    let second = vision_tiny_mmproj::synthetic_patches(2, 2, patch);
    let mel = vec![0.0_f32; 80 * 3000];
    let mut poisoned = first.clone();
    poisoned[3] = f32::NAN;
    let encode = |adapter: &mut dyn WorkerTransport, slot: u32, window: FeatureWindowInput<'_>| {
        let answer = adapter
            .encode_features(executable, &seat(slot), &window)
            .map_err(|refusal| refusal.status());
        format!("encode slot={slot} {answer:?}")
    };
    let windows = [
        (0, FeatureWindowInput::image(4, 2, values, &first)),
        (0, FeatureWindowInput::image(2, 2, values, &second)),
        (1, FeatureWindowInput::image(4, 2, values, &first)),
        (0, FeatureWindowInput::mel(80, 3000, &mel)),
        (0, FeatureWindowInput::image(4, 2, 64, &mel[..8 * 64])),
        (
            0,
            FeatureWindowInput::image(3, 2, values, &mel[..6 * values as usize]),
        ),
        (
            0,
            FeatureWindowInput::image(10, 8, values, &mel[..80 * values as usize]),
        ),
        (0, FeatureWindowInput::image(4, 2, values, &poisoned)),
    ];
    for (slot, window) in windows {
        answers.push(encode(adapter, slot, window));
    }
    answers.push(format!("drop {:?}", adapter.drop_cross(&seat(0)).is_ok()));
    answers.push(encode(
        adapter,
        0,
        FeatureWindowInput::image(4, 2, values, &first),
    ));
    answers.push(format!(
        "truncate to one {:?}, to zero {:?}",
        adapter
            .truncate_seat(&seat(0), 1)
            .map_err(|refusal| refusal.status()),
        adapter
            .truncate_seat(&seat(0), 0)
            .map_err(|refusal| refusal.status())
    ));
    answers.push(format!(
        "release seat {:?}",
        adapter.release_seat(&seat(1)).is_ok()
    ));
    adapter
        .release_workspace(pair.workspace, &context)
        .expect("the workspace released");
    adapter
        .release_model(model, &context)
        .expect("the model released");
    adapter.unload_region(executable).expect("unloaded");
    adapter.free(device, input).expect("the input freed");
    adapter.free(device, output).expect("the output freed");
    adapter.close_device(device).expect("the device closed");
    adapter.destroy(backend).expect("the backend destroyed");
    answers
}

/// **The vision tower's words answer identically in process and in a worker** (ADR-0065, profile
/// kind 10): a tiny `qwen3vl_merger` mmproj loaded through the model-load words over the bridge,
/// image windows appended, every refusal's status, the region and the ledger's figures, the same in
/// both hosting modes.
#[test]
fn the_vision_tower_answers_identically_in_process_and_worker() {
    let _lock = host::plugin_lock();
    let path = std::env::temp_dir().join(format!(
        "tenta-cpu-conformance-vision-{}.gguf",
        std::process::id()
    ));
    vision_tiny_mmproj::write_tiny_mmproj(&path);
    let made = tenta_serving::vision_artifact::vision_artifact_from_path(&path);
    let _ = std::fs::remove_file(&path);
    let (artifact, file) = made.expect("the tiny artifact");
    host::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("an in-process adapter");
    let here = vision_answers(&mut adapter, &artifact, &file);
    drop(adapter);
    host::reset();
    let mut registry = AdapterRegistry::new();
    let generation = worker_generation(&mut registry);
    let (child, stream) = start_worker_with_generation(&generation.to_string(), true)
        .expect("a worker process with fixture-authorized source registration");
    let mut client = BridgeClient::new(stream, generation);
    let there = vision_answers(&mut client, &artifact, &file);
    client.shutdown().expect("the worker stopped");
    drop(client);
    assert!(wait_for_worker(child, WorkerProcessStatus::CleanShutdown).success());
    for line in &here {
        println!("{line}");
    }
    assert!(here.iter().any(|line| line == "encode slot=0 Ok(2)"));
    let refused = format!("encode slot=0 {:?}", Err::<u64, Status>(Status::INVALID));
    assert_eq!(here.iter().filter(|line| **line == refused).count(), 5);
    // the ledger reads the operating system's figures at the moment; only the owned ones compare
    let owned = |answers: &[String]| -> Vec<String> {
        answers
            .iter()
            .map(|line| {
                if line.starts_with("ledger") {
                    line.split(" total=").next().unwrap_or_default().to_owned()
                } else {
                    line.clone()
                }
            })
            .collect()
    };
    assert_eq!(
        owned(&here),
        owned(&there),
        "the words answer alike in both hosting modes"
    );
    host::reset();
}

/// A qwen35-hybrid's snapshot, its recurrence declared.
fn hybrid_snapshot(snapshot: &AdmittedModelSnapshot) -> ModelSnapshotRepr {
    let hash =
        |value: &tenta_serving::ContentHash| ContentHashRepr::of(value).expect("snapshot hash");
    let shape = snapshot.shape();
    let recurrence = shape.recurrence.expect("a hybrid declares its recurrence");
    let mut repr = resident_snapshot_shape(snapshot);
    repr.shape.recurrence_present = 1;
    repr.shape.recurrence_state = recurrence.state as u64;
    repr.shape.recurrence_key_heads = recurrence.key_heads as u64;
    repr.shape.recurrence_value_heads = recurrence.value_heads as u64;
    repr.shape.recurrence_conv_kernel = recurrence.conv_kernel as u64;
    repr.shape.recurrence_full_attention_interval = recurrence.full_attention_interval as u64;
    repr.snapshot_hash = hash(snapshot.hash());
    repr
}

/// The snapshot fields every resident shares, the recurrence left zero.
fn resident_snapshot_shape(snapshot: &AdmittedModelSnapshot) -> ModelSnapshotRepr {
    let hash =
        |value: &tenta_serving::ContentHash| ContentHashRepr::of(value).expect("snapshot hash");
    let shape = snapshot.shape();
    ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: hash(snapshot.source()),
        source_artifact_length: snapshot.source_length(),
        profile: ProfileRefRepr::new(
            &snapshot.profile().name,
            snapshot.profile().version,
            hash(&snapshot.profile().body_hash),
            hash(&snapshot.profile().schema_ref),
        )
        .expect("actual admitted profile"),
        shape_hash: hash(snapshot.shape_hash()),
        shape: ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: shape.layers as u64,
            hidden: shape.hidden as u64,
            feed_forward: shape.feed_forward as u64,
            query_heads: shape.query_heads as u64,
            kv_heads: shape.kv_heads as u64,
            head_dim: shape.head_dim as u64,
            kv_elements: shape.kv_elements as u64,
            rotary_dim: shape.rotary_dim as u64,
            rope_base_bits: shape.rope_base.to_bits(),
            epsilon_bits: shape.epsilon.to_bits(),
            context: shape.context as u64,
            vocabulary: shape.vocabulary as u64,
            recurrence_present: 0,
            recurrence_reserved: 0,
            recurrence_state: 0,
            recurrence_key_heads: 0,
            recurrence_value_heads: 0,
            recurrence_conv_kernel: 0,
            recurrence_full_attention_interval: 0,
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::NONE,
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::NONE,
        },
        pinned_model_hash: hash(snapshot.model_pin()),
        pinned_processors_hash: hash(snapshot.processors_pin()),
        pinned_configuration_hash: hash(snapshot.configuration_pin()),
        snapshot_hash: hash(snapshot.hash()),
    }
}

/// FNV-1a over a row's bits.
fn row_digest(row: &[f32]) -> u64 {
    row.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, value| {
        value
            .to_bits()
            .to_le_bytes()
            .iter()
            .fold(hash, |hash, byte| {
                (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
            })
    })
}

fn greedy(row: &[f32]) -> u32 {
    row.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (index, value)| {
            if *value > best.1 {
                (index, *value)
            } else {
                best
            }
        })
        .0 as u32
}

/// **A qwen35-hybrid loaded through `adapter` and served on two seats** (TF-P02-104 slice 3):
/// interleaved prompt chunks through `prefill_rows`, then `steps` greedy batched decodes through
/// `step_rows`. Answers every row's digest and greedy token, in order.
fn hybrid_rows(
    adapter: &mut dyn WorkerTransport,
    model: &AdmittedModel,
    produced: &ProducedManifest,
    prompts: &[Vec<u32>; 2],
    steps: usize,
) -> Vec<(u64, u32)> {
    let world = CpuWorld::fixed();
    let generation = u32::try_from(adapter.generation()).expect("CPU generation");
    let backend = adapter
        .create(world.create_info(generation))
        .expect("actual backend");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("actual opened device");
    let installation = SourceOperationContext {
        struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
        revision: 1,
        reserved: 0,
        endpoint_id: 91,
        parent_incarnation: 1,
        row_id: 0,
        row_incarnation: 0,
        transport_incarnation: adapter.generation(),
        operation_nonce: 0,
    };
    static PARENT: u8 = 1;
    let endpoint = SourceParentEndpoint {
        struct_size: std::mem::size_of::<SourceParentEndpoint>(),
        revision: 1,
        reserved: 0,
        context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
        callback: Some(resident_transport_parent_is_not_a_source_authority),
    };
    let mut installed = None;
    adapter
        .install_source_parent(device, &endpoint, &installation, &mut installed)
        .expect("actual borrowed transport installation");
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: world.security,
        device_incarnation: device.generation(),
        source_operation: SourceOperationContext {
            row_id: 1,
            row_incarnation: 1,
            operation_nonce: 1,
            ..installation
        },
    };
    let snapshot = hybrid_snapshot(&model.snapshot().expect("completed actual snapshot"));
    let positions = 1024_u64;
    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 2,
        seats_reserved: 0,
        selected_context: positions,
        prefill_chunk_tokens: 256,
    };
    let mut reply = None;
    let pair = adapter
        .begin_model_load(
            device,
            &context,
            &produced.manifest().encode().expect("actual manifest"),
            ContentHashRepr::of(produced.content_address()).expect("an address"),
            &snapshot,
            &policy,
            &mut reply,
        )
        .expect("the hybrid begins");
    produced
        .upload(model, |chunk| -> Result<(), Box<dyn std::error::Error>> {
            adapter
                .write_model_chunk(
                    pair.load,
                    &context,
                    chunk.component,
                    chunk.offset,
                    chunk.bytes,
                    ContentHashRepr::of(&chunk.hash)?,
                )
                .map_err(|refusal| format!("{refusal:?}"))?;
            Ok(())
        })
        .expect("every chunk written");
    let resident = adapter
        .seal_model(pair.load, pair.workspace, &context)
        .expect("the hybrid sealed");
    let executable = adapter
        .compile_region(device, &ArtifactRepr::NULL)
        .expect("a resident executable");
    let input = adapter.alloc(device, 4096).expect("an input");
    let output = adapter.alloc(device, 4096).expect("an output");
    let buffers = [
        ExecutionBufferRepr::new(input, 0, 4096, 0, ExecutionBufferRepr::ACCESS_READ),
        ExecutionBufferRepr::new(output, 0, 4096, 1, ExecutionBufferRepr::ACCESS_WRITE),
    ];
    let info = BindInfoRepr {
        struct_size: std::mem::size_of::<BindInfoRepr>(),
        constraint_profile: ProfileRefRepr::new(
            "decoder",
            1,
            ContentHashRepr::ZERO,
            ContentHashRepr::ZERO,
        )
        .expect("the decoder profile"),
        carries_exact_requirement: 0,
        security: world.security,
        allocations: SliceRepr::empty(),
    };
    adapter.bind(executable, &info, &buffers).expect("bound");
    let seat = |slot: u32| SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: world.security,
        device_incarnation: device.generation(),
        model: resident,
        workspace: pair.workspace,
        slot,
        reserved: 0,
    };
    adapter
        .bind_model(executable, &seat(0))
        .expect("bound to the hybrid");
    let vocabulary = snapshot.shape.vocabulary as usize;
    let mut answers = Vec::new();
    let mut rows = vec![vec![0.0_f32; vocabulary]; 2];
    let cut = prompts[0].len() / 2;
    let first = [
        tenta_device::plugin::repr::PrefillChunkInput {
            slot: 0,
            decides: false,
            decode_row: false,
            first_position: 0,
            tokens: &prompts[0][..cut],
            prompt_end: prompts[0][..cut].len() as u64,
        },
        tenta_device::plugin::repr::PrefillChunkInput {
            slot: 1,
            decides: true,
            decode_row: false,
            first_position: 0,
            tokens: &prompts[1],
            prompt_end: prompts[1].len() as u64,
        },
    ];
    {
        let mut destinations: Vec<&mut [f32]> =
            rows[1..].iter_mut().map(Vec::as_mut_slice).collect();
        adapter
            .prefill_rows(executable, &seat(0), &first, &mut destinations)
            .expect("two seats' first chunks");
    }
    let rest = [tenta_device::plugin::repr::PrefillChunkInput {
        slot: 0,
        decides: true,
        decode_row: false,
        first_position: cut as u64,
        tokens: &prompts[0][cut..],
        prompt_end: cut as u64 + prompts[0][cut..].len() as u64,
    }];
    {
        let mut destinations: Vec<&mut [f32]> =
            rows[..1].iter_mut().map(Vec::as_mut_slice).collect();
        adapter
            .prefill_rows(executable, &seat(0), &rest, &mut destinations)
            .expect("the first prompt's rest");
    }
    let mut next = [greedy(&rows[0]), greedy(&rows[1])];
    for row in &rows {
        answers.push((row_digest(row), greedy(row)));
    }
    for step in 0..steps {
        let batch: Vec<tenta_device::plugin::repr::BatchedStepRepr> = (0..2)
            .map(|slot| tenta_device::plugin::repr::BatchedStepRepr {
                struct_size: std::mem::size_of::<tenta_device::plugin::repr::BatchedStepRepr>(),
                slot,
                token: next[slot as usize],
                position: (prompts[slot as usize].len() + step) as u64,
            })
            .collect();
        let mut presence = [0_u8; 2];
        {
            let mut destinations: Vec<&mut [f32]> =
                rows.iter_mut().map(Vec::as_mut_slice).collect();
            adapter
                .step_rows(
                    executable,
                    &seat(0),
                    &batch,
                    &mut destinations,
                    &mut presence,
                )
                .expect("a batched decode");
        }
        for (slot, row) in rows.iter().enumerate() {
            next[slot] = greedy(row);
            answers.push((row_digest(row), next[slot]));
        }
    }
    // a recurrent seat is cut to nothing or to its end, never between
    let held = (prompts[1].len() + steps) as u64;
    assert!(adapter.truncate_seat(&seat(1), held - 1).is_err());
    assert_eq!(adapter.truncate_seat(&seat(1), held).expect("no-op"), 0);
    adapter.release_seat(&seat(1)).expect("released");
    adapter
        .release_workspace(pair.workspace, &context)
        .expect("actual workspace owner release");
    adapter
        .release_model(resident, &context)
        .expect("actual model owner release");
    adapter.unload_region(executable).expect("unloaded");
    adapter.free(device, input).expect("freed");
    adapter.free(device, output).expect("freed");
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
    answers
}

/// **A qwen35-hybrid answers the same rows in process and in a worker process** (TF-P02-104 slice
/// 3): two seats with interleaved prompt chunks and batched greedy decodes, every row's bits equal
/// across the two hosting modes.
#[test]
#[ignore = "reads Qwen3.5-0.8B (TENTA_QWEN35_08B, default <test models>/bench/Qwen3.5-0.8B-Q4_K_M.gguf)"]
fn actual_qwen35_hybrid_answers_identically_in_process_and_worker() {
    let _lock = host::plugin_lock();
    let path = env::var_os("TENTA_QWEN35_08B").map_or_else(
        || std::path::PathBuf::from(tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf")),
        std::path::PathBuf::from,
    );
    let canonical = ManifestProducer::decoder_binding_schema().expect("canonical binding");
    let mut production = OriginalModelProduction::prepare(
        tenta_serving::moe_artifact::RoutedEngine::Absent { backend: "cpu" },
        tenta_serving::products::ProductTable::of_backend(
            tenta_serving::graph::CPU_REALIZATION_ID,
            tenta_serving::producer::WeightBridges::NONE,
        ),
    );
    assert!(
        ManifestProducer::admit_and_produce(&mut production, &path, &canonical),
        "actual production refused: {:?}",
        production.refusal()
    );
    let model = production.model().expect("original admitted model");
    let produced = production.produced().expect("actual canonical production");
    let encode = |text: &str| -> Vec<u32> {
        use tenta_serving::ports::PromptEncoder;
        model
            .encoder_without_framing()
            .expect("an encoder")
            .encode(&tenta_serving::PromptText::markup(text))
            .expect("encoded")
    };
    let prompts = [
        encode(
            "<|im_start|>user\nExplain in a few sentences why the sky is blue during the day and \
             red at sunset.<|im_end|>\n<|im_start|>assistant\n",
        ),
        encode("The first ten prime numbers are"),
    ];
    host::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("actual in-process adapter");
    let here = hybrid_rows(&mut adapter, model, produced, &prompts, 16);
    drop(adapter);
    host::reset();
    let mut registry = AdapterRegistry::new();
    let generation = worker_generation(&mut registry);
    let (child, stream) = start_worker_with_generation(&generation.to_string(), true)
        .expect("genuine OS worker process with fixture-authorized source registration");
    let mut client = BridgeClient::new(stream, generation);
    let there = hybrid_rows(&mut client, model, produced, &prompts, 16);
    client.shutdown().expect("the actual worker stopped");
    drop(client);
    assert!(wait_for_worker(child, WorkerProcessStatus::CleanShutdown).success());
    assert_eq!(here.len(), 2 + 2 * 16);
    assert_eq!(
        here, there,
        "the hybrid's rows must agree across hosting modes"
    );
    println!(
        "qwen35-hybrid hosting=in-process,worker rows={} digests equal; greedy seat0={:?}",
        here.len(),
        here.iter()
            .step_by(2)
            .map(|(_, token)| *token)
            .collect::<Vec<_>>()
    );
    host::reset();
}

// ---- a qwen35-hybrid reading a tower's rows over the worker bridge (ABI 38, TF-P02-104 slice 4) --

/// The `<|image_pad|>` of the Qwen 3.5 family's vocabulary.
const QWEN35_IMAGE_PAD: u32 = 248_056;

/// **A qwen35-hybrid paired with a tower through `adapter`, reading image rows** (ABI 38): the
/// 0.8B text model and the tiny tower written at its hidden width, each over two seats; the
/// pairing's conformance check; seat 0's tower seat holding two windows and seat 1's one; the two
/// image prompts prefilled side by side in one call, seat 0's cut inside its first image run and
/// finished in a second call; `steps` greedy batched decodes; and the statuses of the image rules'
/// refusals. Answers every line, rows as digests.
#[allow(clippy::too_many_lines)]
fn hybrid_image_rows(
    adapter: &mut dyn WorkerTransport,
    model: &AdmittedModel,
    produced: &ProducedManifest,
    tower: &tenta_serving::vision_artifact::VisionArtifact,
    tower_file: &[u8],
    prompts: &[Vec<u32>; 2],
    steps: usize,
) -> Vec<String> {
    use tenta_device::plugin::repr::{BatchedStepRepr, FeatureWindowInput, PrefillChunkInput};
    let world = CpuWorld::fixed();
    let generation = u32::try_from(adapter.generation()).expect("CPU generation");
    let backend = adapter
        .create(world.create_info(generation))
        .expect("the backend");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("the device");
    let installation = SourceOperationContext {
        struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
        revision: 1,
        reserved: 0,
        endpoint_id: 91,
        parent_incarnation: 1,
        row_id: 0,
        row_incarnation: 0,
        transport_incarnation: adapter.generation(),
        operation_nonce: 0,
    };
    static PARENT: u8 = 1;
    let endpoint = SourceParentEndpoint {
        struct_size: std::mem::size_of::<SourceParentEndpoint>(),
        revision: 1,
        reserved: 0,
        context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
        callback: Some(resident_transport_parent_is_not_a_source_authority),
    };
    let mut installed = None;
    adapter
        .install_source_parent(device, &endpoint, &installation, &mut installed)
        .expect("installed");
    let context = |nonce: u64| ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: world.security,
        device_incarnation: device.generation(),
        source_operation: SourceOperationContext {
            row_id: 1,
            row_incarnation: 1,
            operation_nonce: nonce,
            ..installation
        },
    };
    let policy = |positions: u64, chunk: u64| WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_WHOLE,
        pool_reserved: 0,
        pool_value: 0,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 2,
        seats_reserved: 0,
        selected_context: positions,
        prefill_chunk_tokens: chunk,
    };
    let bound = |adapter: &mut dyn WorkerTransport| {
        let executable = adapter
            .compile_region(device, &ArtifactRepr::NULL)
            .expect("a resident executable");
        let input = adapter.alloc(device, 4096).expect("an input");
        let output = adapter.alloc(device, 4096).expect("an output");
        let buffers = [
            ExecutionBufferRepr::new(input, 0, 4096, 0, ExecutionBufferRepr::ACCESS_READ),
            ExecutionBufferRepr::new(output, 0, 4096, 1, ExecutionBufferRepr::ACCESS_WRITE),
        ];
        let info = BindInfoRepr {
            struct_size: std::mem::size_of::<BindInfoRepr>(),
            constraint_profile: ProfileRefRepr::new(
                "decoder",
                1,
                ContentHashRepr::ZERO,
                ContentHashRepr::ZERO,
            )
            .expect("the decoder profile"),
            carries_exact_requirement: 0,
            security: world.security,
            allocations: SliceRepr::empty(),
        };
        adapter.bind(executable, &info, &buffers).expect("bound");
        (executable, input, output)
    };
    // the tower
    let tower_context = context(1);
    let snapshot = tower.load_snapshot().expect("the tower's snapshot");
    let manifest = &tower.manifest;
    let mut reply = None;
    let tower_pair = adapter
        .begin_model_load(
            device,
            &tower_context,
            &manifest.encode().expect("encoded"),
            ContentHashRepr::of(&manifest.content_address().expect("an address")).expect("a hash"),
            &snapshot,
            &policy(64, 64),
            &mut reply,
        )
        .expect("the tower begins");
    tower
        .for_each_chunk(tower_file, |component, offset, bytes, chunk| {
            adapter
                .write_model_chunk(
                    tower_pair.load,
                    &tower_context,
                    component,
                    offset,
                    bytes,
                    ContentHashRepr::of(&chunk).expect("a hash"),
                )
                .expect("a chunk written");
            Ok(())
        })
        .expect("the tower's chunks");
    let tower_model = adapter
        .seal_model(tower_pair.load, tower_pair.workspace, &tower_context)
        .expect("the tower sealed");
    let (tower_executable, tower_input, tower_output) = bound(adapter);
    let tower_seat = |slot: u32| SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: world.security,
        device_incarnation: device.generation(),
        model: tower_model,
        workspace: tower_pair.workspace,
        slot,
        reserved: 0,
    };
    adapter
        .bind_model(tower_executable, &tower_seat(0))
        .expect("bound to the tower");
    // the text model
    let text_context = context(2);
    let snapshot = hybrid_snapshot(&model.snapshot().expect("a snapshot"));
    let mut reply = None;
    let pair = adapter
        .begin_model_load(
            device,
            &text_context,
            &produced.manifest().encode().expect("a manifest"),
            ContentHashRepr::of(produced.content_address()).expect("an address"),
            &snapshot,
            &policy(512, 256),
            &mut reply,
        )
        .expect("the hybrid begins");
    produced
        .upload(model, |chunk| -> Result<(), Box<dyn std::error::Error>> {
            adapter
                .write_model_chunk(
                    pair.load,
                    &text_context,
                    chunk.component,
                    chunk.offset,
                    chunk.bytes,
                    ContentHashRepr::of(&chunk.hash)?,
                )
                .map_err(|refusal| format!("{refusal:?}"))?;
            Ok(())
        })
        .expect("every chunk written");
    let text_model = adapter
        .seal_model(pair.load, pair.workspace, &text_context)
        .expect("the hybrid sealed");
    let (executable, input, output) = bound(adapter);
    let seat = |slot: u32| SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: world.security,
        device_incarnation: device.generation(),
        model: text_model,
        workspace: pair.workspace,
        slot,
        reserved: 0,
    };
    adapter
        .bind_model(executable, &seat(0))
        .expect("bound to the hybrid");
    let vocabulary = snapshot.shape.vocabulary as usize;
    let mut answers = Vec::new();
    let check = tenta_device::plugin::conformance::tower_attachment_check(
        adapter,
        executable,
        &seat(0),
        &tower_seat(0),
        vocabulary,
        world.expected_predicates(),
    );
    answers.push(format!("check {check:?}"));
    adapter
        .attach_tower(&seat(0), &tower_seat(0))
        .expect("paired");
    let patch = vision_tiny_mmproj::TINY.4 as usize;
    let values = (3 * patch * patch) as u32;
    let wide = vision_tiny_mmproj::synthetic_patches(8, 6, patch);
    let tall = vision_tiny_mmproj::synthetic_patches(4, 8, patch);
    for (slot, windows) in [
        (0, vec![(8, 6, &wide), (4, 8, &tall)]),
        (1, vec![(8, 6, &wide)]),
    ] {
        for (w, h, patches) in windows {
            let added = adapter
                .encode_features(
                    tower_executable,
                    &tower_seat(slot),
                    &FeatureWindowInput::image(w, h, values, patches),
                )
                .map_err(|refusal| refusal.status());
            answers.push(format!("encode slot={slot} {added:?}"));
        }
    }
    let status = |answer: Result<u64, PluginRefusal>| answer.map(|_| ()).map_err(|r| r.status());
    let mut rows = vec![vec![0.0_f32; vocabulary]; 2];
    // seat 0 cut inside its first image run beside seat 1's whole prompt, then seat 0's rest
    let cut = prompts[0]
        .iter()
        .position(|token| *token == QWEN35_IMAGE_PAD)
        .expect("a pad")
        + 5;
    let first = [
        PrefillChunkInput {
            slot: 0,
            decides: false,
            decode_row: false,
            first_position: 0,
            tokens: &prompts[0][..cut],
            prompt_end: prompts[0][..cut].len() as u64,
        },
        PrefillChunkInput {
            slot: 1,
            decides: true,
            decode_row: false,
            first_position: 0,
            tokens: &prompts[1],
            prompt_end: prompts[1].len() as u64,
        },
    ];
    {
        let mut destinations: Vec<&mut [f32]> =
            rows[1..].iter_mut().map(Vec::as_mut_slice).collect();
        adapter
            .prefill_rows(executable, &seat(0), &first, &mut destinations)
            .expect("two seats' first chunks");
    }
    // a step on seat 0 before every row is consumed, and a window after a prompt read the region
    let early = BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot: 0,
        token: 1,
        position: cut as u64,
    };
    let mut presence = [0_u8; 1];
    let refused = adapter
        .step_rows(
            executable,
            &seat(0),
            &[early],
            &mut [rows[0].as_mut_slice()],
            &mut presence,
        )
        .map_err(|refusal| refusal.status());
    answers.push(format!("step before the rows {refused:?}"));
    let busy = adapter
        .encode_features(
            tower_executable,
            &tower_seat(0),
            &FeatureWindowInput::image(8, 6, values, &wide),
        )
        .map_err(|refusal| refusal.status());
    answers.push(format!("window after a read {busy:?}"));
    let detach = SeatContextRepr {
        model: tenta_device::plugin::repr::ModelHandle::NULL,
        workspace: tenta_device::plugin::repr::WorkspaceHandle::NULL,
        ..tower_seat(0)
    };
    answers.push(format!(
        "detach over consumed rows {:?}",
        adapter
            .attach_tower(&seat(0), &detach)
            .map_err(|refusal| refusal.status())
    ));
    let rest = [PrefillChunkInput {
        slot: 0,
        decides: true,
        decode_row: false,
        first_position: cut as u64,
        tokens: &prompts[0][cut..],
        prompt_end: cut as u64 + prompts[0][cut..].len() as u64,
    }];
    {
        let mut destinations: Vec<&mut [f32]> =
            rows[..1].iter_mut().map(Vec::as_mut_slice).collect();
        adapter
            .prefill_rows(executable, &seat(0), &rest, &mut destinations)
            .expect("seat 0's rest");
    }
    let mut next = [greedy(&rows[0]), greedy(&rows[1])];
    for row in &rows {
        answers.push(format!("row {:#x} {}", row_digest(row), greedy(row)));
    }
    for step in 0..steps {
        let batch: Vec<BatchedStepRepr> = (0..2)
            .map(|slot| BatchedStepRepr {
                struct_size: std::mem::size_of::<BatchedStepRepr>(),
                slot,
                token: next[slot as usize],
                position: (prompts[slot as usize].len() + step) as u64,
            })
            .collect();
        let mut presence = [0_u8; 2];
        {
            let mut destinations: Vec<&mut [f32]> =
                rows.iter_mut().map(Vec::as_mut_slice).collect();
            adapter
                .step_rows(
                    executable,
                    &seat(0),
                    &batch,
                    &mut destinations,
                    &mut presence,
                )
                .expect("a batched decode");
        }
        for (slot, row) in rows.iter().enumerate() {
            next[slot] = greedy(row);
            answers.push(format!("row {:#x} {}", row_digest(row), next[slot]));
        }
    }
    for slot in 0..2 {
        answers.push(format!(
            "cut seat {slot} {:?}",
            status(adapter.truncate_seat(&seat(slot), 0))
        ));
    }
    answers.push(format!(
        "detach {:?}",
        adapter
            .attach_tower(&seat(0), &detach)
            .map_err(|refusal| refusal.status())
    ));
    adapter
        .release_workspace(pair.workspace, &text_context)
        .expect("the hybrid's workspace released");
    adapter
        .release_model(text_model, &text_context)
        .expect("the hybrid released");
    adapter
        .release_workspace(tower_pair.workspace, &tower_context)
        .expect("the tower's workspace released");
    adapter
        .release_model(tower_model, &tower_context)
        .expect("the tower released");
    for (executable, input, output) in [
        (executable, input, output),
        (tower_executable, tower_input, tower_output),
    ] {
        adapter.unload_region(executable).expect("unloaded");
        adapter.free(device, input).expect("freed");
        adapter.free(device, output).expect("freed");
    }
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
    answers
}

/// **A qwen35-hybrid reads a tower's rows identically in process and in a worker process** (ABI
/// 38, TF-P02-104 slice 4): Qwen3.5-0.8B paired with the tiny tower written at its hidden width,
/// the pairing's conformance check, two image prompts (one with two runs, cut inside the first)
/// prefilled side by side and decoded together, and the image rules' refusals — every row's bits
/// and every status equal across the two hosting modes.
#[test]
#[ignore = "reads Qwen3.5-0.8B (TENTA_QWEN35_08B, default <test models>/bench/Qwen3.5-0.8B-Q4_K_M.gguf)"]
fn actual_qwen35_hybrid_reads_image_rows_identically_in_process_and_worker() {
    let _lock = host::plugin_lock();
    let path = env::var_os("TENTA_QWEN35_08B").map_or_else(
        || std::path::PathBuf::from(tenta_test_models::path("bench/Qwen3.5-0.8B-Q4_K_M.gguf")),
        std::path::PathBuf::from,
    );
    let canonical = ManifestProducer::decoder_binding_schema().expect("canonical binding");
    let mut production = OriginalModelProduction::prepare(
        tenta_serving::moe_artifact::RoutedEngine::Absent { backend: "cpu" },
        tenta_serving::products::ProductTable::of_backend(
            tenta_serving::graph::CPU_REALIZATION_ID,
            tenta_serving::producer::WeightBridges::NONE,
        ),
    );
    assert!(
        ManifestProducer::admit_and_produce(&mut production, &path, &canonical),
        "actual production refused: {:?}",
        production.refusal()
    );
    let model = production.model().expect("original admitted model");
    let produced = production.produced().expect("actual canonical production");
    let hidden = model.snapshot().expect("a snapshot").shape().hidden as u64;
    let tower_path = std::env::temp_dir().join(format!(
        "tenta-cpu-conformance-paired-tower-{}.gguf",
        std::process::id()
    ));
    vision_tiny_mmproj::write_tiny_mmproj_rows(&tower_path, hidden);
    let made = tenta_serving::vision_artifact::vision_artifact_from_path(&tower_path);
    let _ = std::fs::remove_file(&tower_path);
    let (tower, tower_file) = made.expect("the tiny tower");
    let encode = |text: &str| -> Vec<u32> {
        use tenta_serving::ports::PromptEncoder;
        model
            .encoder_without_framing()
            .expect("an encoder")
            .encode(&tenta_serving::PromptText::markup(text))
            .expect("encoded")
    };
    let image = |rows: usize| std::iter::repeat_n(QWEN35_IMAGE_PAD, rows);
    let mut first = encode("<|im_start|>user\n<|vision_start|>");
    first.extend(image(12));
    first.extend(encode("<|vision_end|> and <|vision_start|>"));
    first.extend(image(8));
    first.extend(encode(
        "<|vision_end|>What differs between the two pictures?<|im_end|>\n<|im_start|>assistant\n",
    ));
    let mut second = encode("<|im_start|>user\n<|vision_start|>");
    second.extend(image(12));
    second.extend(encode(
        "<|vision_end|>Describe the picture.<|im_end|>\n<|im_start|>assistant\n",
    ));
    let prompts = [first, second];
    host::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("an in-process adapter");
    let here = hybrid_image_rows(
        &mut adapter,
        model,
        produced,
        &tower,
        &tower_file,
        &prompts,
        8,
    );
    drop(adapter);
    host::reset();
    let mut registry = AdapterRegistry::new();
    let generation = worker_generation(&mut registry);
    let (child, stream) = start_worker_with_generation(&generation.to_string(), true)
        .expect("a worker process with fixture-authorized source registration");
    let mut client = BridgeClient::new(stream, generation);
    let there = hybrid_image_rows(
        &mut client,
        model,
        produced,
        &tower,
        &tower_file,
        &prompts,
        8,
    );
    client.shutdown().expect("the worker stopped");
    drop(client);
    assert!(wait_for_worker(child, WorkerProcessStatus::CleanShutdown).success());
    for line in &here {
        println!("{line}");
    }
    assert_eq!(here[0], "check Held", "the pairing's conformance check");
    for (line, refused) in [
        ("step before the rows", Status::INVALID),
        ("window after a read", Status::BUSY),
        ("detach over consumed rows", Status::INVALID),
    ] {
        let want = format!("{line} {:?}", Err::<(), Status>(refused));
        assert!(here.contains(&want), "{want}");
    }
    assert_eq!(
        here, there,
        "the paired hybrid answers alike in both hosting modes"
    );
    host::reset();
}
