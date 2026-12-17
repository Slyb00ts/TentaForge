// =============================================================================
// File: abi_conformance.rs
// Description: The conformance suite, run twice: once against the plugin in this process and once
//              against the same plugin in a worker process, over a socket.
// Example: cargo test -p tenta-device --test abi_conformance
// =============================================================================

//! Invariant 52 says the two hosting modes are semantically identical. That is a claim about
//! *this* suite producing *the same* results, so this file runs one function twice and compares the
//! two reports element by element.
//!
//! The worker is a real operating-system process. It is this test binary, re-executed with an
//! environment variable that tells it to be a worker instead of a test run: it connects back to a
//! listener this process bound, builds an [`tenta_device::plugin::hosting::InProcessAdapter`] over
//! the same fixture tables, and serves the bridge protocol until the socket closes. Nothing is
//! simulated — the calls cross a process boundary and come back.

use std::env;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::num::NonZeroUsize;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use tenta_device::plugin::PluginResult;
use tenta_device::plugin::api::{ExecuteInfoRepr, ExecuteResultRepr};
use tenta_device::plugin::bridge::{BridgeClient, serve, write_frame};
use tenta_device::plugin::conformance::{self, ConformanceReport, ConformanceWorld};
use tenta_device::plugin::contract;
use tenta_device::plugin::fixture::{
    self, Behaviour, WORKER_PROCESS_DEADLINE, WorkerProcessStatus,
};
use tenta_device::plugin::hosting::{
    BackendAdapter, ExecutionBuffers, GenerationFence, HostingMode, InProcessAdapter,
    WrongAnswerDeclaration,
};
use tenta_device::plugin::registry::{
    AdapterRegistry, CAPABILITY_PREDICATES, PluginDeclaration, PredicateSet,
};
use tenta_device::plugin::repr::{ArtifactRepr, EventHandle, ExecutionBufferRepr, SliceRepr};
use tenta_device::plugin::session::{
    DeviceFront, EventRetentionPolicy, ExecutionFront, ModelCall, ModelOperation, ModelPort,
    TrustedExecutionHost, TrustedSessionTransport,
};

/// The variable that turns a run of this binary into a worker process.
const WORKER_PORT: &str = "TF_PLUGIN_WORKER_PORT";

/// The variable that tells the worker which fixture to be.
const WORKER_BEHAVIOUR: &str = "TF_PLUGIN_WORKER_BEHAVIOUR";

/// The generation assigned to the worker's registration by the launching core.
const WORKER_GENERATION: &str = "TF_PLUGIN_WORKER_GENERATION";

static COLLISION_EXECUTE_CALLS: AtomicUsize = AtomicUsize::new(0);
static COLLISION_DISPATCH_CALLS: AtomicUsize = AtomicUsize::new(0);
static ORDINARY_BUSY_EXECUTE_CALLS: AtomicUsize = AtomicUsize::new(0);
static ORDINARY_BUSY_DISPATCH_CALLS: AtomicUsize = AtomicUsize::new(0);
static POST_WAIT_EXECUTE_CALLS: AtomicUsize = AtomicUsize::new(0);
static POST_WAIT_DISPATCH_CALLS: AtomicUsize = AtomicUsize::new(0);

/// Every predicate the conforming fixture declares.
fn declared() -> PredicateSet {
    use tenta_device::plugin::groups::CapabilityPredicate::{
        AnyCoreInference, AsyncStep, BatchedPrefill, CacheSharing, ChainedGreedy, ChainedSampled,
        ComputePrecision, DeviceSpan, DiskDirectory, DurableAttemptDedupe, DurableAttemptQuery,
        GreedyRows, GreedyVerify, MemoryAndCopy, MemoryCapabilities, ModelArtifactLoad,
        ModelEncode, ModelEncodeMean, ModelExecutionState, ModelStepRows, PersistentTier,
        PlacementCapabilities, PrefixTransfer, PrefixTransferAsync, PromptChunkRun,
        RecurrentSnapshots, RefusalReason, RegionLending, SampledRows, SampledSoftCap, SeatImage,
        SeatLifecycle, ServingSupport, SharedGraphWeights, SideRowsBehind, SpeculativeDraft,
        SpeculativeSampling, SpeculativeVerify, SpeechBatch, SpeechPatches, SpeechSynthesis,
        SpeechWindow, StageWorkingSet, StateBinding, StateTiering, StepSideRows, TensorComposition,
        TensorExchange, TensorGraph, TensorGraphAsync, TensorSpan, TowerAttachment, UnitTiers,
        WeightStreaming,
    };
    let set = PredicateSet::empty()
        .with(MemoryAndCopy)
        .with(MemoryCapabilities)
        .with(AnyCoreInference)
        .with(DurableAttemptQuery)
        .with(DurableAttemptDedupe)
        .with(StateBinding)
        .with(StateTiering)
        .with(PersistentTier)
        .with(ModelArtifactLoad)
        .with(ModelExecutionState)
        .with(ServingSupport)
        .with(ModelStepRows)
        .with(PlacementCapabilities)
        .with(WeightStreaming)
        .with(ModelEncode)
        .with(TensorGraph)
        .with(ModelEncodeMean)
        .with(SpeculativeVerify)
        .with(SpeculativeDraft)
        .with(DeviceSpan)
        .with(ComputePrecision)
        .with(TensorSpan)
        .with(TensorComposition)
        .with(TensorExchange)
        .with(CacheSharing)
        .with(RecurrentSnapshots)
        .with(PrefixTransfer)
        .with(BatchedPrefill)
        .with(SpeechWindow)
        .with(GreedyRows)
        .with(GreedyVerify)
        .with(SpeechSynthesis)
        .with(AsyncStep)
        .with(TowerAttachment)
        .with(SharedGraphWeights)
        .with(SeatLifecycle)
        .with(RefusalReason)
        .with(SpeechBatch)
        .with(ChainedGreedy)
        .with(SampledRows)
        .with(ChainedSampled)
        .with(SampledSoftCap)
        .with(SpeculativeSampling)
        .with(UnitTiers)
        .with(SeatImage)
        .with(PrefixTransferAsync)
        .with(StageWorkingSet)
        .with(DiskDirectory)
        .with(TensorGraphAsync)
        .with(PromptChunkRun)
        .with(RegionLending)
        .with(StepSideRows)
        .with(SideRowsBehind)
        .with(SpeechPatches);
    // The bits and the world's expectation are the same number, read from the same list.
    assert_eq!(set.bits(), ConformanceWorld::fixed().expected_predicates);
    assert_eq!(CAPABILITY_PREDICATES.len(), 65);
    set
}

/// Registers the fixture and hands back the generation the registry issued.
fn register() -> u64 {
    let tables = fixture::conforming_tables();
    let declaration = PluginDeclaration::new(&tables, declared(), &[]);
    let mut registry = AdapterRegistry::new();
    let plugin = registry
        .register(&declaration)
        .expect("the conforming fixture registers");
    plugin.generation()
}

/// Runs the suite against the plugin in this process.
fn in_process(generation: u64) -> ConformanceReport {
    in_process_session(generation)
        .0
        .expect("the suite ran in-process")
}

/// Runs the suite through a typed session over a fresh in-process adapter.
fn in_process_session(generation: u64) -> (PluginResult<ConformanceReport>, SessionEnd) {
    let adapter = InProcessAdapter::new(fixture::conforming_tables(), generation)
        .expect("conforming tables are admitted");
    run_in_session(Box::new(adapter), generation, true)
}

/// Runs the suite through a typed session over a connected worker's bridge client.
///
/// The session owns the client, and the session's shutdown is the client's shutdown. The client is
/// dropped before this returns, so the worker's endpoint is closed on every path.
fn worker_session(
    stream: TcpStream,
    generation: u64,
) -> (PluginResult<ConformanceReport>, SessionEnd) {
    // A worker-hosted session does not install the source endpoint: its worker side is not built.
    run_in_session(
        Box::new(BridgeClient::new(stream, generation)),
        generation,
        false,
    )
}

/// How a session that ran the suite ended.
#[derive(Debug)]
struct SessionEnd {
    /// The session's shutdown, which for a bridge client is the shutdown request to its worker.
    shutdown: PluginResult<()>,
    /// Whether the session was terminally fenced when it was shut down.
    fenced: bool,
}

impl SessionEnd {
    /// The owned-exit status a worker behind this session ends with.
    ///
    /// A shutdown the worker answered is a clean stop. A fenced session has lost its transport, and
    /// the worker ends on its own quarantine. A live session whose shutdown was refused still holds
    /// a child the plugin would not close: the session refuses before the request is sent, so the
    /// worker never hears it and ends on the closed endpoint instead.
    fn worker_status(&self) -> WorkerProcessStatus {
        match (&self.shutdown, self.fenced) {
            (Ok(()), _) => WorkerProcessStatus::CleanShutdown,
            (Err(_), true) => WorkerProcessStatus::Quarantined,
            (Err(_), false) => WorkerProcessStatus::PeerClosed,
        }
    }
}

/// Runs the suite through one typed session over `transport`, then tears the session down.
///
/// The suite runs under the current source operation of the session's one source row (see
/// [`hosted`]). A refused teardown step leaves a child live, and the shutdown then refuses too,
/// which is the answer a misbehaving plugin can earn.
fn run_in_session(
    transport: Box<dyn TrustedSessionTransport>,
    generation: u64,
    install: bool,
) -> (PluginResult<ConformanceReport>, SessionEnd) {
    let world = ConformanceWorld::fixed();
    let (report, end) = hosted(
        transport,
        generation,
        install,
        1,
        |_, port, device, parent| {
            let (report, _settled) = parent
                .with_operation(0, |source| conformance::run(port, device, &world, source))
                .expect("a source loan for row 0");
            report
        },
    );
    (report.and_then(|report| report), end)
}

/// Runs `body` over one typed session over `transport`, then tears the session down.
///
/// The backend is created and the device opened through the session, and one source parent is
/// published with `rows` rows, all on that device (`install` is false for a worker-hosted
/// session, whose worker side of the installation is not built). After `body`, every row is
/// retired, the device closed, the backend destroyed and the session shut down; for a bridge
/// client that shutdown is the request its worker stops on. A refused teardown step leaves a child
/// live, and the shutdown then refuses too. The outer refusal is a refused create or open.
fn hosted<T>(
    transport: Box<dyn TrustedSessionTransport>,
    generation: u64,
    install: bool,
    rows: usize,
    body: impl FnOnce(
        &ExecutionFront,
        &ModelPort,
        &DeviceFront,
        &tenta_device::plugin::OriginalSourceParent<()>,
    ) -> T,
) -> (PluginResult<T>, SessionEnd) {
    let world = ConformanceWorld::fixed();
    let retention = EventRetentionPolicy::new(NonZeroUsize::new(64).expect("a positive bound"));
    let host = TrustedExecutionHost::from_owned(transport, generation, retention)
        .expect("the transport is admitted as a session");
    let execution = host.execution();
    let port = host.model_port();
    let answer = execution
        .create(world.create_info(u32::try_from(generation).unwrap_or(u32::MAX)))
        .and_then(|backend| {
            let answer = execution
                .open_device(&backend, world.physical_device, world.security)
                .map(|device| {
                    let devices = vec![&device; rows];
                    let parent = fixture::published_source_parent(&port, &devices, install);
                    let answer = body(&execution, &port, &device, &parent);
                    let retired = (0..rows).all(|row| parent.retire_row(row).is_ok());
                    if retired {
                        // A refused close leaves the device live, and the shutdown below says so.
                        let _closed = execution.close_device(&device);
                    }
                    answer
                });
            // As above: a backend that stays live makes the shutdown refuse.
            let _destroyed = execution.destroy(&backend);
            answer
        });
    let fenced = execution.terminally_fenced();
    let shutdown = host.shutdown();
    (answer, SessionEnd { shutdown, fenced })
}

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

/// Starts a worker process hosting the conforming fixture, and connects to it.
fn start_worker() -> Result<(Child, TcpStream), WorkerStartError> {
    start_worker_as_with_generation("conforming", 1)
}

/// Starts a worker process hosting one named fixture, and connects to it.
fn start_worker_as(behaviour: &str) -> Result<(Child, TcpStream), WorkerStartError> {
    start_worker_as_with_generation(behaviour, 1)
}

/// Spawns one worker process; `None` omits the port so the child cannot reach the core.
fn spawn_worker(port: Option<u16>, behaviour: &str, generation: &str) -> io::Result<Child> {
    let mut command = Command::new(env::current_exe()?);
    command
        .args(["--exact", "worker_main", "--ignored", "--nocapture"])
        .env_remove(WORKER_PORT)
        .env(WORKER_BEHAVIOUR, behaviour)
        .env(WORKER_GENERATION, generation)
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Some(port) = port {
        command.env(WORKER_PORT, port.to_string());
    }
    command.spawn()
}

/// Starts one worker with the registration generation assigned by the core.
fn start_worker_as_with_generation(
    behaviour: &str,
    generation: u64,
) -> Result<(Child, TcpStream), WorkerStartError> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let mut child = spawn_worker(Some(port), behaviour, &generation.to_string())?;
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

fn lease_witness_tables() -> tenta_device::plugin::api::PluginTables {
    let mut tables = fixture::conforming_tables();
    tables.executable.table.execute = Some(lease_witness_execute);
    tables.attempt_recovery.table.dispatch_deduplicated = Some(lease_witness_dispatch);
    tables
}

extern "C" fn lease_witness_execute(
    executable: tenta_device::plugin::repr::ExecutableHandle,
    info: *const ExecuteInfoRepr,
    out: *mut ExecuteResultRepr,
) -> tenta_device::plugin::status::Status {
    let Some(info) = (!info.is_null()).then(|| unsafe { &*info }) else {
        return tenta_device::plugin::status::Status::INVALID;
    };
    let leases = if info.identity.state_read_lease_ids.len == 3 {
        unsafe {
            std::slice::from_raw_parts(
                info.identity.state_read_lease_ids.ptr,
                info.identity.state_read_lease_ids.len,
            )
        }
    } else {
        return tenta_device::plugin::status::Status::INVALID;
    };
    if leases != [41, 43, 47] {
        return tenta_device::plugin::status::Status::INVALID;
    }
    fixture::conforming_tables()
        .executable
        .table
        .execute
        .expect("fixture execute callback")(executable, info, out)
}

extern "C" fn lease_witness_dispatch(
    backend: tenta_device::plugin::repr::BackendHandle,
    key: *const tenta_device::plugin::repr::OperationAttemptKeyRepr,
    identity: *const tenta_device::plugin::repr::BackendSubmitIdentity,
    out: *mut tenta_device::plugin::repr::EventHandle,
) -> tenta_device::plugin::status::Status {
    let Some(identity) = (!identity.is_null()).then(|| unsafe { &*identity }) else {
        return tenta_device::plugin::status::Status::INVALID;
    };
    let leases = if identity.state_read_lease_ids.len == 2 {
        unsafe {
            std::slice::from_raw_parts(
                identity.state_read_lease_ids.ptr,
                identity.state_read_lease_ids.len,
            )
        }
    } else {
        return tenta_device::plugin::status::Status::INVALID;
    };
    if leases != [53, 59] {
        return tenta_device::plugin::status::Status::INVALID;
    }
    fixture::conforming_tables()
        .attempt_recovery
        .table
        .dispatch_deduplicated
        .expect("fixture dispatch callback")(backend, key, identity, out)
}

fn collision_tables() -> tenta_device::plugin::api::PluginTables {
    let mut tables = fixture::conforming_tables();
    tables.executable.table.execute = Some(collision_execute);
    tables.attempt_recovery.table.dispatch_deduplicated = Some(collision_dispatch);
    tables
}

extern "C" fn ordinary_busy_execute(
    executable: tenta_device::plugin::repr::ExecutableHandle,
    info: *const ExecuteInfoRepr,
    out: *mut ExecuteResultRepr,
) -> tenta_device::plugin::status::Status {
    if ORDINARY_BUSY_EXECUTE_CALLS.fetch_add(1, Ordering::SeqCst) == 0 {
        return tenta_device::plugin::status::Status::BUSY;
    }
    fixture::conforming_tables()
        .executable
        .table
        .execute
        .expect("fixture execute callback")(executable, info, out)
}

extern "C" fn ordinary_busy_dispatch(
    backend: tenta_device::plugin::repr::BackendHandle,
    key: *const tenta_device::plugin::repr::OperationAttemptKeyRepr,
    identity: *const tenta_device::plugin::repr::BackendSubmitIdentity,
    out: *mut EventHandle,
) -> tenta_device::plugin::status::Status {
    if ORDINARY_BUSY_DISPATCH_CALLS.fetch_add(1, Ordering::SeqCst) == 0 {
        return tenta_device::plugin::status::Status::BUSY;
    }
    fixture::conforming_tables()
        .attempt_recovery
        .table
        .dispatch_deduplicated
        .expect("fixture dispatch callback")(backend, key, identity, out)
}

fn ordinary_busy_tables() -> tenta_device::plugin::api::PluginTables {
    let mut tables = fixture::conforming_tables();
    tables.executable.table.execute = Some(ordinary_busy_execute);
    tables.attempt_recovery.table.dispatch_deduplicated = Some(ordinary_busy_dispatch);
    tables
}

extern "C" fn post_wait_execute(
    executable: tenta_device::plugin::repr::ExecutableHandle,
    info: *const ExecuteInfoRepr,
    out: *mut ExecuteResultRepr,
) -> tenta_device::plugin::status::Status {
    POST_WAIT_EXECUTE_CALLS.fetch_add(1, Ordering::SeqCst);
    fixture::conforming_tables()
        .executable
        .table
        .execute
        .expect("fixture execute callback")(executable, info, out)
}

extern "C" fn post_wait_dispatch(
    backend: tenta_device::plugin::repr::BackendHandle,
    key: *const tenta_device::plugin::repr::OperationAttemptKeyRepr,
    identity: *const tenta_device::plugin::repr::BackendSubmitIdentity,
    out: *mut EventHandle,
) -> tenta_device::plugin::status::Status {
    POST_WAIT_DISPATCH_CALLS.fetch_add(1, Ordering::SeqCst);
    fixture::conforming_tables()
        .attempt_recovery
        .table
        .dispatch_deduplicated
        .expect("fixture dispatch callback")(backend, key, identity, out)
}

fn post_wait_tables() -> tenta_device::plugin::api::PluginTables {
    let mut tables = fixture::conforming_tables();
    tables.executable.table.execute = Some(post_wait_execute);
    tables.attempt_recovery.table.dispatch_deduplicated = Some(post_wait_dispatch);
    tables
}

struct CountingTcpStream {
    inner: TcpStream,
    writes: Arc<AtomicUsize>,
}

impl Read for CountingTcpStream {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.inner.read(buffer)
    }
}

impl Write for CountingTcpStream {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(buffer)?;
        self.writes.fetch_add(written, Ordering::SeqCst);
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

extern "C" fn collision_execute(
    executable: tenta_device::plugin::repr::ExecutableHandle,
    info: *const ExecuteInfoRepr,
    out: *mut ExecuteResultRepr,
) -> tenta_device::plugin::status::Status {
    COLLISION_EXECUTE_CALLS.fetch_add(1, Ordering::SeqCst);
    let status = fixture::conforming_tables()
        .executable
        .table
        .execute
        .expect("fixture execute callback")(executable, info, out);
    if status == tenta_device::plugin::status::Status::OK {
        unsafe {
            (*out).event = EventHandle::new(6_001, 1);
        }
    }
    status
}

extern "C" fn collision_dispatch(
    backend: tenta_device::plugin::repr::BackendHandle,
    key: *const tenta_device::plugin::repr::OperationAttemptKeyRepr,
    identity: *const tenta_device::plugin::repr::BackendSubmitIdentity,
    out: *mut EventHandle,
) -> tenta_device::plugin::status::Status {
    COLLISION_DISPATCH_CALLS.fetch_add(1, Ordering::SeqCst);
    let status = fixture::conforming_tables()
        .attempt_recovery
        .table
        .dispatch_deduplicated
        .expect("fixture dispatch callback")(backend, key, identity, out);
    if status == tenta_device::plugin::status::Status::OK {
        unsafe {
            *out = EventHandle::new(6_002, 1);
        }
    }
    status
}

/// The artifact as it is checked in, read at compile time so the comparison below cannot be run
/// against a file that is not the one in the tree.
const CHECKED_IN_CONTRACT: &str = include_str!("../../../../evidence/TF-P02-011/abi-contract.md");

#[test]
fn the_contract_artifact_matches_its_generator() {
    // The card calls `evidence/TF-P02-011/abi-contract.md` generated-by-tool, and for a while it
    // was not: refusal code 41 was added to the generator and the artifact still jumped from 21 to
    // 22, because the only thing binding the two was somebody remembering to re-run the example.
    // This is that binding. A generated file that can drift from its generator without anything
    // failing is a defect class this tree has already paid for repeatedly.
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let generation = register();

    let here = in_process(generation);
    let (child, stream) = start_worker().expect("a worker process");
    let (there, end) = worker_session(stream, generation);
    let there = there.expect("the suite ran through the bridge");
    end.shutdown.expect("the worker stopped");
    wait_for_worker(child, WorkerProcessStatus::CleanShutdown);

    let generated = contract::document(&here, &there);
    if generated != CHECKED_IN_CONTRACT {
        let first_difference = generated
            .lines()
            .zip(CHECKED_IN_CONTRACT.lines())
            .enumerate()
            .find(|(_, (left, right))| left != right)
            .map(|(index, (left, right))| {
                format!(
                    "line {}:\n  generated: {left}\n  checked in: {right}",
                    index + 1
                )
            })
            .unwrap_or_else(|| {
                format!(
                    "the documents have different lengths: {} generated lines, {} checked in",
                    generated.lines().count(),
                    CHECKED_IN_CONTRACT.lines().count()
                )
            });
        panic!(
            "evidence/TF-P02-011/abi-contract.md is not what the generator produces. Re-run \
             `cargo run -p tenta-device --features fixture --example abi-contract > \
             evidence/TF-P02-011/abi-contract.md`.\n{first_difference}"
        );
    }
}

/// Asserts the conforming fixture's report: create-and-open is exactly `Unverified` — the suite
/// borrows the caller's backend and device and does not retain the original observation (ADR-0035
/// source-parent amendment, original conformance ownership) — and every other check is `Held`.
fn assert_suite_holds(report: &ConformanceReport, mode: &str) {
    use tenta_device::plugin::conformance::{CheckOutcome, ConformanceCheck};
    for result in report.results() {
        let expected = if result.check() == ConformanceCheck::CreateAndOpen {
            CheckOutcome::Unverified
        } else {
            CheckOutcome::Held
        };
        assert_eq!(result.outcome(), expected, "{mode}:\n{}", report.render());
    }
}

#[test]
fn conformance_suite_identical_in_both_modes() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let generation = register();

    let here = in_process(generation);
    assert_eq!(here.mode(), HostingMode::InProcess);
    assert_suite_holds(&here, "in-process");

    let (child, stream) = start_worker().expect("a worker process");
    let (there, end) = worker_session(stream, generation);
    let there = there.expect("the suite ran through the bridge");
    end.shutdown.expect("the worker stopped");
    let status = wait_for_worker(child, WorkerProcessStatus::CleanShutdown);

    assert_eq!(there.mode(), HostingMode::WorkerProcess);
    assert_suite_holds(&there, "worker");
    assert!(status.success(), "the worker process failed: {status}");

    // The comparison the invariant is about: not "both passed" but "both answered the same thing,
    // check by check, in the same order".
    assert_eq!(
        here.outcomes(),
        there.outcomes(),
        "the two hosting modes disagree\nin-process:\n{}\nworker:\n{}",
        here.render(),
        there.render()
    );
    assert_ne!(here.mode(), there.mode(), "the two runs were the same mode");
}

/// The bytes this test moves. Not zeros and not one repeated value: an allocation that was never
/// written, and a plugin that copied instead of computing, both compare unequal to this.
const PAYLOAD: [u8; 16] = [
    0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10,
];

/// Drives one full execution through an adapter: host bytes in, execute, host bytes out.
///
/// Returned rather than asserted, so that the two hosting modes can be compared on the same value.
/// Nothing here is a pointer check: what comes back is the sixteen bytes the device holds after the
/// execution, read out through the ABI's own device-to-host copy.
fn move_bytes_end_to_end(adapter: &mut dyn BackendAdapter) -> ([u8; 16], u64) {
    let world = ConformanceWorld::fixed();
    let backend = adapter
        .create(world.create_info(1))
        .expect("the backend was created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("the device opened");

    let length = PAYLOAD.len() as u64;
    let input = adapter.alloc(device, length).expect("an input allocation");
    let output = adapter.alloc(device, length).expect("an output allocation");

    let input_event = adapter
        .copy_from_host(device, input, 0, &PAYLOAD)
        .expect("the payload reached the device");
    adapter
        .wait_event(input_event, u64::MAX)
        .expect("the input copy completed");

    let executable = adapter
        .compile_region(
            device,
            &ArtifactRepr::from_hash(conformance::region_address()),
        )
        .expect("a region compiled");
    let inputs = [ExecutionBufferRepr::new(
        input,
        0,
        length,
        0,
        ExecutionBufferRepr::ACCESS_READ,
    )];
    let outputs = [ExecutionBufferRepr::new(
        output,
        0,
        length,
        1,
        ExecutionBufferRepr::ACCESS_WRITE,
    )];
    adapter
        .bind(executable, &conformance::bind_info(&world), &inputs)
        .expect("the executable bound over its allocations");

    let preconditions = [conformance::requirement_for(2)];
    let contracts = [conformance::region_address()];
    let execute_leases = [41_u64, 43_u64, 47_u64];
    let mut execute_identity = conformance::identity_for(&world, 900);
    execute_identity.state_read_lease_ids = SliceRepr::of(&execute_leases);
    let info = ExecuteInfoRepr {
        struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
        identity: execute_identity,
        exact_preconditions: SliceRepr::empty(),
        publication_contracts: SliceRepr::empty(),
        inputs: SliceRepr::empty(),
        outputs: SliceRepr::empty(),
    };
    let result = adapter
        .execute(
            executable,
            &info,
            &preconditions,
            &contracts,
            &execute_leases,
            ExecutionBuffers::new(&inputs, &outputs),
        )
        .expect("the execution ran");
    adapter
        .wait_event(result.event, u64::MAX)
        .expect("the execution completed");

    let dispatch_leases = [53_u64, 59_u64];
    let mut dispatch_identity = conformance::identity_for(&world, 901);
    dispatch_identity.state_read_lease_ids = SliceRepr::of(&dispatch_leases);
    let dispatch_event = adapter
        .dispatch_deduplicated(
            backend,
            &dispatch_identity.attempt,
            &dispatch_identity,
            &dispatch_leases,
        )
        .expect("the deduplicated dispatch carried its leases");
    adapter
        .wait_event(dispatch_event, u64::MAX)
        .expect("the deduplicated dispatch completed");

    let mut produced = [0_u8; PAYLOAD.len()];
    let output_event = adapter
        .copy_to_host(device, output, 0, &mut produced)
        .expect("the result came back");
    adapter
        .wait_event(output_event, u64::MAX)
        .expect("the output copy completed");

    let queue = adapter
        .create_queue(device, 0)
        .expect("the event queue was created");
    for index in 0..96_u64 {
        let identity = conformance::identity_for(&world, 2_000 + index);
        let event = adapter
            .submit(queue, &identity, &[])
            .expect("the sequential submission was accepted");
        adapter
            .wait_event(event, u64::MAX)
            .expect("the sequential submission completed");
    }
    adapter
        .destroy_queue(queue)
        .expect("the event queue was destroyed");

    adapter.free(device, input).expect("the input was released");
    adapter
        .free(device, output)
        .expect("the output was released");
    (produced, result.output_bytes_written)
}

fn replay_live_execute_and_dispatch(adapter: &mut dyn BackendAdapter) -> ExecuteResultRepr {
    let world = ConformanceWorld::fixed();
    let backend = adapter
        .create(world.create_info(1))
        .expect("the backend was created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("the device opened");
    let input = adapter.alloc(device, 8).expect("the input allocation");
    let output = adapter.alloc(device, 8).expect("the output allocation");
    let executable = adapter
        .compile_region(
            device,
            &ArtifactRepr::from_hash(conformance::region_address()),
        )
        .expect("the executable was compiled");
    let inputs = [ExecutionBufferRepr::new(
        input,
        0,
        8,
        0,
        ExecutionBufferRepr::ACCESS_READ,
    )];
    let outputs = [ExecutionBufferRepr::new(
        output,
        0,
        8,
        1,
        ExecutionBufferRepr::ACCESS_WRITE,
    )];
    adapter
        .bind(executable, &conformance::bind_info(&world), &inputs)
        .expect("the executable was bound");

    let preconditions = [conformance::requirement_for(2)];
    let contracts = [conformance::region_address()];
    let execute_leases = [41_u64, 43_u64, 47_u64];
    let mut execute_identity = conformance::identity_for(&world, 9_100);
    execute_identity.state_read_lease_ids = SliceRepr::of(&execute_leases);
    let execute_info = ExecuteInfoRepr {
        struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
        identity: execute_identity,
        exact_preconditions: SliceRepr::empty(),
        publication_contracts: SliceRepr::empty(),
        inputs: SliceRepr::empty(),
        outputs: SliceRepr::empty(),
    };
    let first = adapter
        .execute(
            executable,
            &execute_info,
            &preconditions,
            &contracts,
            &execute_leases,
            ExecutionBuffers::new(&inputs, &outputs),
        )
        .expect("the first execute was accepted");
    let duplicate = adapter
        .execute(
            executable,
            &execute_info,
            &preconditions,
            &contracts,
            &execute_leases,
            ExecutionBuffers::new(&inputs, &outputs),
        )
        .expect("the live execute replay was accepted");
    assert_eq!(
        duplicate, first,
        "the replay did not return the original result"
    );
    adapter
        .wait_event(first.event, u64::MAX)
        .expect("the execute completed");
    assert!(matches!(
        adapter.execute(
            executable,
            &execute_info,
            &preconditions,
            &contracts,
            &execute_leases,
            ExecutionBuffers::new(&inputs, &outputs),
        ),
        Err(tenta_device::plugin::error::PluginRefusal::PluginRefused {
            function: tenta_device::plugin::groups::GroupFunction::Execute,
            status: tenta_device::plugin::status::Status::BUSY
        })
    ));

    let dispatch_leases = [53_u64, 59_u64];
    let mut dispatch_identity = conformance::identity_for(&world, 9_101);
    dispatch_identity.state_read_lease_ids = SliceRepr::of(&dispatch_leases);
    let first_dispatch = adapter
        .dispatch_deduplicated(
            backend,
            &dispatch_identity.attempt,
            &dispatch_identity,
            &dispatch_leases,
        )
        .expect("the first dispatch was accepted");
    let duplicate_dispatch = adapter
        .dispatch_deduplicated(
            backend,
            &dispatch_identity.attempt,
            &dispatch_identity,
            &dispatch_leases,
        )
        .expect("the live dispatch replay was accepted");
    assert_eq!(
        duplicate_dispatch, first_dispatch,
        "the replay did not return the original dispatch event"
    );
    adapter
        .wait_event(first_dispatch, u64::MAX)
        .expect("the dispatch completed");
    assert!(matches!(
        adapter.dispatch_deduplicated(
            backend,
            &dispatch_identity.attempt,
            &dispatch_identity,
            &dispatch_leases,
        ),
        Err(tenta_device::plugin::error::PluginRefusal::PluginRefused {
            function: tenta_device::plugin::groups::GroupFunction::DispatchDeduplicated,
            status: tenta_device::plugin::status::Status::BUSY
        })
    ));

    adapter.free(device, input).expect("the input was released");
    adapter
        .free(device, output)
        .expect("the output was released");
    first
}

fn execute_post_wait_duplicate(adapter: &mut dyn BackendAdapter, writes: Option<&AtomicUsize>) {
    let world = ConformanceWorld::fixed();
    let backend = adapter
        .create(world.create_info(1))
        .expect("the backend was created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("the device was opened");
    let executable = adapter
        .compile_region(
            device,
            &ArtifactRepr::from_hash(conformance::region_address()),
        )
        .expect("the executable was compiled");
    adapter
        .bind(executable, &conformance::bind_info(&world), &[])
        .expect("the executable was bound");
    let identity = conformance::identity_for(&world, 9_500);
    let info = ExecuteInfoRepr {
        struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
        identity,
        exact_preconditions: SliceRepr::empty(),
        publication_contracts: SliceRepr::empty(),
        inputs: SliceRepr::empty(),
        outputs: SliceRepr::empty(),
    };
    let first = adapter
        .execute(
            executable,
            &info,
            &[conformance::requirement_for(2)],
            &[conformance::region_address()],
            &[],
            ExecutionBuffers::default(),
        )
        .expect("the first execute was accepted");
    adapter
        .wait_event(first.event, u64::MAX)
        .expect("the execute completed");
    let callback_count = POST_WAIT_EXECUTE_CALLS.load(Ordering::SeqCst);
    let bytes = writes.map(|counter| counter.load(Ordering::SeqCst));
    assert!(matches!(
        adapter.execute(
            executable,
            &info,
            &[conformance::requirement_for(2)],
            &[conformance::region_address()],
            &[],
            ExecutionBuffers::default(),
        ),
        Err(tenta_device::plugin::error::PluginRefusal::PluginRefused {
            function: tenta_device::plugin::groups::GroupFunction::Execute,
            status: tenta_device::plugin::status::Status::BUSY
        })
    ));
    assert_eq!(
        POST_WAIT_EXECUTE_CALLS.load(Ordering::SeqCst),
        callback_count
    );
    if let Some(writes) = writes {
        assert_eq!(writes.load(Ordering::SeqCst), bytes.expect("write count"));
    }
    let other = conformance::identity_for(&world, 9_501);
    let other_info = ExecuteInfoRepr {
        identity: other,
        ..info
    };
    let other_result = adapter
        .execute(
            executable,
            &other_info,
            &[conformance::requirement_for(2)],
            &[conformance::region_address()],
            &[],
            ExecutionBuffers::default(),
        )
        .expect("a different execute remains usable");
    adapter
        .wait_event(other_result.event, u64::MAX)
        .expect("the different execute completed");
    if writes.is_none() {
        assert_eq!(
            POST_WAIT_EXECUTE_CALLS.load(Ordering::SeqCst),
            callback_count + 1
        );
    }
}

fn dispatch_post_wait_duplicate(adapter: &mut dyn BackendAdapter, writes: Option<&AtomicUsize>) {
    let world = ConformanceWorld::fixed();
    let backend = adapter
        .create(world.create_info(1))
        .expect("the backend was created");
    let identity = conformance::identity_for(&world, 9_510);
    let first = adapter
        .dispatch_deduplicated(backend, &identity.attempt, &identity, &[])
        .expect("the first dispatch was accepted");
    adapter
        .wait_event(first, u64::MAX)
        .expect("the dispatch completed");
    let callback_count = POST_WAIT_DISPATCH_CALLS.load(Ordering::SeqCst);
    let bytes = writes.map(|counter| counter.load(Ordering::SeqCst));
    assert!(matches!(
        adapter.dispatch_deduplicated(backend, &identity.attempt, &identity, &[]),
        Err(tenta_device::plugin::error::PluginRefusal::PluginRefused {
            function: tenta_device::plugin::groups::GroupFunction::DispatchDeduplicated,
            status: tenta_device::plugin::status::Status::BUSY
        })
    ));
    assert_eq!(
        POST_WAIT_DISPATCH_CALLS.load(Ordering::SeqCst),
        callback_count
    );
    if let Some(writes) = writes {
        assert_eq!(writes.load(Ordering::SeqCst), bytes.expect("write count"));
    }
    let other = conformance::identity_for(&world, 9_511);
    adapter
        .dispatch_deduplicated(backend, &other.attempt, &other, &[])
        .expect("a different dispatch remains usable");
    if writes.is_none() {
        assert_eq!(
            POST_WAIT_DISPATCH_CALLS.load(Ordering::SeqCst),
            callback_count + 1
        );
    }
}

#[test]
fn live_execute_replay_returns_original_result_and_dispatch_replay_keeps_leases_in_both_modes() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let generation = register();

    let mut in_process = InProcessAdapter::new(lease_witness_tables(), generation)
        .expect("conforming tables are admitted");
    let here = replay_live_execute_and_dispatch(&mut in_process);

    let (child, stream) = start_worker_as("lease-witness").expect("a worker process");
    let mut client = BridgeClient::new(stream, generation);
    let there = replay_live_execute_and_dispatch(&mut client);
    client.shutdown().expect("the worker stopped");
    drop(client);
    let status = wait_for_worker(child, WorkerProcessStatus::CleanShutdown);

    assert!(status.success(), "the worker process failed: {status}");
    assert_eq!(
        there, here,
        "the two hosting modes returned different results"
    );
}

#[test]
fn post_wait_exact_identity_is_busy_and_other_identity_remains_usable() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    POST_WAIT_EXECUTE_CALLS.store(0, Ordering::SeqCst);
    POST_WAIT_DISPATCH_CALLS.store(0, Ordering::SeqCst);
    {
        let mut adapter =
            InProcessAdapter::new(post_wait_tables(), 1).expect("post-wait tables are admitted");
        execute_post_wait_duplicate(&mut adapter, None);
    }
    assert_eq!(POST_WAIT_EXECUTE_CALLS.load(Ordering::SeqCst), 2);

    fixture::configure(Behaviour::conforming());
    {
        let mut adapter =
            InProcessAdapter::new(post_wait_tables(), 1).expect("post-wait tables are admitted");
        dispatch_post_wait_duplicate(&mut adapter, None);
    }
    assert_eq!(POST_WAIT_DISPATCH_CALLS.load(Ordering::SeqCst), 2);

    fixture::configure(Behaviour::conforming());
    POST_WAIT_EXECUTE_CALLS.store(0, Ordering::SeqCst);
    let (child, stream) = start_worker_as("post-wait").expect("a worker process");
    let writes = Arc::new(AtomicUsize::new(0));
    let mut client = BridgeClient::new(
        CountingTcpStream {
            inner: stream,
            writes: writes.clone(),
        },
        1,
    );
    execute_post_wait_duplicate(&mut client, Some(&writes));
    client.shutdown().expect("the worker stopped");
    drop(client);
    wait_for_worker(child, WorkerProcessStatus::CleanShutdown);

    fixture::configure(Behaviour::conforming());
    POST_WAIT_DISPATCH_CALLS.store(0, Ordering::SeqCst);
    let (child, stream) = start_worker_as("post-wait").expect("a worker process");
    let writes = Arc::new(AtomicUsize::new(0));
    let mut client = BridgeClient::new(
        CountingTcpStream {
            inner: stream,
            writes: writes.clone(),
        },
        1,
    );
    dispatch_post_wait_duplicate(&mut client, Some(&writes));
    client.shutdown().expect("the worker stopped");
    drop(client);
    wait_for_worker(child, WorkerProcessStatus::CleanShutdown);
}

fn execute_busy_once(adapter: &mut dyn BackendAdapter) {
    let world = ConformanceWorld::fixed();
    let backend = adapter
        .create(world.create_info(1))
        .expect("the backend was created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("the device opened");
    let executable = adapter
        .compile_region(
            device,
            &ArtifactRepr::from_hash(conformance::region_address()),
        )
        .expect("the executable was compiled");
    adapter
        .bind(executable, &conformance::bind_info(&world), &[])
        .expect("the executable was bound");
    let identity = conformance::identity_for(&world, 9_150);
    let info = ExecuteInfoRepr {
        struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
        identity,
        exact_preconditions: SliceRepr::empty(),
        publication_contracts: SliceRepr::empty(),
        inputs: SliceRepr::empty(),
        outputs: SliceRepr::empty(),
    };
    let first = adapter.execute(
        executable,
        &info,
        &[conformance::requirement_for(2)],
        &[conformance::region_address()],
        &[],
        ExecutionBuffers::default(),
    );
    assert!(matches!(
        first,
        Err(tenta_device::plugin::error::PluginRefusal::PluginRefused {
            function: tenta_device::plugin::groups::GroupFunction::Execute,
            status: tenta_device::plugin::status::Status::BUSY
        })
    ));
    let event = adapter
        .execute(
            executable,
            &info,
            &[conformance::requirement_for(2)],
            &[conformance::region_address()],
            &[],
            ExecutionBuffers::default(),
        )
        .expect("the same execute identity was retryable")
        .event;
    adapter
        .wait_event(event, u64::MAX)
        .expect("the retried execute completed");
}

fn dispatch_busy_once(adapter: &mut dyn BackendAdapter) {
    let world = ConformanceWorld::fixed();
    let backend = adapter
        .create(world.create_info(1))
        .expect("the backend was created");
    let identity = conformance::identity_for(&world, 9_160);
    let first = adapter.dispatch_deduplicated(backend, &identity.attempt, &identity, &[]);
    assert!(matches!(
        first,
        Err(tenta_device::plugin::error::PluginRefusal::PluginRefused {
            function: tenta_device::plugin::groups::GroupFunction::DispatchDeduplicated,
            status: tenta_device::plugin::status::Status::BUSY
        })
    ));
    let event = adapter
        .dispatch_deduplicated(backend, &identity.attempt, &identity, &[])
        .expect("the same dispatch identity was retryable");
    adapter
        .wait_event(event, u64::MAX)
        .expect("the retried dispatch completed");
}

#[test]
fn ordinary_busy_execute_and_dispatch_are_retryable_in_both_modes() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    ORDINARY_BUSY_EXECUTE_CALLS.store(0, Ordering::SeqCst);
    ORDINARY_BUSY_DISPATCH_CALLS.store(0, Ordering::SeqCst);
    {
        let mut in_process =
            InProcessAdapter::new(ordinary_busy_tables(), 1).expect("busy tables are admitted");
        execute_busy_once(&mut in_process);
    }
    assert_eq!(ORDINARY_BUSY_EXECUTE_CALLS.load(Ordering::SeqCst), 2);
    fixture::configure(Behaviour::conforming());
    {
        let mut in_process =
            InProcessAdapter::new(ordinary_busy_tables(), 1).expect("busy tables are admitted");
        dispatch_busy_once(&mut in_process);
    }
    assert_eq!(ORDINARY_BUSY_DISPATCH_CALLS.load(Ordering::SeqCst), 2);

    fixture::configure(Behaviour::conforming());
    let (child, stream) = start_worker_as("ordinary-busy").expect("a worker process");
    let mut client = BridgeClient::new(stream, 1);
    execute_busy_once(&mut client);
    client.shutdown().expect("the worker stopped");
    drop(client);
    wait_for_worker(child, WorkerProcessStatus::CleanShutdown);

    fixture::configure(Behaviour::conforming());
    let (child, stream) = start_worker_as("ordinary-busy").expect("a worker process");
    let mut client = BridgeClient::new(stream, 1);
    dispatch_busy_once(&mut client);
    client.shutdown().expect("the worker stopped");
    drop(client);
    wait_for_worker(child, WorkerProcessStatus::CleanShutdown);
}

fn execute_collision(adapter: &mut dyn BackendAdapter) {
    let world = ConformanceWorld::fixed();
    let backend = adapter
        .create(world.create_info(1))
        .expect("the backend was created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("the device opened");
    let executable = adapter
        .compile_region(
            device,
            &ArtifactRepr::from_hash(conformance::region_address()),
        )
        .expect("the executable was compiled");
    adapter
        .bind(executable, &conformance::bind_info(&world), &[])
        .expect("the executable was bound");
    let identity = conformance::identity_for(&world, 9_200);
    let info = ExecuteInfoRepr {
        struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
        identity,
        exact_preconditions: SliceRepr::empty(),
        publication_contracts: SliceRepr::empty(),
        inputs: SliceRepr::empty(),
        outputs: SliceRepr::empty(),
    };
    let mut changed_info = info;
    changed_info.identity.submission_intent += 1;
    changed_info.identity.attempt.sequence += 1;
    let first = adapter
        .execute(
            executable,
            &info,
            &[conformance::requirement_for(2)],
            &[conformance::region_address()],
            &[],
            ExecutionBuffers::default(),
        )
        .expect("the first execute was accepted");
    let collision = adapter.execute(
        executable,
        &changed_info,
        &[conformance::requirement_for(2)],
        &[conformance::region_address()],
        &[],
        ExecutionBuffers::default(),
    );
    assert!(matches!(
        collision,
        Err(tenta_device::plugin::error::PluginRefusal::PluginRefused {
            function: tenta_device::plugin::groups::GroupFunction::Execute,
            status: tenta_device::plugin::status::Status::BUSY
        })
    ));
    let retry = adapter.execute(
        executable,
        &changed_info,
        &[conformance::requirement_for(2)],
        &[conformance::region_address()],
        &[],
        ExecutionBuffers::default(),
    );
    assert!(matches!(
        retry,
        Err(tenta_device::plugin::error::PluginRefusal::WorkerLost { .. })
    ));
    assert_eq!(first.event, EventHandle::new(6_001, 1));
}

fn dispatch_collision(adapter: &mut dyn BackendAdapter) {
    let world = ConformanceWorld::fixed();
    let backend = adapter
        .create(world.create_info(1))
        .expect("the backend was created");
    let first_identity = conformance::identity_for(&world, 9_300);
    let first = adapter
        .dispatch_deduplicated(backend, &first_identity.attempt, &first_identity, &[])
        .expect("the first dispatch was accepted");
    let mut changed_identity = first_identity;
    changed_identity.submission_intent += 1;
    changed_identity.attempt.sequence += 1;
    let collision =
        adapter.dispatch_deduplicated(backend, &changed_identity.attempt, &changed_identity, &[]);
    assert!(matches!(
        collision,
        Err(tenta_device::plugin::error::PluginRefusal::PluginRefused {
            function: tenta_device::plugin::groups::GroupFunction::DispatchDeduplicated,
            status: tenta_device::plugin::status::Status::BUSY
        })
    ));
    let retry =
        adapter.dispatch_deduplicated(backend, &changed_identity.attempt, &changed_identity, &[]);
    assert!(matches!(
        retry,
        Err(tenta_device::plugin::error::PluginRefusal::WorkerLost { .. })
    ));
    assert_eq!(first, EventHandle::new(6_002, 1));
}

#[test]
fn post_effect_execute_and_dispatch_collisions_fence_without_a_third_callback() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    COLLISION_EXECUTE_CALLS.store(0, Ordering::SeqCst);
    COLLISION_DISPATCH_CALLS.store(0, Ordering::SeqCst);
    let mut in_process =
        InProcessAdapter::new(collision_tables(), 1).expect("collision tables are admitted");
    execute_collision(&mut in_process);
    assert_eq!(COLLISION_EXECUTE_CALLS.load(Ordering::SeqCst), 2);
    fixture::configure(Behaviour::conforming());
    let mut in_process =
        InProcessAdapter::new(collision_tables(), 1).expect("collision tables are admitted");
    dispatch_collision(&mut in_process);
    assert_eq!(COLLISION_DISPATCH_CALLS.load(Ordering::SeqCst), 2);

    fixture::configure(Behaviour::conforming());
    COLLISION_EXECUTE_CALLS.store(0, Ordering::SeqCst);
    COLLISION_DISPATCH_CALLS.store(0, Ordering::SeqCst);
    let (child, stream) = start_worker_as("collision").expect("a worker process");
    let mut client = BridgeClient::new(stream, 1);
    execute_collision(&mut client);
    drop(client);
    wait_for_worker(child, WorkerProcessStatus::Quarantined);

    fixture::configure(Behaviour::conforming());
    COLLISION_DISPATCH_CALLS.store(0, Ordering::SeqCst);
    let (child, stream) = start_worker_as("collision").expect("a worker process");
    let mut client = BridgeClient::new(stream, 1);
    dispatch_collision(&mut client);
    drop(client);
    wait_for_worker(child, WorkerProcessStatus::Quarantined);
}

#[test]
fn an_execution_is_given_bytes_and_answers_with_bytes_in_both_modes() {
    // `evidence/TF-P02-028/abi-gaps.md` G1: before this, no function of this ABI moved a byte into
    // or out of an execution. `ExecuteInfoRepr` carried no buffer, `ExecuteResultRepr` had nowhere
    // for a result, and the memory group's `copy` named two device allocations and no host pointer.
    // A backend could not be given an input and could not return an output, which is why
    // `TF-P02-029` was unreachable.
    //
    // This test is the closing proof and it deliberately asserts *bytes*, not a non-null pointer:
    // sixteen known bytes go in through `copy_from_host`, an execute runs with them declared as its
    // input and a second allocation declared as its output, and the sixteen bytes that come back
    // through `copy_to_host` are compared against the transformation the fixture plugin declares.
    // The same value is produced over a real socket to a real worker process.
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let generation = register();

    let mut adapter = InProcessAdapter::new(lease_witness_tables(), generation)
        .expect("conforming tables are admitted");
    let (here, here_bytes) = move_bytes_end_to_end(&mut adapter);

    let expected: Vec<u8> = PAYLOAD.iter().copied().map(fixture::transform).collect();
    assert_eq!(
        here.to_vec(),
        expected,
        "the bytes that came back are not the transformation of the bytes that went in"
    );
    assert_ne!(here.to_vec(), PAYLOAD.to_vec(), "nothing computed anything");
    assert_eq!(here_bytes, PAYLOAD.len() as u64);

    let (child, stream) = start_worker_as("lease-witness").expect("a worker process");
    let mut client = BridgeClient::new(stream, generation);
    let (there, there_bytes) = move_bytes_end_to_end(&mut client);
    client.shutdown().expect("the worker stopped");
    drop(client);
    let status = wait_for_worker(child, WorkerProcessStatus::CleanShutdown);
    assert!(status.success(), "the worker process failed: {status}");

    assert_eq!(
        there, here,
        "the same execution produced different bytes over a socket"
    );
    assert_eq!(there_bytes, here_bytes);
}

/// **ADR-0034 D-8: an input narrower than the row it answers, and the poison past its end.**
///
/// The step payload is a sixteen-byte `TFS1` header and `n` token words; the row it answers is the
/// whole vocabulary. So the conforming fixture is handed fewer input bytes than it has output to
/// fill, and what it writes past what its inputs produced is `execute_tail(i)` — not `transform(0)`.
///
/// The mutant this catches is written out rather than described: the same steps are run a second
/// time with the input binding widened to the **whole** input allocation, which is exactly what an
/// executor that forgot to narrow the window would do, and the row that comes back differs from the
/// correct one at a named index. Under the rejected `transform(0)` rule the two rows would have
/// been byte-for-byte identical, because the allocation past the payload holds zeros and
/// `transform(0)` is `7`.
///
/// Two consecutive steps run in the same arena, so the poison is shown to be deterministic rather
/// than a function of whatever the previous step left behind.
#[test]
fn a_narrow_input_is_answered_with_a_poisoned_tail_and_a_wide_binding_is_caught() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let generation = register();
    let mut adapter = InProcessAdapter::new(fixture::conforming_tables(), generation)
        .expect("conforming tables are admitted");

    const ROW_BYTES: usize = 128;
    let world = ConformanceWorld::fixed();
    let backend = adapter
        .create(world.create_info(1))
        .expect("the backend was created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("the device opened");
    // The allocation is the width of a row; the binding is the width of the payload.
    let input = adapter
        .alloc(device, ROW_BYTES as u64)
        .expect("an input allocation");
    let output = adapter
        .alloc(device, ROW_BYTES as u64)
        .expect("an output allocation");
    let executable = adapter
        .compile_region(
            device,
            &ArtifactRepr::from_hash(conformance::region_address()),
        )
        .expect("a region compiled");

    let mut step = |payload: &[u8], bind_whole_input: bool, ordinal: u64| -> Vec<u8> {
        let event = adapter
            .copy_from_host(device, input, 0, payload)
            .expect("the payload reached the device");
        adapter.wait_event(event, u64::MAX).expect("the copy ran");
        let bound = if bind_whole_input {
            ROW_BYTES as u64
        } else {
            payload.len() as u64
        };
        let inputs = [ExecutionBufferRepr::new(
            input,
            0,
            bound,
            0,
            ExecutionBufferRepr::ACCESS_READ,
        )];
        let outputs = [ExecutionBufferRepr::new(
            output,
            0,
            ROW_BYTES as u64,
            1,
            ExecutionBufferRepr::ACCESS_WRITE,
        )];
        adapter
            .bind(executable, &conformance::bind_info(&world), &inputs)
            .expect("the executable bound over its allocations");
        let preconditions = [conformance::requirement_for(2)];
        let contracts = [conformance::region_address()];
        let info = ExecuteInfoRepr {
            struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
            identity: conformance::identity_for(&world, 1_000 + ordinal),
            exact_preconditions: SliceRepr::empty(),
            publication_contracts: SliceRepr::empty(),
            inputs: SliceRepr::empty(),
            outputs: SliceRepr::empty(),
        };
        let result = adapter
            .execute(
                executable,
                &info,
                &preconditions,
                &contracts,
                &[],
                ExecutionBuffers::new(&inputs, &outputs),
            )
            .expect("the execution ran");
        adapter
            .wait_event(result.event, u64::MAX)
            .expect("the execution completed");
        let mut row = vec![0_u8; ROW_BYTES];
        let event = adapter
            .copy_to_host(device, output, 0, &mut row)
            .expect("the row came back");
        adapter.wait_event(event, u64::MAX).expect("the copy ran");
        row
    };

    let expected = |payload: &[u8]| -> Vec<u8> {
        let mut row: Vec<u8> = payload.iter().copied().map(fixture::transform).collect();
        for index in row.len()..ROW_BYTES {
            row.push(fixture::execute_tail(index));
        }
        row
    };

    // Two consecutive steps in the same arena: a four-token chunk, then a one-token decode.
    let first: Vec<u8> = b"TFS1"
        .iter()
        .copied()
        .chain(4_u32.to_le_bytes())
        .chain(0_u64.to_le_bytes())
        .chain([10_u32, 20, 30, 40].iter().flat_map(|t| t.to_le_bytes()))
        .collect();
    assert_eq!(first.len(), 32);
    let second: Vec<u8> = b"TFS1"
        .iter()
        .copied()
        .chain(1_u32.to_le_bytes())
        .chain(7_u64.to_le_bytes())
        .chain(42_u32.to_le_bytes())
        .collect();
    assert_eq!(second.len(), 20);

    let first_row = step(&first, false, 1);
    assert_eq!(first_row, expected(&first), "the four-token chunk's row");
    let second_row = step(&second, false, 2);
    assert_eq!(second_row, expected(&second), "the one-token decode's row");
    assert_eq!(
        second_row.get(second.len()),
        Some(&fixture::execute_tail(second.len())),
        "the first byte past the payload is the poison"
    );
    assert_ne!(
        fixture::execute_tail(second.len()),
        fixture::transform(0),
        "the poison is never the transform of a zero"
    );

    // The mutant: the same payload with the whole input allocation bound.
    let wide_row = step(&second, true, 3);
    let index = wide_row
        .iter()
        .zip(&second_row)
        .position(|(wide, narrow)| wide != narrow)
        .expect("an over-wide input binding changes the row");
    assert_eq!(
        index,
        second.len(),
        "the row diverges at the first byte past the declared window"
    );
}

#[test]
fn both_modes_agree_about_every_misbehaving_plugin() {
    // Invariant 52 is that the two hosting modes are semantically identical, and "identical" was
    // established only for the plugin that keeps every rule. The bridge re-implements every
    // enforcement rule a second time — `ExecuteRequest::admit`, `AsyncStateOutcome::admit`, the
    // durability-proof checks — so a rule that is wrong or missing in that copy would have shown up
    // nowhere: both reports were green, about a plugin that broke nothing.
    //
    // Here each misbehaving fixture is served in both modes and the two answers are compared check
    // by check. What is asserted is agreement, not any particular outcome: what the suite says
    // about a plugin is the suite's business, and what this test is about is that hosting it over a
    // socket does not change the answer.
    let _lock = fixture::behaviour_lock();
    for name in fixture::MISBEHAVIOUR_NAMES {
        let behaviour = fixture::behaviour_named(name).expect("a named fixture");
        fixture::configure(behaviour);
        let generation = register();
        let (here, _) = in_process_session(generation);

        let (child, stream) = start_worker_as(name).expect("a worker process");
        let (there, end) = worker_session(stream, generation);
        wait_for_worker(child, end.worker_status());

        match (&here, &there) {
            (Ok(here), Ok(there)) => {
                assert_eq!(
                    here.outcomes(),
                    there.outcomes(),
                    "the two hosting modes disagree about the {name} plugin\nin-process:\n{}\nworker:\n{}",
                    here.render(),
                    there.render()
                );
                assert_ne!(here.mode(), there.mode(), "the two runs were the same mode");
            }
            (Err(here), Err(there)) => assert_eq!(
                here.code(),
                there.code(),
                "the {name} plugin stopped the suite with two different refusals"
            ),
            (here, there) => {
                panic!("the {name} plugin stopped the suite in one mode only: {here:?} / {there:?}")
            }
        }
    }
    fixture::configure(Behaviour::conforming());
}

// ---- ADR-0031 slice C: check 20 through a worker process (W33) ------------------------------------

#[test]
fn the_opened_identity_check_is_second_and_holds_in_both_modes_for_every_fixture_run() {
    use tenta_device::plugin::conformance::{CheckOutcome, CheckResult, ConformanceCheck};

    // Check 20 sits directly after create-and-open in report order, so no earlier check can have
    // fenced the adapter it observes. Through a real worker process and in-process it holds for the
    // conforming fixture and for every misbehaving fixture whose run produces a report, and the two
    // modes stop on the same refusal for the fixtures whose run produces none.
    let _lock = fixture::behaviour_lock();
    let check = ConformanceCheck::OpenedDeviceIdentityFollowsDeclaration;
    assert_eq!(ConformanceCheck::ALL[1], check);
    assert_eq!(
        ConformanceWorld::fixed().expected_predicates & (1 << 13),
        0,
        "no fixture declares the identity group"
    );
    let mut stopped = Vec::new();
    for name in fixture::MISBEHAVIOUR_NAMES {
        let behaviour = fixture::behaviour_named(name).expect("a named fixture");
        fixture::configure(behaviour);
        let generation = register();
        let (here, _) = in_process_session(generation);

        let (child, stream) = start_worker_as(name).expect("a worker process");
        let (there, end) = worker_session(stream, generation);
        wait_for_worker(child, end.worker_status());

        match (&here, &there) {
            (Ok(here), Ok(there)) => {
                for report in [here, there] {
                    let ran: Vec<_> = report.results().iter().map(CheckResult::check).collect();
                    assert_eq!(ran, ConformanceCheck::ALL.to_vec(), "{name}");
                    assert_eq!(
                        report.outcomes()[1],
                        (check, CheckOutcome::Held),
                        "{name} in {:?}\n{}",
                        report.mode(),
                        report.render()
                    );
                }
            }
            (Err(here), Err(there)) => {
                assert_eq!(here.code(), there.code(), "{name}");
                stopped.push(name);
            }
            (here, there) => {
                panic!("the {name} plugin stopped the suite in one mode only: {here:?} / {there:?}")
            }
        }
    }
    assert_eq!(
        stopped,
        [
            "alter-security",
            "unprotected-async-state",
            "answer-without-writing",
            "dedupe-for-every-kind"
        ]
    );
    fixture::configure(Behaviour::conforming());
}

// ---- ADR-0039: the placement figures through a worker process -----------------------------------

/// Everything the three placement words answer about one opened device, and what each refuses.
#[derive(Debug, PartialEq, Eq)]
struct PlacementAnswers {
    idle: tenta_device::plugin::repr::PlacementCapabilitiesRepr,
    holding: tenta_device::plugin::repr::PlacementCapabilitiesRepr,
    blocks: tenta_device::plugin::repr::KvBlockBytesRepr,
    narrow: tenta_device::plugin::repr::KvBlockBytesRepr,
    working: tenta_device::plugin::repr::WorkingSetRepr,
    refusals: Vec<(u32, u32)>,
    fenced: bool,
}

/// Opens a device through an adapter and asks it every placement question, holding one allocation
/// for the second report.
fn read_placement(adapter: &mut dyn BackendAdapter, world: &ConformanceWorld) -> PlacementAnswers {
    use tenta_device::plugin::repr::KvBlockBytesRepr as Kv;
    let backend = adapter
        .create(world.create_info(1))
        .expect("the backend was created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("the device opened");
    let shape = conformance::conformance_shape();
    let idle = adapter
        .placement_capabilities(device)
        .expect("the device is described");
    let allocation = adapter.alloc(device, 3 * 4096 + 1).expect("an allocation");
    let holding = adapter
        .placement_capabilities(device)
        .expect("the device is described while it holds an allocation");
    adapter
        .free(device, allocation)
        .expect("the allocation freed");
    let blocks = adapter
        .kv_block_bytes(device, &shape, Kv::ENCODING_FP16, Kv::ENCODING_FP16)
        .expect("a block in half precision");
    let narrow = adapter
        .kv_block_bytes(device, &shape, Kv::ENCODING_INT4, Kv::ENCODING_FP8_E4M3)
        .expect("a block in the narrow pair");
    let working = adapter
        .working_set(device, &shape, 2, 512, 256)
        .expect("a working set");
    let mut refusals = Vec::new();
    let mut odd = shape;
    odd.kv_elements += 1;
    for answer in [
        adapter
            .kv_block_bytes(device, &shape, 0, Kv::ENCODING_FP16)
            .map(|_| ()),
        adapter
            .kv_block_bytes(device, &shape, Kv::ENCODING_FP16, 4)
            .map(|_| ()),
        // A pair the fixture cannot cut: eight-bit keys.
        adapter
            .kv_block_bytes(device, &shape, Kv::ENCODING_FP8_E4M3, Kv::ENCODING_FP16)
            .map(|_| ()),
        adapter
            .kv_block_bytes(device, &odd, Kv::ENCODING_FP16, Kv::ENCODING_FP16)
            .map(|_| ()),
        adapter.working_set(device, &shape, 0, 512, 256).map(|_| ()),
        adapter.working_set(device, &shape, 1, 0, 256).map(|_| ()),
        adapter.working_set(device, &shape, 1, 512, 0).map(|_| ()),
        adapter.working_set(device, &odd, 1, 512, 256).map(|_| ()),
    ] {
        let refusal = answer.expect_err("a malformed placement question is refused");
        refusals.push((refusal.code().0, refusal.status().0));
    }
    PlacementAnswers {
        idle,
        holding,
        blocks,
        narrow,
        working,
        refusals,
        fenced: adapter.terminally_fenced(),
    }
}

/// **ADR-0039: the three placement words answer the same in both hosting modes**, word for word —
/// the reports, the report while an allocation is held, and every refusal — and none of them
/// fences. Hosting equivalence is measured at `BackendAdapter`, as ADR-0012 requires.
#[test]
fn the_placement_figures_are_the_same_in_both_hosting_modes() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let generation = register();
    let world = ConformanceWorld::fixed();

    let mut adapter = InProcessAdapter::new(fixture::conforming_tables(), generation)
        .expect("conforming tables are admitted");
    let here = read_placement(&mut adapter, &world);

    let (child, stream) = start_worker().expect("a worker process");
    let mut client = BridgeClient::new(stream, generation);
    let there = read_placement(&mut client, &world);
    client.shutdown().expect("the worker stopped");
    drop(client);
    let status = wait_for_worker(child, WorkerProcessStatus::CleanShutdown);
    assert!(status.success(), "the worker process failed: {status}");

    assert_eq!(here, there, "the two hosting modes disagree");
    assert!(!here.fenced, "a placement question fenced the adapter");
    // The allocation is counted: 3 pages and a byte, charged at the fixture's one-page granule.
    assert_eq!(here.idle.device_free - here.holding.device_free, 4 * 4096);
    // The host refuses its own four before the plugin is reached; the fixture refuses the pair it
    // cannot cut. Both are ordinary refusals, and the same in both modes.
    let malformed = (
        tenta_device::plugin::error::RefusalCode::MALFORMED_BUFFER.0,
        tenta_device::plugin::status::Status::INVALID.0,
    );
    assert_eq!(here.refusals[0], malformed);
    assert_eq!(here.refusals[1], malformed);
    assert_eq!(
        here.refusals[2],
        (
            tenta_device::plugin::error::RefusalCode::PLUGIN_REFUSED.0,
            tenta_device::plugin::status::Status::INVALID.0,
        )
    );
    assert!(here.refusals.len() >= 8, "eight refusals were recorded");
    for (index, refusal) in here.refusals.iter().enumerate().take(8).skip(3) {
        assert_eq!(*refusal, malformed, "refusal {index}");
    }
    fixture::configure(Behaviour::conforming());
}

/// **ADR-0043's ABI 19 amendment, point 2: a backend that declares the encode word but not mean
/// pooling, and refuses the mean code `UNSUPPORTED` before any work, holds check 26 in both
/// hosting modes** (TF-P02-079 review M-1). The fixture declares exactly that; the suite runs with
/// a world that expects it, and the registry is given the same declaration.
///
/// **Mutation.** Let check 26 take only `INVALID` for the mean code again, or let the fixture read
/// the seat before the code: check 26 is `Violated` and this fails.
#[test]
fn a_backend_that_declares_encode_without_the_mean_holds_check_26() {
    use tenta_device::plugin::conformance::{CheckOutcome, ConformanceCheck};
    use tenta_device::plugin::groups::CapabilityPredicate;
    let _lock = fixture::behaviour_lock();
    let name = "encode-without-mean";
    fixture::configure(fixture::behaviour_named(name).expect("a named fixture"));
    let mut world = ConformanceWorld::fixed();
    world.expected_predicates &= !(1 << CapabilityPredicate::ModelEncodeMean.bit());
    let tables = fixture::conforming_tables();
    let mut predicates = PredicateSet::empty();
    for predicate in CAPABILITY_PREDICATES {
        if world.expected_predicates & (1 << predicate.bit()) != 0 {
            predicates = predicates.with(predicate);
        }
    }
    let declaration = PluginDeclaration::new(&tables, predicates, &[]);
    let generation = AdapterRegistry::new()
        .register(&declaration)
        .expect("the fixture registers without the mean")
        .generation();
    let run = |transport: Box<dyn TrustedSessionTransport>, install: bool| {
        let (report, end) = hosted(
            transport,
            generation,
            install,
            1,
            |_, port, device, parent| {
                let (report, _settled) = parent
                    .with_operation(0, |source| conformance::run(port, device, &world, source))
                    .expect("a source loan for row 0");
                report
            },
        );
        (report.and_then(|report| report), end)
    };
    let adapter = InProcessAdapter::new(fixture::conforming_tables(), generation)
        .expect("conforming tables are admitted");
    let here = run(Box::new(adapter), true)
        .0
        .expect("the suite ran in-process");
    let (child, stream) = start_worker_as(name).expect("a worker process");
    let (there, end) = run(Box::new(BridgeClient::new(stream, generation)), false);
    let there = there.expect("the suite ran through the worker");
    wait_for_worker(child, end.worker_status());
    for report in [&here, &there] {
        for check in [
            ConformanceCheck::ModelEncodeFollowsDeclaration,
            ConformanceCheck::CapabilitiesMatchDeclaration,
        ] {
            let outcome = report
                .outcomes()
                .into_iter()
                .find(|(ran, _)| *ran == check)
                .map(|(_, outcome)| outcome);
            assert_eq!(
                outcome,
                Some(CheckOutcome::Held),
                "{check:?} in {:?}\n{}",
                report.mode(),
                report.render()
            );
        }
    }
    fixture::configure(Behaviour::conforming());
}

/// **A declared placement group answers its cache row** (TF-P02-079 review L-1): a backend that
/// refuses `get_cache_encodings` — `INVALID` included, which a sizing word may answer — violates
/// check 24.
///
/// **Mutation.** Put the row back among the sizing answers, where `INVALID` holds: this fails.
#[test]
fn a_backend_that_refuses_its_cache_row_violates_check_24() {
    use tenta_device::plugin::conformance::{CheckOutcome, ConformanceCheck};
    use tenta_device::plugin::groups::GroupFunction;
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour {
        refuse_status: Some(tenta_device::plugin::status::Status::INVALID),
        ..Behaviour::refusing(GroupFunction::GetCacheEncodings)
    });
    let generation = register();
    let report = in_process(generation);
    let outcome = report
        .outcomes()
        .into_iter()
        .find(|(ran, _)| *ran == ConformanceCheck::PlacementCapabilitiesFollowDeclaration)
        .map(|(_, outcome)| outcome);
    assert!(
        matches!(outcome, Some(CheckOutcome::Violated(_))),
        "{outcome:?}\n{}",
        report.render()
    );
    fixture::configure(Behaviour::conforming());
}

/// **ABI 19: the cache-encoding row and the prompt pass are the same in both hosting modes**
/// (opcode 76 against the in-process call): the conforming fixture answers fp16/fp16 (bit 0) and a
/// pass of 256 positions over its 16-position block, and both reads agree with the report.
///
/// **Mutation.** Drop the row's words from the bridge's wire struct, decode them in another order,
/// or skip `prefill_chunk_positions` on the wire: the worker read differs or fails.
#[test]
fn the_cache_row_and_the_prompt_pass_are_the_same_in_both_hosting_modes() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let generation = register();
    let world = ConformanceWorld::fixed();
    let read = |adapter: &mut dyn BackendAdapter| {
        let backend = adapter
            .create(world.create_info(1))
            .expect("the backend was created");
        let device = adapter
            .open_device(backend, world.physical_device, world.security)
            .expect("the device opened");
        let report = adapter
            .placement_capabilities(device)
            .expect("the device is described");
        let row = adapter
            .cache_encodings(device)
            .expect("the row is answered");
        row.admit_beside(&report)
            .expect("the row agrees with the report");
        (report.block_positions, report.prefill_chunk_positions, row)
    };
    let mut adapter = InProcessAdapter::new(fixture::conforming_tables(), generation)
        .expect("conforming tables are admitted");
    let here = read(&mut adapter);
    let (child, stream) = start_worker().expect("a worker process");
    let mut client = BridgeClient::new(stream, generation);
    let there = read(&mut client);
    client.shutdown().expect("the worker stopped");
    drop(client);
    let status = wait_for_worker(child, WorkerProcessStatus::CleanShutdown);
    assert!(status.success(), "the worker process failed: {status}");
    assert_eq!(here, there, "the two hosting modes disagree");
    assert_eq!(here.0, fixture::FIXTURE_BLOCK_POSITIONS);
    assert_eq!(here.1, fixture::FIXTURE_PREFILL_CHUNK_POSITIONS);
    assert_eq!(here.2.pairs, fixture::FIXTURE_CACHE_PAIRS);
    assert!(here.2.names(1, 1) && !here.2.names(2, 3));
    fixture::configure(Behaviour::conforming());
}

/// **ADR-0039: a backend whose placement report contradicts itself, or its own ledger, is refused
/// — in both hosting modes, by the same outcome.**
///
/// Three fixtures. One reports the device wholly free while this adapter holds an allocation on
/// it: every figure is in range and the report admits on its own, so the host lets it through and
/// check 24 is what refuses it (`Unrefused`, the outcome that says the boundary did not). One
/// reports more free than total, and one a zero granule: the host refuses each report where it
/// enters, as a malformed buffer, and fences.
#[test]
fn a_placement_report_that_contradicts_its_own_ledger_is_refused_in_both_modes() {
    use tenta_device::plugin::conformance::{CheckOutcome, ConformanceCheck};
    let _lock = fixture::behaviour_lock();
    let check = ConformanceCheck::PlacementCapabilitiesFollowDeclaration;
    for (name, expected) in [
        ("conforming", CheckOutcome::Held),
        ("placement-ignores-own-allocations", CheckOutcome::Unrefused),
        (
            "placement-free-exceeds-total",
            CheckOutcome::Violated(tenta_device::plugin::error::RefusalCode::MALFORMED_BUFFER),
        ),
        (
            "placement-zero-granule",
            CheckOutcome::Violated(tenta_device::plugin::error::RefusalCode::MALFORMED_BUFFER),
        ),
        // Slice S6: a block cost in a block the device report does not describe.
        ("placement-block-mismatch", CheckOutcome::Unrefused),
        // Slice S6: a report that counts one granule of a mebibyte held.
        ("placement-undercounts", CheckOutcome::Unrefused),
        // ABI 19: a prompt pass that is not whole blocks is refused where the report enters.
        (
            "placement-chunk-not-whole-blocks",
            CheckOutcome::Violated(tenta_device::plugin::error::RefusalCode::MALFORMED_BUFFER),
        ),
        // ABI 19: a cache row with no pair beside a report that cuts a pool admits alone; only the
        // check, holding both, refuses it.
        ("cache-row-without-pairs", CheckOutcome::Unrefused),
        // ABI 19: a bit past the nine pairs is refused where the row enters.
        (
            "cache-row-high-bit",
            CheckOutcome::Violated(tenta_device::plugin::error::RefusalCode::MALFORMED_BUFFER),
        ),
    ] {
        fixture::configure(fixture::behaviour_named(name).expect("a named fixture"));
        let generation = register();
        let here = in_process(generation);

        let (child, stream) = start_worker_as(name).expect("a worker process");
        let (there, end) = worker_session(stream, generation);
        let there = there.expect("the suite ran through the worker");
        wait_for_worker(child, end.worker_status());
        for report in [&here, &there] {
            let outcome = report
                .outcomes()
                .into_iter()
                .find(|(ran, _)| *ran == check)
                .map(|(_, outcome)| outcome);
            assert_eq!(
                outcome,
                Some(expected),
                "{name} in {:?}\n{}",
                report.mode(),
                report.render()
            );
        }
    }
    fixture::configure(Behaviour::conforming());
}

#[test]
fn worker_restart_invalidates_previous_incarnation() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());

    // One worker, one incarnation, one handle that works.
    let first_generation = 1_u64;
    let (mut first, stream) = start_worker().expect("a worker process");
    let mut client = BridgeClient::new(stream, first_generation);
    let world = ConformanceWorld::fixed();
    let backend = client
        .create(world.create_info(u32::try_from(first_generation).expect("a small generation")))
        .expect("created");
    let device = client
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");
    assert_eq!(backend.generation(), first_generation);
    assert!(client.health(device).is_ok());

    // The worker dies. Everything it issued belongs to an incarnation that is gone.
    first.kill().expect("the worker was killed");
    wait_for_terminated_worker(first);

    // A call on the dead worker's socket is a lost device, not a retryable error. It used to come
    // back as a generic bridge-protocol refusal, which decodes to `Status::INVALID`; the rule
    // chapter 34 states is that the core treats a worker restart as the loss of a `Device`-class
    // device, and `Status::DEVICE_LOST` is how that is said across the boundary.
    match client.health(device) {
        Err(refusal) => {
            assert_eq!(
                refusal.code(),
                tenta_device::plugin::error::RefusalCode::WORKER_LOST,
                "a dead worker answered something other than a lost device"
            );
            assert_eq!(
                refusal.status(),
                tenta_device::plugin::status::Status::DEVICE_LOST
            );
        }
        Ok(_) => panic!("a dead worker answered"),
    }

    // A new incarnation, with the generation the registry issues next. Every handle of the
    // previous one is refused against it — that is the fence, and it is checked before any call
    // travels.
    let second_generation = first_generation + 1;
    let (second, stream) = start_worker_as_with_generation("conforming", second_generation)
        .expect("a second worker process");
    let mut client = BridgeClient::new(stream, second_generation);
    for stale in [backend.0, device.0] {
        match GenerationFence::at(second_generation).deliver(stale) {
            Err(refusal) => assert_eq!(
                refusal.code(),
                tenta_device::plugin::error::RefusalCode::STALE_GENERATION
            ),
            Ok(_) => panic!("a handle of the previous incarnation survived the restart"),
        }
    }
    assert!(
        client.health(device).is_err(),
        "a device handle of the previous incarnation was accepted by the new one"
    );

    // And the new incarnation works, so what was fenced was the generation and not the plugin.
    let backend = client
        .create(world.create_info(u32::try_from(second_generation).expect("a small generation")))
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

/// The worker. Ignored, so an ordinary test run never enters it; the parent runs it on purpose.
#[test]
#[ignore = "entered only by conformance_suite_identical_in_both_modes, as a worker process"]
fn worker_main() {
    let Ok(port) = env::var(WORKER_PORT) else {
        eprintln!("the worker was started without {WORKER_PORT}");
        exit_worker(WorkerProcessStatus::ConstructionFailed);
    };
    let stream = match TcpStream::connect(format!("127.0.0.1:{port}")) {
        Ok(stream) => stream,
        Err(error) => {
            eprintln!("the worker could not connect to the core: {error}");
            exit_worker(WorkerProcessStatus::ConstructionFailed);
        }
    };
    let name = env::var(WORKER_BEHAVIOUR).unwrap_or_else(|_| "conforming".to_owned());
    let tables = if name == "lease-witness" {
        fixture::configure(Behaviour::conforming());
        lease_witness_tables()
    } else if name == "collision" {
        fixture::configure(Behaviour::conforming());
        collision_tables()
    } else if name == "ordinary-busy" {
        fixture::configure(Behaviour::conforming());
        ordinary_busy_tables()
    } else if name == "post-wait" {
        fixture::configure(Behaviour::conforming());
        post_wait_tables()
    } else {
        let Some(behaviour) = fixture::behaviour_named(&name) else {
            eprintln!("the worker was started as an unknown fixture: {name}");
            exit_worker(WorkerProcessStatus::ConstructionFailed);
        };
        fixture::configure(behaviour);
        fixture::conforming_tables()
    };
    // The worker hosts the plugin through the same in-process adapter the core would have used.
    // That is what makes this one contract rather than two implementations of one description.
    let generation = match worker_generation() {
        Ok(generation) => generation,
        Err(error) => {
            eprintln!("the worker has no valid trusted generation: {error}");
            exit_worker(WorkerProcessStatus::ConstructionFailed);
        }
    };
    let mut original = tenta_device::plugin::bridge::WorkerServeBody::holding(
        tenta_device::plugin::bridge::WorkerAdapterInput::Construct,
        stream,
        generation,
    );
    original.construct(|| InProcessAdapter::new(tables, generation));
    let mut original = std::pin::pin!(original);
    let exit = serve(original.as_mut());
    exit_worker(WorkerProcessStatus::of_exit(&exit));
}

/// Ends the child with a status from the table. Only the parent derives `UnknownProcessOutcome`.
fn exit_worker(status: WorkerProcessStatus) -> ! {
    std::process::exit(status.code())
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
    // a Unix process killed by a signal has no exit code; `Child::kill` on Windows ends the process with the code 1
    #[cfg(unix)]
    assert!(
        status.code().is_none(),
        "the killed worker unexpectedly returned a process code: {status}"
    );
    #[cfg(windows)]
    assert_eq!(
        status.code(),
        Some(1),
        "the killed worker returned another code than the one TerminateProcess gives: {status}"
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
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    // The core closes its endpoint at a frame boundary: a clean peer close, status 20.
    let (child, stream) = start_worker().expect("a worker process");
    drop(stream);
    let status = wait_for_worker(child, WorkerProcessStatus::PeerClosed);
    assert_eq!(status.code(), Some(20), "{status}");

    // A complete request the worker cannot decode is refused before dispatch with a clear owner:
    // status 21, and not the quarantine status 22.
    let (child, mut stream) = start_worker().expect("a worker process");
    let mut write = tenta_device::plugin::bridge::OriginalFrameIo::holding();
    write_frame(&mut stream, &999_u32.to_le_bytes(), &mut write)
        .expect("the undecodable request was sent");
    drop(stream);
    let status = wait_for_worker(child, WorkerProcessStatus::Refused);
    assert_eq!(status.code(), Some(21), "{status}");
}

#[test]
fn worker_failures_before_adapter_construction_exit_as_construction_failed() {
    let _lock = fixture::behaviour_lock();
    // No port: the child cannot know where the core is.
    let child = spawn_worker(None, "conforming", "1").expect("a worker process");
    wait_for_worker(child, WorkerProcessStatus::ConstructionFailed);
    // Nobody listens on the port: the connect failure precedes construction too.
    let port = TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .expect("a free port")
        .port();
    let child = spawn_worker(Some(port), "conforming", "1").expect("a worker process");
    wait_for_worker(child, WorkerProcessStatus::ConstructionFailed);
    // After connecting, an unknown fixture and a zero generation are still pre-construction.
    for (behaviour, generation) in [("no-such-fixture", 1), ("conforming", 0)] {
        match start_worker_as_with_generation(behaviour, generation) {
            Ok((child, stream)) => {
                drop(stream);
                wait_for_worker(child, WorkerProcessStatus::ConstructionFailed);
            }
            Err(WorkerStartError::ExitedBeforeConnect(status, raw)) => assert_eq!(
                status,
                WorkerProcessStatus::ConstructionFailed,
                "unexpected status {raw}"
            ),
            Err(WorkerStartError::Io(error)) => {
                panic!("the worker failed to start for another reason: {error}")
            }
        }
    }
}

/// The generation the worker stamps its handles with.
///
/// The core assigns this generation to the worker registration when launching it. A worker that
/// minted its own generation could return handles that the core would reject after a restart.
fn worker_generation() -> Result<u64, String> {
    let raw = env::var(WORKER_GENERATION).map_err(|error| error.to_string())?;
    let generation = raw.parse().map_err(|error| format!("{error}"))?;
    if generation == 0 {
        return Err("the worker generation is zero".to_owned());
    }
    Ok(generation)
}

#[test]
fn the_wrong_answer_declaration_names_the_same_probes_in_both_hosting_modes() {
    // `evidence/TF-P02-029/plugin-abi-first-exposure.md` G12: nine environment variables that change
    // the engine's answer are admitted by one guard, and the guard writes the record a run prints.
    // Until this function the record had no way across the ABI, so a core that stopped depending on
    // a backend crate would have stopped printing it — silently, and without the line that would
    // have reported the loss. What this test asserts is the names, in both hosting modes: an empty
    // list would pass a test that only asked whether the call succeeded.
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour {
        admit_wrong_answer_probes: true,
        ..Behaviour::conforming()
    });
    let generation = register();
    let world = ConformanceWorld::fixed();

    let mut adapter = InProcessAdapter::new(fixture::conforming_tables(), generation)
        .expect("conforming tables are admitted");
    let here = read_declaration(&mut adapter, &world);

    let (child, stream) = start_worker_as("admit-wrong-answer-probes").expect("a worker process");
    let mut client = BridgeClient::new(stream, generation);
    let there = read_declaration(&mut client, &world);
    client.shutdown().expect("the worker stopped");
    drop(client);
    let status = wait_for_worker(child, WorkerProcessStatus::CleanShutdown);
    assert!(status.success(), "the worker process failed: {status}");

    let expected: Vec<String> = fixture::FIXTURE_ADMITTED_PROBES
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    assert_eq!(here.probes(), expected, "in-process lost a probe name");
    assert_eq!(there.probes(), expected, "the worker lost a probe name");
    assert!(here.declared() && there.declared());
    assert_eq!(here, there, "the two hosting modes disagree");

    fixture::configure(Behaviour::conforming());
}

/// Opens a device through an adapter and reads its wrong-answer declaration.
fn read_declaration(
    adapter: &mut dyn BackendAdapter,
    world: &ConformanceWorld,
) -> WrongAnswerDeclaration {
    let backend = adapter
        .create(world.create_info(1))
        .expect("the backend was created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("the device opened");
    adapter
        .wrong_answer_declaration(device)
        .expect("the backend declared")
}

/// A refusal as its code and status, which is what crosses the bridge.
type Figure = (u32, u32);

/// A disk load's ledger — weights, card and host figures — and its disk share, or their refusals.
type DiskLoad = (Result<(u64, u64, u64), Figure>, Result<u64, Figure>);

/// What one hosting mode answered to the weight-streaming group (ADR-0040): the window for two
/// slots, the refusals of the malformed questions, and what a load's tiers answered, in order.
#[derive(Debug, PartialEq, Eq)]
struct StreamingAnswers {
    window: tenta_device::plugin::repr::StreamingWindowRepr,
    refusals: Vec<(u32, u32)>,
    tiers: Vec<Result<(), (u32, u32)>>,
    /// A model sealed under a disk tier: its ledger's weights, card and host figures, and its disk
    /// share (ADR-0040 §4).
    disk_load: DiskLoad,
    fenced: bool,
}

/// A prepared model-port call, its retained owner checked: the check binds the source context the
/// dispatch carries.
macro_rules! checked {
    ($prepared:expr) => {{
        let mut prepared = $prepared;
        prepared
            .check_authenticated_owner()
            .expect("the retained owner is this envelope");
        prepared
    }};
}

/// A refusal as its code and status.
fn figure(refusal: &tenta_device::plugin::error::PluginRefusal) -> Figure {
    (refusal.code().0, refusal.status().0)
}

/// Begins the canonical fixture load under `source`, through the typed model port.
fn begin_load(
    port: &ModelPort,
    source: &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
    device: &DeviceFront,
    security: tenta_device::plugin::repr::SecurityEnvelope,
) -> (
    tenta_device::plugin::session::ModelLoadFront,
    tenta_device::plugin::session::WorkspaceFront,
) {
    let manifest = fixture::canonical_fixture_manifest();
    let snapshot = fixture::canonical_fixture_snapshot();
    let policy = fixture::canonical_fixture_policy();
    match port
        .try_begin_call(ModelOperation::BeginModelLoad)
        .expect("the model port admits a begin")
    {
        ModelCall::BeginModelLoad(call) => checked!(
            call.prepare(
                source,
                security,
                device,
                &manifest,
                fixture::canonical_fixture_hash(&manifest),
                &snapshot,
                &policy,
            )
            .expect("the begin is prepared")
        )
        .dispatch()
        .settle_with(|result| result.expect("a load began"))
        .split(),
        other => panic!("the port answered {:?}", other.operation()),
    }
}

/// Sets `tiers` on `load` under `source`; a refusal at preparation or at dispatch is the answer.
fn set_tiers(
    port: &ModelPort,
    source: &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
    load: &tenta_device::plugin::session::ModelLoadFront,
    security: tenta_device::plugin::repr::SecurityEnvelope,
    tiers: &tenta_device::plugin::repr::WeightTiersRepr,
) -> Result<(), Figure> {
    match port
        .try_begin_call(ModelOperation::SetWeightTiers)
        .expect("the model port admits a tier setting")
    {
        ModelCall::SetWeightTiers(call) => match call.prepare(source, security, load, tiers) {
            Ok(mut prepared) => {
                prepared
                    .check_authenticated_owner()
                    .expect("the retained owner is this envelope");
                prepared
                    .dispatch()
                    .settle_with(|result| result.map_err(|refusal| figure(&refusal)))
            }
            Err(refusal) => Err(figure(&refusal)),
        },
        other => panic!("the port answered {:?}", other.operation()),
    }
}

/// Writes the canonical fixture payload to `load` under `source`.
fn write_payload(
    port: &ModelPort,
    source: &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
    load: &tenta_device::plugin::session::ModelLoadFront,
    security: tenta_device::plugin::repr::SecurityEnvelope,
) {
    let payload = fixture::canonical_fixture_payload();
    match port
        .try_begin_call(ModelOperation::WriteModelChunk)
        .expect("the model port admits a write")
    {
        ModelCall::WriteModelChunk(call) => checked!(
            call.prepare(
                source,
                security,
                load,
                0,
                0,
                &payload,
                fixture::canonical_fixture_chunk_hash(&payload),
            )
            .expect("the write is prepared")
        )
        .dispatch()
        .settle_with(|result| result.expect("a chunk written")),
        other => panic!("the port answered {:?}", other.operation()),
    }
}

/// Releases `workspace` under `source`.
fn release_workspace(
    port: &ModelPort,
    source: &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
    workspace: &tenta_device::plugin::session::WorkspaceFront,
    security: tenta_device::plugin::repr::SecurityEnvelope,
) {
    match port
        .try_begin_call(ModelOperation::ReleaseWorkspace)
        .expect("the model port admits a release")
    {
        ModelCall::ReleaseWorkspace(call) => checked!(
            call.prepare(source, security, workspace)
                .expect("the release is prepared")
        )
        .dispatch()
        .settle_with(|result| result.expect("the workspace was released")),
        other => panic!("the port answered {:?}", other.operation()),
    }
}

/// Aborts `load` under `source` and releases its workspace, so nothing of the load stays live.
fn abort_load(
    port: &ModelPort,
    source: &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
    (load, workspace): &(
        tenta_device::plugin::session::ModelLoadFront,
        tenta_device::plugin::session::WorkspaceFront,
    ),
    security: tenta_device::plugin::repr::SecurityEnvelope,
) {
    match port
        .try_begin_call(ModelOperation::AbortModelLoad)
        .expect("the model port admits an abort")
    {
        ModelCall::AbortModelLoad(call) => checked!(
            call.prepare(source, security, load, workspace)
                .expect("the abort is prepared")
        )
        .dispatch()
        .settle_with(|result| result.expect("aborted")),
        other => panic!("the port answered {:?}", other.operation()),
    }
    release_workspace(port, source, workspace, security);
}

/// Asks the window word through a typed session, and sets tiers on loads through its typed model
/// port — once well, then a second time, then on a load already written to — each load under its
/// own row of the session's source parent. A model sealed under a disk tier is then read beside
/// its disk share, and released.
fn stream_weights(
    execution: &ExecutionFront,
    port: &ModelPort,
    device: &DeviceFront,
    parent: &tenta_device::plugin::OriginalSourceParent<()>,
    world: &ConformanceWorld,
) -> StreamingAnswers {
    use tenta_device::plugin::repr::WeightTiersRepr;
    let security = world.security;
    let shape = conformance::conformance_shape();
    let manifest = fixture::canonical_fixture_manifest();
    let address = fixture::canonical_fixture_hash(&manifest);
    let window = execution
        .streaming_window(device, &shape, &manifest, address, 2)
        .expect("a window of two slots");
    let mut odd = shape;
    odd.kv_elements += 1;
    let mut bent = address;
    bent.schema_name[tenta_device::plugin::repr::ContentHashRepr::SCHEMA_NAME_CAPACITY - 1] = b'x';
    let mut refusals = Vec::new();
    for answer in [
        execution
            .streaming_window(device, &shape, &manifest, address, 0)
            .map(|_| ()),
        execution
            .streaming_window(device, &odd, &manifest, address, 2)
            .map(|_| ()),
        execution
            .streaming_window(device, &shape, &[], address, 2)
            .map(|_| ()),
        execution
            .streaming_window(device, &shape, &manifest, bent, 2)
            .map(|_| ()),
    ] {
        let refusal = answer.expect_err("a malformed window question is refused");
        refusals.push(figure(&refusal));
    }
    let tiers = WeightTiersRepr::with_disk(1 << 30, 1 << 40, "/var/tmp").expect("tiers");
    let mut relative = tiers;
    relative.spill_dir[0] = b'v';
    let settled = "the source loan settles";
    // Row 0: tiers before any write, a second time, and with a relative directory.
    let (mut answers, loan) = parent
        .with_operation(0, |source| {
            let first = begin_load(port, source, device, security);
            let answers = vec![
                set_tiers(port, source, &first.0, security, &tiers),
                // A second time: refused, before the backend is reached.
                set_tiers(port, source, &first.0, security, &tiers),
                set_tiers(port, source, &first.0, security, &relative),
            ];
            abort_load(port, source, &first, security);
            answers
        })
        .expect("a source loan for row 0");
    loan.expect(settled);
    // Row 1: after a write, refused before the backend is reached.
    let (after_write, loan) = parent
        .with_operation(1, |source| {
            let second = begin_load(port, source, device, security);
            write_payload(port, source, &second.0, security);
            let answer = set_tiers(port, source, &second.0, security, &tiers);
            abort_load(port, source, &second, security);
            answer
        })
        .expect("a source loan for row 1");
    loan.expect(settled);
    answers.push(after_write);
    // Row 2: a model sealed under a disk tier, and its ledger and disk share read beside each
    // other: the ledger held to the byte with the share, in either mode (ADR-0040 §4).
    let (disk_load, loan) = parent
        .with_operation(2, |source| {
            let (load, workspace) = begin_load(port, source, device, security);
            set_tiers(port, source, &load, security, &tiers).expect("the tiers were taken");
            write_payload(port, source, &load, security);
            let model = match port
                .try_begin_call(ModelOperation::SealModel)
                .expect("the model port admits a seal")
            {
                ModelCall::SealModel(call) => checked!(
                    call.prepare(source, security, &load, &workspace)
                        .expect("the seal is prepared")
                )
                .dispatch()
                .settle_with(|result| result.expect("sealed under a disk tier")),
                other => panic!("the port answered {:?}", other.operation()),
            };
            let seat = tenta_device::plugin::repr::SeatContextRepr {
                struct_size: std::mem::size_of::<tenta_device::plugin::repr::SeatContextRepr>(),
                security,
                device_incarnation: model.retained_owner().device_incarnation(),
                model: model.handle(),
                workspace: workspace.handle(),
                slot: 0,
                reserved: 0,
            };
            let disk_load = (
                execution
                    .get_placement_ledger(&seat)
                    .map(|l| (l.weights, l.weights_on_card, l.weights_in_host))
                    .map_err(|refusal| figure(&refusal)),
                execution
                    .get_weights_on_disk(&seat)
                    .map(|share| share.weights_on_disk)
                    .map_err(|refusal| figure(&refusal)),
            );
            // Released in the order the session requires, so the row can retire.
            release_workspace(port, source, &workspace, security);
            match port
                .try_begin_call(ModelOperation::ReleaseModel)
                .expect("the model port admits a release")
            {
                ModelCall::ReleaseModel(call) => checked!(
                    call.prepare(source, security, &model)
                        .expect("the release is prepared")
                )
                .dispatch()
                .settle_with(|result| result.expect("the model was released")),
                other => panic!("the port answered {:?}", other.operation()),
            }
            disk_load
        })
        .expect("a source loan for row 2");
    loan.expect(settled);
    StreamingAnswers {
        window,
        refusals,
        tiers: answers,
        disk_load,
        fenced: execution.terminally_fenced(),
    }
}

/// **ADR-0040: the weight-streaming group answers the same in both hosting modes.** The window is
/// the fixture's own bound and its resident bytes the fixture's tail; zero slots, a shape that is
/// not one, no manifest and a manifest address that is not canonical are refused by the host
/// before the plugin is reached; tiers set on a load before its first write are taken, and a
/// second time, a relative directory, and after a write are refused — the first and last as
/// `INVALID`, the directory as a malformed buffer — without a fence, in either mode; and a model
/// sealed under a disk tier answers a ledger that balances with its disk share to the byte.
#[test]
fn the_weight_streaming_group_is_the_same_in_both_hosting_modes() {
    use tenta_device::plugin::error::RefusalCode;
    use tenta_device::plugin::status::Status;
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let generation = register();
    let world = ConformanceWorld::fixed();

    // Each hosting mode streams through a typed session; three rows, one per load.
    let stream_in = |transport: Box<dyn TrustedSessionTransport>, install: bool| {
        let (answers, end) = hosted(
            transport,
            generation,
            install,
            3,
            |execution, port, device, parent| {
                stream_weights(execution, port, device, parent, &world)
            },
        );
        (answers.expect("the backend and device opened"), end)
    };
    let adapter = InProcessAdapter::new(fixture::conforming_tables(), generation)
        .expect("conforming tables are admitted");
    let (here, end) = stream_in(Box::new(adapter), true);
    end.shutdown.expect("the in-process session shut down");

    let (child, stream) = start_worker().expect("a worker process");
    let (there, end) = stream_in(Box::new(BridgeClient::new(stream, generation)), false);
    end.shutdown.expect("the worker stopped");
    let status = wait_for_worker(child, WorkerProcessStatus::CleanShutdown);
    assert!(status.success(), "the worker process failed: {status}");

    assert_eq!(here, there, "the two hosting modes disagree");
    assert!(
        !here.fenced,
        "a weight-streaming question fenced the adapter"
    );
    let shape = conformance::conformance_shape();
    let unit = fixture::fixture_streaming_unit_bytes(&shape).expect("a unit");
    assert_eq!(
        (here.window.slots, here.window.unit_bytes, here.window.units),
        (2, unit, shape.layers)
    );
    assert_eq!(here.window.window_bytes, 2 * unit.div_ceil(4096) * 4096);
    assert_eq!(
        here.window.resident_bytes, 4,
        "the fixture keeps half its arena"
    );
    let malformed = (RefusalCode::MALFORMED_BUFFER.0, Status::INVALID.0);
    assert_eq!(here.refusals, vec![malformed; 4]);
    assert_eq!(here.disk_load, (Ok((8, 0, 4)), Ok(4)));
    let invalid = (RefusalCode::PLUGIN_REFUSED.0, Status::INVALID.0);
    assert_eq!(
        here.tiers,
        vec![Ok(()), Err(invalid), Err(malformed), Err(invalid)]
    );
    fixture::configure(Behaviour::conforming());
}

/// Sets `directory` on `load` under `source`; a refusal at preparation or at dispatch is the answer (ABI 66, group 46).
fn set_directory(
    port: &ModelPort,
    source: &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
    load: &tenta_device::plugin::session::ModelLoadFront,
    security: tenta_device::plugin::repr::SecurityEnvelope,
    directory: &tenta_device::plugin::repr::DiskDirectoryRepr,
) -> Result<(), Figure> {
    match port
        .try_begin_call(ModelOperation::SetDiskDirectory)
        .expect("the model port admits a directory setting")
    {
        ModelCall::SetDiskDirectory(call) => {
            match call.prepare(source, security, load, directory) {
                Ok(mut prepared) => {
                    prepared
                        .check_authenticated_owner()
                        .expect("the retained owner is this envelope");
                    prepared
                        .dispatch()
                        .settle_with(|result| result.map_err(|refusal| figure(&refusal)))
                }
                Err(refusal) => Err(figure(&refusal)),
            }
        }
        other => panic!("the port answered {:?}", other.operation()),
    }
}

/// **ABI 66: the disk-directory group answers the same in both hosting modes.** A directory set on a load before its
/// first write is taken; a second time and after a write it is refused `INVALID`, and a relative directory as a malformed
/// buffer, before the plugin is reached, without a fence, in either mode.
///
/// **Mutation.** Drop the bridge's opcode arm, the write's closing of the directory or the closed check: the modes
/// disagree or a row answers `Ok`.
#[test]
fn the_disk_directory_group_is_the_same_in_both_hosting_modes() {
    use tenta_device::plugin::error::RefusalCode;
    use tenta_device::plugin::repr::DiskDirectoryRepr;
    use tenta_device::plugin::status::Status;
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let generation = register();
    let world = ConformanceWorld::fixed();
    let directory = DiskDirectoryRepr::of("/var/tmp").expect("a directory");
    let mut relative = directory;
    relative.directory[0] = b'v';
    let set_in = |transport: Box<dyn TrustedSessionTransport>, install: bool| {
        let (answers, end) = hosted(
            transport,
            generation,
            install,
            2,
            |execution, port, device, parent| {
                let security = world.security;
                let settled = "the source loan settles";
                // Row 0: before any write, a relative directory, then a second time.
                let (mut answers, loan) = parent
                    .with_operation(0, |source| {
                        let first = begin_load(port, source, device, security);
                        let answers = vec![
                            set_directory(port, source, &first.0, security, &relative),
                            set_directory(port, source, &first.0, security, &directory),
                            set_directory(port, source, &first.0, security, &directory),
                        ];
                        abort_load(port, source, &first, security);
                        answers
                    })
                    .expect("a source loan for row 0");
                loan.expect(settled);
                // Row 1: after a write.
                let (after_write, loan) = parent
                    .with_operation(1, |source| {
                        let second = begin_load(port, source, device, security);
                        write_payload(port, source, &second.0, security);
                        let answer = set_directory(port, source, &second.0, security, &directory);
                        abort_load(port, source, &second, security);
                        answer
                    })
                    .expect("a source loan for row 1");
                loan.expect(settled);
                answers.push(after_write);
                (answers, execution.terminally_fenced())
            },
        );
        (answers.expect("the backend and device opened"), end)
    };
    let adapter = InProcessAdapter::new(fixture::conforming_tables(), generation)
        .expect("conforming tables are admitted");
    let (here, end) = set_in(Box::new(adapter), true);
    end.shutdown.expect("the in-process session shut down");

    let (child, stream) = start_worker().expect("a worker process");
    let (there, end) = set_in(Box::new(BridgeClient::new(stream, generation)), false);
    end.shutdown.expect("the worker stopped");
    let status = wait_for_worker(child, WorkerProcessStatus::CleanShutdown);
    assert!(status.success(), "the worker process failed: {status}");

    assert_eq!(here, there, "the two hosting modes disagree");
    let (answers, fenced) = here;
    assert!(!fenced, "a directory setting fenced the adapter");
    let malformed = (RefusalCode::MALFORMED_BUFFER.0, Status::INVALID.0);
    let invalid = (RefusalCode::PLUGIN_REFUSED.0, Status::INVALID.0);
    assert_eq!(
        answers,
        vec![Err(malformed), Ok(()), Err(invalid), Err(invalid)]
    );
    fixture::configure(Behaviour::conforming());
}

/// **ADR-0040: a window smaller than its slots is refused where it enters and fences — in both
/// hosting modes, by the same outcome of check 25.** The conforming fixture holds the check.
#[test]
fn a_window_smaller_than_its_slots_is_refused_in_both_modes() {
    use tenta_device::plugin::conformance::{CheckOutcome, ConformanceCheck};
    let _lock = fixture::behaviour_lock();
    let check = ConformanceCheck::WeightStreamingFollowsDeclaration;
    for (name, expected) in [
        ("conforming", CheckOutcome::Held),
        (
            "window-smaller-than-slots",
            CheckOutcome::Violated(tenta_device::plugin::error::RefusalCode::MALFORMED_BUFFER),
        ),
    ] {
        fixture::configure(fixture::behaviour_named(name).expect("a named fixture"));
        let generation = register();
        let here = in_process(generation);
        let (child, stream) = start_worker_as(name).expect("a worker process");
        let (there, end) = worker_session(stream, generation);
        let there = there.expect("the suite ran through the worker");
        wait_for_worker(child, end.worker_status());
        for report in [&here, &there] {
            let outcome = report
                .outcomes()
                .into_iter()
                .find(|(ran, _)| *ran == check)
                .map(|(_, outcome)| outcome);
            assert_eq!(
                outcome,
                Some(expected),
                "{name} in {:?}\n{}",
                report.mode(),
                report.render()
            );
        }
    }
    fixture::configure(Behaviour::conforming());
}

/// **Check 27 chooses its graph by profile (TF-P02-080 S3, contract 8.2; control C11's device
/// half), in both hosting modes.** The conforming fixture answers `fixture-graph` v1 and runs the
/// fixture graph, unchanged, with nothing marked not applicable. A fixture that implements only
/// `onnx-graph` v1 runs the conformance head instead — three runs chaining the state, the
/// negatives, `encode` refused, the release — and its report holds the check and records the
/// value-dependent negative as not applicable, in its own line, rather than skipping it.
///
/// Mutation: make check 27 skip its profile question, drop the not-applicable note, or let the
/// conformance head's runs answer anything but the identity and the state plus one: a row fails.
#[test]
fn check_27_runs_the_graph_its_plugin_answers_in_both_modes() {
    use tenta_device::plugin::conformance::{
        CheckOutcome, ConformanceCheck, ONNX_GRAPH_VALUE_DEPENDENT_NOT_APPLICABLE,
    };
    let _lock = fixture::behaviour_lock();
    let check = ConformanceCheck::TensorGraphFollowsDeclaration;
    for (name, not_applicable) in [
        ("conforming", None),
        (
            "graph-onnx-only",
            Some(ONNX_GRAPH_VALUE_DEPENDENT_NOT_APPLICABLE),
        ),
    ] {
        fixture::configure(fixture::behaviour_named(name).expect("a named fixture"));
        let generation = register();
        let here = in_process(generation);
        let (child, stream) = start_worker_as(name).expect("a worker process");
        let (there, end) = worker_session(stream, generation);
        let there = there.expect("the suite ran through the worker");
        wait_for_worker(child, end.worker_status());
        for report in [&here, &there] {
            let row = report
                .results()
                .iter()
                .find(|result| result.check() == check)
                .copied()
                .expect("check 27 ran");
            assert_eq!(
                (row.outcome(), row.not_applicable()),
                (CheckOutcome::Held, not_applicable),
                "{name} in {:?}\n{}",
                report.mode(),
                report.render()
            );
            assert_eq!(
                report.render().contains("  not applicable: "),
                not_applicable.is_some(),
                "{name}"
            );
        }
    }
    fixture::configure(Behaviour::conforming());
}
