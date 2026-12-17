// =============================================================================
// File: abi-contract.rs
// Description: Prints the ABI contract from the constants that define it, and runs the conformance
//              suite in both hosting modes so the two reports can be read side by side.
// Example: cargo run -p tenta-device --features fixture --example abi-contract
// =============================================================================

//! Nothing in the output is typed by hand. The version, the group table, the presence conditions,
//! the sizes and alignments, the refusal codes and the conformance results are all read from the
//! constants and the types they describe, so the artifact cannot drift from the ABI it documents.
//!
//! The worker half is a real process: this example re-executes itself with `--worker <port>`.

use std::env;
use std::io;
use std::net::{TcpListener, TcpStream};
use std::num::NonZeroUsize;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};
use tenta_device::plugin::PluginResult;
use tenta_device::plugin::bridge::{BridgeClient, serve};
use tenta_device::plugin::conformance::{self, ConformanceReport, ConformanceWorld};
use tenta_device::plugin::contract;
use tenta_device::plugin::fixture::{
    self, Behaviour, WORKER_PROCESS_DEADLINE, WorkerProcessStatus,
};
use tenta_device::plugin::hosting::InProcessAdapter;
use tenta_device::plugin::registry::{AdapterRegistry, PluginDeclaration, PredicateSet};
use tenta_device::plugin::session::{
    EventRetentionPolicy, TrustedExecutionHost, TrustedSessionTransport,
};

const WORKER_GENERATION: &str = "TF_PLUGIN_WORKER_GENERATION";

fn declared() -> PredicateSet {
    use tenta_device::plugin::groups::CapabilityPredicate::{
        AnyCoreInference, AsyncStep, BatchedPrefill, CacheSharing, ChainedGreedy, ChainedSampled,
        ComputePrecision, DeviceSpan, DiskDirectory, DurableAttemptDedupe, DurableAttemptQuery,
        GreedyRows, GreedyVerify, MemoryAndCopy, MemoryCapabilities, ModelArtifactLoad,
        ModelEncode, ModelExecutionState, ModelStepRows, PersistentTier, PlacementCapabilities,
        PrefixTransfer, PrefixTransferAsync, PromptChunkRun, RecurrentSnapshots, RefusalReason,
        RegionLending, SampledRows, SampledSoftCap, SeatImage, SeatLifecycle, ServingSupport,
        SharedGraphWeights, SideRowsBehind, SpeculativeDraft, SpeculativeSampling,
        SpeculativeVerify, SpeechBatch, SpeechPatches, SpeechSynthesis, SpeechWindow, StateBinding,
        StateTiering, StepSideRows, TensorComposition, TensorExchange, TensorGraph,
        TensorGraphAsync, TensorSpan, TowerAttachment, UnitTiers, WeightStreaming,
    };
    PredicateSet::empty()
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
        .with(DiskDirectory)
        .with(TensorGraphAsync)
        .with(PromptChunkRun)
        .with(RegionLending)
        .with(StepSideRows)
        .with(SideRowsBehind)
        .with(SpeechPatches)
}

fn generation() -> u64 {
    let tables = fixture::conforming_tables();
    let declaration = PluginDeclaration::new(&tables, declared(), &[]);
    let mut registry = AdapterRegistry::new();
    match registry.register(&declaration) {
        Ok(plugin) => plugin.generation(),
        Err(refusal) => {
            eprintln!("the conforming fixture did not register: {refusal}");
            std::process::exit(1);
        }
    }
}

fn main() {
    let arguments: Vec<String> = env::args().collect();
    if let Some(port) = arguments.iter().position(|argument| argument == "--worker") {
        let Some(port) = arguments.get(port + 1) else {
            eprintln!("the worker was started without a port");
            exit_worker(WorkerProcessStatus::ConstructionFailed);
        };
        be_the_worker(port)
    }
    fixture::configure(Behaviour::conforming());
    print_document();
}

/// Ends the child with a status from the table. Only the parent derives `UnknownProcessOutcome`.
fn exit_worker(status: WorkerProcessStatus) -> ! {
    std::process::exit(status.code())
}

fn be_the_worker(port: &str) -> ! {
    fixture::configure(Behaviour::conforming());
    let stream = match TcpStream::connect(format!("127.0.0.1:{port}")) {
        Ok(stream) => stream,
        Err(error) => {
            eprintln!("the worker could not reach the core: {error}");
            exit_worker(WorkerProcessStatus::ConstructionFailed);
        }
    };
    let generation = match env::var(WORKER_GENERATION)
        .ok()
        .and_then(|raw| raw.parse::<u64>().ok())
    {
        Some(generation) if generation != 0 => generation,
        _ => {
            eprintln!("the worker has no valid trusted generation");
            exit_worker(WorkerProcessStatus::ConstructionFailed);
        }
    };
    let mut original = tenta_device::plugin::bridge::WorkerServeBody::holding(
        tenta_device::plugin::bridge::WorkerAdapterInput::Construct,
        stream,
        generation,
    );
    original.construct(|| InProcessAdapter::new(fixture::conforming_tables(), generation));
    let mut original = std::pin::pin!(original);
    let exit = serve(original.as_mut());
    exit_worker(WorkerProcessStatus::of_exit(&exit));
}

/// Builds the document and prints it. The builder lives in the crate so a test can call it too.
fn print_document() {
    let generation = generation();
    let world = ConformanceWorld::fixed();

    let adapter = InProcessAdapter::new(fixture::conforming_tables(), generation)
        .expect("conforming tables are admitted");
    let (Ok(here), _) = run_in_session(Box::new(adapter), generation, true, &world) else {
        eprintln!("the in-process suite did not run");
        std::process::exit(1);
    };

    let there = match run_through_worker(generation, &world) {
        Ok(report) => report,
        Err(message) => {
            eprintln!("the worker suite did not run: {message}");
            std::process::exit(1);
        }
    };

    print!("{}", contract::document(&here, &there));

    // The artifact is only worth reading if the two modes agreed, so a disagreement is an exit
    // code and not a line in the middle of a document somebody has already committed.
    if here.outcomes() != there.outcomes() {
        eprintln!("the two hosting modes disagree");
        std::process::exit(1);
    }
}

fn run_through_worker(
    generation: u64,
    world: &ConformanceWorld,
) -> Result<ConformanceReport, String> {
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|error| error.to_string())?;
    let port = listener
        .local_addr()
        .map_err(|error| error.to_string())?
        .port();
    let executable = env::current_exe().map_err(|error| error.to_string())?;
    // The child's standard error is this process's, so a construction failure it reports is not
    // lost; the document is printed on standard output, which the child never writes to.
    let mut child = Command::new(executable)
        .args(["--worker", &port.to_string()])
        .env(WORKER_GENERATION, generation.to_string())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|error| error.to_string())?;
    let stream = match accept_worker(&listener, &mut child) {
        Ok(stream) => stream,
        Err(message) => {
            // A child still running after a failed connection is killed rather than waited for.
            if matches!(child.try_wait(), Ok(None)) {
                let _ = child.kill();
            }
            let reaped = reap_worker(child);
            return Err(format!("{message}; {}", reaped_text(reaped)));
        }
    };
    // A worker-hosted session does not install the source endpoint: its worker side is not built.
    // The session owns the client and drops it before returning, so the endpoint is closed before
    // the child is waited for, on every path: a worker that did not end on the call it was sent
    // ends on this close and is reaped at the next poll.
    let (report, shutdown) = run_in_session(
        Box::new(BridgeClient::new(stream, generation)),
        generation,
        false,
        world,
    );
    let outcome = report.and_then(|report| shutdown.map(|()| report));
    let outcome = outcome.map_err(|refusal| refusal.to_string());
    let reaped = reap_worker(child);
    match (outcome, reaped) {
        (Ok(report), Ok(WorkerProcessStatus::CleanShutdown)) => Ok(report),
        (Ok(_), reaped) => Err(format!(
            "the worker did not shut down cleanly; {}",
            reaped_text(reaped)
        )),
        (Err(message), reaped) => Err(format!("{message}; {}", reaped_text(reaped))),
    }
}

/// Runs the suite through one typed session over `transport`, then tears the session down.
///
/// The backend is created and the device opened through the session, one source row is published
/// over that device, and the suite runs under the row's current source operation. Afterwards the
/// row is retired, the device closed, the backend destroyed and the session shut down; for a bridge
/// client that shutdown is the request its worker stops on. The shutdown's answer is returned
/// beside the suite's.
fn run_in_session(
    transport: Box<dyn TrustedSessionTransport>,
    generation: u64,
    install: bool,
    world: &ConformanceWorld,
) -> (PluginResult<ConformanceReport>, PluginResult<()>) {
    let retention = EventRetentionPolicy::new(NonZeroUsize::new(64).expect("a positive bound"));
    let host = match TrustedExecutionHost::from_owned(transport, generation, retention) {
        Ok(host) => host,
        Err(refusal) => return (Err(refusal.clone()), Err(refusal)),
    };
    let execution = host.execution();
    let port = host.model_port();
    let report = execution
        .create(world.create_info(u32::try_from(generation).unwrap_or(u32::MAX)))
        .and_then(|backend| {
            let report = execution
                .open_device(&backend, world.physical_device, world.security)
                .and_then(|device| {
                    let parent = fixture::published_source_parent(&port, &[&device], install);
                    let (report, _settled) = parent
                        .with_operation(0, |source| conformance::run(&port, &device, world, source))
                        .expect("a source loan for row 0");
                    if parent.retire_row(0).is_ok() {
                        // A refused close leaves the device live, and the shutdown below says so.
                        let _closed = execution.close_device(&device);
                    }
                    report
                });
            // As above: a backend that stays live makes the shutdown refuse.
            let _destroyed = execution.destroy(&backend);
            report
        });
    let shutdown = host.shutdown();
    (report, shutdown)
}

/// Describes how a reaped worker ended, for a message that already says what went wrong.
fn reaped_text(reaped: Result<WorkerProcessStatus, String>) -> String {
    match reaped {
        Ok(status) => format!("the worker exited as {status:?}"),
        Err(message) => message,
    }
}

/// Accepts the worker's connection while watching the child, so a child that ends before
/// connecting is reported with its status instead of blocking the parent forever.
fn accept_worker(listener: &TcpListener, child: &mut Child) -> Result<TcpStream, String> {
    listener
        .set_nonblocking(true)
        .map_err(|error| error.to_string())?;
    let deadline = Instant::now() + WORKER_PROCESS_DEADLINE;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream
                    .set_nonblocking(false)
                    .map_err(|error| error.to_string())?;
                return Ok(stream);
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {}
            Err(error) => return Err(error.to_string()),
        }
        if let Some(status) = child.try_wait().map_err(|error| error.to_string())? {
            return Err(format!(
                "the worker exited before connecting: {status} ({:?})",
                WorkerProcessStatus::of(status)
            ));
        }
        if Instant::now() >= deadline {
            return Err("the worker did not connect before the deadline".to_owned());
        }
        thread::sleep(Duration::from_millis(10));
    }
}

/// Waits for the worker with a deadline and returns its classified owned-exit status.
///
/// Every path through [`run_through_worker`] ends here, so no child outlives the example. A signal or
/// unrecognised code classifies as `UnknownProcessOutcome`. A timed-out worker is killed and
/// reaped; that forced termination is not release evidence.
fn reap_worker(mut child: Child) -> Result<WorkerProcessStatus, String> {
    let deadline = Instant::now() + WORKER_PROCESS_DEADLINE;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Ok(WorkerProcessStatus::of(status)),
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(10)),
            Ok(None) | Err(_) => {
                let _ = child.kill();
                let status = child.wait().map_err(|error| error.to_string())?;
                return Err(format!(
                    "the worker did not exit before the deadline and was killed ({status}); \
                     the verdict is {:?}, not release evidence",
                    WorkerProcessStatus::UnknownProcessOutcome
                ));
            }
        }
    }
}
