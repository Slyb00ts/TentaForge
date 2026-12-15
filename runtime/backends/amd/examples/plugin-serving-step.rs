// =============================================================================
// File: plugin-serving-step.rs
// Description: Drives one whole serving step through `AdapterModelStepExecutor` over THIS backend's
//              own Plugin ABI tables on the real card, and reports the row the executor read back.
// Example: cargo run -p tenta-backend-amd --example plugin-serving-step
//          TF_HOSTING=worker cargo run -p tenta-backend-amd --example plugin-serving-step
// =============================================================================

//! A probe, and it says so: nothing it prints is a gate number and it measures no rate.
//!
//! What it establishes is the one thing the serving conformance in `tenta-serving` does **not**:
//! that a whole model step — prefill, then decode — crosses this backend's Plugin ABI. That
//! conformance drives `AdapterModelStepExecutor` over `tenta_device::plugin::fixture::
//! conforming_tables()`, which is the executor's correct test environment and a different backend.
//! Here the tables are this crate's, and the run is on the card, so the ABI surface the migration
//! actually ships is the surface under the executor.
//!
//! It refuses rather than reports when anything disagrees, so a run that prints a verdict is a run
//! in which every comparison held.
//!
//! **What it also establishes, and why it is here rather than in a comment:** the row this backend
//! answers with is a byte transform of the payload, not a model's logits. The check is not a claim
//! about the transform — it is the executor's own read-back compared against the transform applied
//! to **this probe's own reconstruction of the payload**, written from the layout `execute.rs`
//! encodes and not read back from anywhere: nothing in the API returns the bytes that were sent, so
//! the reconstruction is an assumption about the contract, and the assumption is correct exactly
//! while that layout is. A run that printed `row=transform` is a run in which the token a sampler
//! would draw from this row is decided by the input bytes.
//!
//! **`TF_HOSTING` — worker-hosting equivalence, actually exercised.** Chapter 34's claim is that
//! hosting mode is policy and not a change of contract, and a probe that always builds the
//! in-process host cannot be evidence for that: it would print `hosting=in-process` no matter what
//! `TF_HOSTING` said. So this file reads the variable itself, before anything else happens:
//!
//! - unset, or `TF_HOSTING=in-process`: exactly today's behaviour — the plugin is hosted in this
//!   process through [`hosting::hosted`].
//! - `TF_HOSTING=worker`: this binary re-executes itself (`std::env::current_exe()`) as a real
//!   worker OS process, connects back over TCP, and the parent drives the same plugin through
//!   [`tenta_device::plugin::bridge::BridgeClient`] wrapped in a
//!   [`tenta_device::plugin::session::TrustedExecutionHost`] — the same typed execution front
//!   either way, so the rest of `main` does not know which mode it is in. The worker is started
//!   the way `runtime/backends/cpu/tests/cpu_conformance.rs` starts its worker (bind, re-exec,
//!   accept-with-deadline, a nonzero generation from this process's own `AdapterRegistry`) and shut
//!   down cleanly at the end, and the parent refuses if the child did not exit with
//!   `WorkerProcessStatus::CleanShutdown`.
//! - any other value: refused before anything is built. No mode is a silent default.

use std::env;
use std::error::Error;
use std::fmt;
use std::io;
use std::net::{TcpListener, TcpStream};
use std::num::NonZeroUsize;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};
use tenta_backend_amd::plugin::{hosting, tables};
use tenta_device::concurrency::{BatchMutationCapabilities, ExecutionConcurrencyCapabilities};
use tenta_device::isolation::ExecutionIsolationCapabilities;
use tenta_device::plugin::api::{BackendCreateInfo, BindInfoRepr};
use tenta_device::plugin::bridge::BridgeClient;
use tenta_device::plugin::fixture::{WORKER_PROCESS_DEADLINE, WorkerProcessStatus};
use tenta_device::plugin::registry::AdapterRegistry;
use tenta_device::plugin::repr::{
    ArtifactRepr, ContentHashRepr, ExecutionBufferRepr, ProfileRefRepr, SecurityEnvelope, SliceRepr,
};
use tenta_device::plugin::session::{
    EventRetentionPolicy, ExecutionBufferBinding, ExecutionFront, ExecutionResourceOwner,
    ResourceOwnerConstructionError, RetainedExecutionOwner, TrustedExecutionHost,
};
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_executor::slot::RequestSlotId;
use tenta_serving::execute::{
    AdapterModelStepExecutor, AdapterModelStepExecutorOptions, BackendDeclarations,
    ExecutorConstructionError, ModelStepExecutor,
};

/// The vocabulary this probe asks for. The row is `vocabulary * 4` bytes, which is one host-visible
/// page and the extent the proof runner's bounds are written against.
const VOCABULARY: u32 = 1024;
const DIAGNOSTIC_STEP_COUNT: usize = 2;
const EVENTS_PER_DIAGNOSTIC_STEP: usize = 3;
const DIAGNOSTIC_EVENT_RECORD_ALLOWANCE: usize = DIAGNOSTIC_STEP_COUNT * EVENTS_PER_DIAGNOSTIC_STEP;

/// Selects how this probe hosts the AMD plugin. Read once, at the top of `main`, and refused rather
/// than defaulted when it names neither mode.
const HOSTING_ENV: &str = "TF_HOSTING";

/// Set on the re-exec'd child only, so it behaves as the worker instead of reading `TF_HOSTING` and
/// trying to spawn one of its own. The child inherits the parent's environment — including
/// `TF_HOSTING=worker` — so the "am I the worker" question has to be a different variable.
const WORKER_PORT_ENV: &str = "TF_PLUGIN_SERVING_STEP_WORKER_PORT";
/// The trusted generation the parent's `AdapterRegistry` assigned to this registration, carried to
/// the child so its `BridgeClient` and this backend's adapter agree with the parent on which
/// incarnation they are.
const WORKER_GENERATION_ENV: &str = "TF_PLUGIN_SERVING_STEP_WORKER_GENERATION";

enum DiagnosticError {
    Io(io::Error),
    ResourceOwner(ResourceOwnerConstructionError),
    Executor(ExecutorConstructionError),
    Cleanup(RetainedExecutionOwner),
}

impl fmt::Debug for DiagnosticError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => formatter.debug_tuple("Io").field(error).finish(),
            Self::ResourceOwner(error) => formatter
                .debug_tuple("ResourceOwner")
                .field(error.refusal())
                .finish(),
            Self::Executor(error) => formatter
                .debug_tuple("Executor")
                .field(error.refusal())
                .finish(),
            Self::Cleanup(error) => formatter
                .debug_tuple("Cleanup")
                .field(error.refusal())
                .finish(),
        }
    }
}

impl fmt::Display for DiagnosticError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => error.fmt(formatter),
            Self::ResourceOwner(error) => write!(formatter, "resource owner: {}", error.refusal()),
            Self::Executor(error) => write!(formatter, "executor: {}", error.refusal()),
            Self::Cleanup(error) => write!(formatter, "cleanup: {}", error.refusal()),
        }
    }
}

impl Error for DiagnosticError {}

impl From<io::Error> for DiagnosticError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// The one byte transform this backend applies to every input byte it reads, and the conforming
/// fixture applies too. Kept here as a literal so the comparison below is against this probe's own
/// arithmetic rather than against the backend's, which would compare it with itself.
fn transform(byte: u8) -> u8 {
    byte.wrapping_mul(3).wrapping_add(7)
}

/// The poison this probe expects past the end of what its payload produced, written here as a
/// literal for the same reason `transform` is: so the comparison is against this probe's own
/// arithmetic. See `tenta_device::plugin::fixture::execute_tail`.
fn tail(index: usize) -> u8 {
    0xA5 ^ (index as u8)
}

/// The input layout the executor's contract names: the `TFS1` header — magic, token count and the
/// position the first token occupies — then the token words as little-endian `u32`.
///
/// `16 + 4n` bytes, which is also the length the binding declares; nothing is padded out to the
/// width of a row.
fn input_payload(tokens: &[u32], first_position: u64) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&u32::from_le_bytes(*b"TFS1").to_le_bytes());
    payload.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    payload.extend_from_slice(&first_position.to_le_bytes());
    for token in tokens {
        payload.extend_from_slice(&token.to_le_bytes());
    }
    payload
}

/// The row the transform produces from `payload`, then the poison for every index past it, grouped
/// back into little-endian `f32` words.
fn transformed_row(payload: &[u8], row_bytes: usize) -> Vec<u32> {
    let mut row: Vec<u8> = payload.iter().copied().map(transform).collect();
    for index in row.len()..row_bytes {
        row.push(tail(index));
    }
    row.as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect()
}

/// The index of the largest word **in bit-pattern order**, first one wins. Strictly greater, so the
/// answer does not depend on which way a tie is walked — the row here is monotonic in the payload,
/// and a comparison that let a tie decide would be measuring the walk rather than the row.
///
/// Bit-pattern order and numeric order are not the same order: for a negative word the bit pattern
/// ranks it *above* a positive one, and a NaN ranks above `+inf`. They agree on this row, where every
/// word is a positive normal with the sign bit clear — which is what makes the printed `argmax` the
/// index a numeric maximum would give, and is a property of this row rather than of this function.
fn argmax(words: &[f32]) -> usize {
    let mut best = 0_usize;
    for (index, word) in words.iter().enumerate() {
        if word.to_bits() > words[best].to_bits() {
            best = index;
        }
    }
    best
}

/// The two hosting modes `TF_HOSTING` may name. There is no third, silently-defaulted case: an
/// unrecognised value is refused by [`hosting_selection`] before it reaches this type.
enum HostingSelection {
    InProcess,
    Worker,
}

/// Reads `TF_HOSTING` once. Unset is `in-process`, the same default the tree ran with before this
/// variable existed; every other value must spell out one of the two known modes.
fn hosting_selection() -> Result<HostingSelection, DiagnosticError> {
    match env::var(HOSTING_ENV) {
        Err(env::VarError::NotPresent) => Ok(HostingSelection::InProcess),
        Ok(value) if value == "in-process" => Ok(HostingSelection::InProcess),
        Ok(value) if value == "worker" => Ok(HostingSelection::Worker),
        Ok(other) => Err(DiagnosticError::Io(io::Error::other(format!(
            "{HOSTING_ENV}={other:?} names neither \"in-process\" nor \"worker\""
        )))),
        Err(env::VarError::NotUnicode(raw)) => Err(DiagnosticError::Io(io::Error::other(format!(
            "{HOSTING_ENV} is not valid unicode: {raw:?}"
        )))),
    }
}

/// Worker hosting owns the bridge client and child process. The original in-process construction
/// remains in the command until its outcome has been diagnosed; dropping it proves no disposal.
enum Hosting {
    InProcess,
    Worker {
        host: TrustedExecutionHost,
        child: Child,
    },
}

impl Hosting {
    fn shutdown(self) -> Result<(), DiagnosticError> {
        match self {
            Self::InProcess => Ok(()),
            Self::Worker { host, child } => {
                host.shutdown().map_err(|refusal| {
                    DiagnosticError::Io(io::Error::other(format!("worker shutdown: {refusal:?}")))
                })?;
                drop(host);
                let status = wait_for_worker(child)?;
                let observed = WorkerProcessStatus::of(status);
                if observed != WorkerProcessStatus::CleanShutdown {
                    return Err(DiagnosticError::Io(io::Error::other(format!(
                        "the worker process did not exit cleanly: {status} ({observed:?})"
                    ))));
                }
                Ok(())
            }
        }
    }
}

/// Parses a worker's trusted generation from its environment, refusing zero the same way the
/// executor's own admission does: zero is not an incarnation.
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

/// Ends the worker child with a status from `WorkerProcessStatus`'s table. Only the parent derives
/// `UnknownProcessOutcome`; the worker itself reports one of the first five.
fn exit_worker(status: WorkerProcessStatus) -> ! {
    std::process::exit(status.code())
}

/// The worker side of `TF_HOSTING=worker`: connects back to the parent named by
/// `WORKER_PORT_ENV` and serves this backend's plugin over the bridge until the socket closes.
///
/// Never returns: every path out of it is a process exit, because there is nobody left in this
/// process to hand a `Result` back to once the parent has decided what it means.
fn run_as_worker() -> ! {
    let Ok(port) = env::var(WORKER_PORT_ENV) else {
        eprintln!("the worker was started without {WORKER_PORT_ENV}");
        exit_worker(WorkerProcessStatus::ConstructionFailed);
    };
    let generation = match parse_worker_generation(env::var(WORKER_GENERATION_ENV)) {
        Ok(generation) => generation,
        Err(error) => {
            eprintln!("the worker could not parse its trusted generation: {error}");
            exit_worker(WorkerProcessStatus::ConstructionFailed);
        }
    };
    let stream = match TcpStream::connect(format!("127.0.0.1:{port}")) {
        Ok(stream) => stream,
        Err(error) => {
            eprintln!("the worker could not connect to the parent: {error}");
            exit_worker(WorkerProcessStatus::ConstructionFailed);
        }
    };
    let original = tenta_device::plugin::bridge::WorkerServeBody::holding(
        tenta_device::plugin::bridge::WorkerAdapterInput::Construct,
        stream,
        generation,
    );
    let mut original = std::pin::pin!(original);
    let exit = hosting::serve_worker(original.as_mut());
    exit_worker(WorkerProcessStatus::of_exit(&exit))
}

/// Re-execs this same binary as a worker, listening on an ephemeral port first so the child is
/// told exactly where to connect.
fn spawn_worker(port: u16, generation: u64) -> io::Result<Child> {
    Command::new(env::current_exe()?)
        .env(WORKER_PORT_ENV, port.to_string())
        .env(WORKER_GENERATION_ENV, generation.to_string())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
}

/// Binds an ephemeral port, spawns the worker against it, and hands back the connected stream —
/// or kills and reaps the child if it never connects.
fn start_worker(generation: u64) -> Result<(Child, TcpStream), DiagnosticError> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    let mut child = spawn_worker(port, generation)?;
    match accept_worker(&listener, &mut child) {
        Ok(stream) => Ok((child, stream)),
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            Err(error)
        }
    }
}

/// Accepts the worker's connection while watching the child, so a child that ends before
/// connecting is reported with its status instead of blocking the parent forever.
fn accept_worker(listener: &TcpListener, child: &mut Child) -> Result<TcpStream, DiagnosticError> {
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
            return Err(DiagnosticError::Io(io::Error::other(format!(
                "the worker process ended before connecting: {status} ({:?})",
                WorkerProcessStatus::of(status)
            ))));
        }
        if Instant::now() >= deadline {
            return Err(DiagnosticError::Io(io::Error::new(
                io::ErrorKind::TimedOut,
                "the worker did not connect before the deadline",
            )));
        }
        thread::sleep(Duration::from_millis(10));
    }
}

/// Waits for the worker with a deadline, killing and reaping it if it runs past that — a forced
/// termination the caller reports as a refusal rather than as `CleanShutdown`.
fn wait_for_worker(mut child: Child) -> Result<ExitStatus, DiagnosticError> {
    let deadline = Instant::now() + WORKER_PROCESS_DEADLINE;
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(status);
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(DiagnosticError::Io(io::Error::new(
                io::ErrorKind::TimedOut,
                "the worker did not exit before the deadline",
            )));
        }
        thread::sleep(Duration::from_millis(10));
    }
}

/// Builds the typed execution front and its hosting handle for the selected mode. The rest of
/// `main` receives one `ExecutionFront` either way and does not know which mode produced it.
fn build_execution(
    selection: HostingSelection,
    registry: &mut AdapterRegistry,
    retention_policy: EventRetentionPolicy,
    original: &mut tenta_device::plugin::registry::HostedBackendConstruction,
) -> Result<(ExecutionFront, u64, Hosting), DiagnosticError> {
    match selection {
        HostingSelection::InProcess => {
            hosting::hosted(registry, retention_policy, original);
            if let Some(cause) = original.cause() {
                return Err(io::Error::other(format!("{cause:?}")).into());
            }
            let generation = original
                .plugin()
                .ok_or_else(|| io::Error::other("the original registration is absent"))?
                .generation();
            let registered_host = original
                .take_host()
                .ok_or_else(|| io::Error::other("the original registered host is incomplete"))?;
            let (execution, _model_port) = registered_host.split();
            Ok((execution, generation, Hosting::InProcess))
        }
        HostingSelection::Worker => {
            let plugin_tables = tables::tables();
            let plugin = hosting::register(registry, &plugin_tables)
                .map_err(|refusal| io::Error::other(format!("{refusal:?}")))?;
            let generation = plugin.generation();
            let (child, stream) = start_worker(generation)?;
            let client = BridgeClient::new(stream, generation);
            let host =
                TrustedExecutionHost::from_owned(Box::new(client), generation, retention_policy)
                    .map_err(|refusal| io::Error::other(format!("{refusal:?}")))?;
            let execution = host.execution();
            Ok((execution, generation, Hosting::Worker { host, child }))
        }
    }
}

fn main() -> std::process::ExitCode {
    let mut original = tenta_device::plugin::registry::HostedBackendConstruction::prepare();
    let mut original_hosting = None;
    let outcome = (|| -> Result<(), DiagnosticError> {
        // Before anything else: a re-exec'd child recognises itself by `WORKER_PORT_ENV` and never
        // reads `TF_HOSTING`, so it cannot recurse into spawning a worker of its own.
        if env::var_os(WORKER_PORT_ENV).is_some() {
            run_as_worker();
        }

        let row_bytes = (VOCABULARY as usize) * 4;

        let mut registry = AdapterRegistry::new();
        let retention_policy = EventRetentionPolicy::new(
            NonZeroUsize::new(DIAGNOSTIC_EVENT_RECORD_ALLOWANCE)
                .ok_or_else(|| io::Error::other("diagnostic event allowance must be nonzero"))?,
        );
        let (execution, generation, hosting_handle) = build_execution(
            hosting_selection()?,
            &mut registry,
            retention_policy,
            &mut original,
        )?;
        original_hosting = Some(hosting_handle);
        println!(
            "plugin-serving-step backend={} hosting={} generation={generation} vocabulary={VOCABULARY}",
            hosting::AMD_BACKEND_NAME,
            execution.hosting()
        );

        let security = SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        };
        let backend = execution
            .create(BackendCreateInfo {
                struct_size: std::mem::size_of::<BackendCreateInfo>(),
                abi_version: PLUGIN_ABI_VERSION,
                generation: u32::try_from(generation).unwrap_or(u32::MAX),
                security,
            })
            .map_err(|refusal| io::Error::other(format!("create: {refusal:?}")))?;

        // Which card this process runs work on is the environment's answer, not this probe's, and the
        // ABI refuses a caller that asks for the other one.
        let device = tenta_backend_amd::discovery::Device::selected();
        let profile = tenta_backend_amd::discovery::probe(device)
            .map_err(|error| io::Error::other(format!("{error:?}")))?;
        // The identity discovery read off the card, and the argument `open_device` is handed on the next
        // line. Printing it twice under two names would read as two independent observations — it is one
        // number, and the only claim behind it is the one the ABI enforces: `open_device` refuses a
        // caller whose physical id disagrees with the device it opened. **It is not an exclusivity
        // claim.** Nothing in this probe asks whether another process holds the card; that the id was
        // accepted is established by the run reaching its first `execute`, and by nothing else here.
        println!("device bdf={} gpu_id={}", profile.bdf, profile.gpu_id);

        let opened = execution
            .open_device(&backend, u64::from(profile.gpu_id), security)
            .map_err(|refusal| io::Error::other(format!("open_device: {refusal:?}")))?;

        // A region with no artifact, which is what this backend can compile today: it content-addresses
        // the bytes it is handed and holds no code object of its own.
        let executable = execution
            .compile_region(&opened, &ArtifactRepr::NULL)
            .map_err(|refusal| io::Error::other(format!("compile_region: {refusal:?}")))?;
        let profile_ref =
            ProfileRefRepr::new("decoder", 1, ContentHashRepr::ZERO, ContentHashRepr::ZERO)
                .map_err(|refusal| io::Error::other(format!("profile: {refusal:?}")))?;
        let bind_info = BindInfoRepr {
            struct_size: std::mem::size_of::<BindInfoRepr>(),
            constraint_profile: profile_ref,
            carries_exact_requirement: 0,
            security,
            allocations: SliceRepr::empty(),
        };
        let input_allocation = execution
            .alloc(&opened, row_bytes as u64)
            .map_err(|refusal| io::Error::other(format!("alloc input: {refusal:?}")))?;
        let output_allocation = execution
            .alloc(&opened, row_bytes as u64)
            .map_err(|refusal| io::Error::other(format!("alloc output: {refusal:?}")))?;

        let input_binding = ExecutionBufferBinding::new(
            &input_allocation,
            0,
            row_bytes as u64,
            0,
            ExecutionBufferRepr::ACCESS_READ,
        )
        .map_err(|refusal| io::Error::other(format!("input binding: {refusal:?}")))?;
        let output_binding = ExecutionBufferBinding::new(
            &output_allocation,
            0,
            row_bytes as u64,
            1,
            ExecutionBufferRepr::ACCESS_WRITE,
        )
        .map_err(|refusal| io::Error::other(format!("output binding: {refusal:?}")))?;

        let recovery = tenta_executor::recovery::AttemptRecoveryCapabilities::declare(
            vec![
                tenta_executor::recovery::AttemptRecoveryOperationCapability::new(
                    tenta_executor::recovery::BackendOperationKind::Submit,
                    tenta_executor::recovery::AttemptRecoveryLevel::None,
                    None,
                    None,
                ),
            ],
            tenta_executor::identity::BackendIncarnationId::new(1)
                .map_err(|refusal| io::Error::other(format!("incarnation: {refusal:?}")))?,
            tenta_executor::identity::AttemptRecoveryDomainId::new(1)
                .map_err(|refusal| io::Error::other(format!("recovery domain: {refusal:?}")))?,
            Vec::new(),
            std::time::Duration::from_secs(1),
        )
        .map_err(|refusal| io::Error::other(format!("recovery declaration: {refusal:?}")))?;
        let declarations = BackendDeclarations {
            recovery,
            concurrency: ExecutionConcurrencyCapabilities::serial(),
            isolation: ExecutionIsolationCapabilities::single_context(),
            batch_mutation: BatchMutationCapabilities {
                safe_points: vec![
                    tenta_device::concurrency::BatchMutationSafePoint::CommittedSafePoint,
                ],
                active_mask: false,
                slot_remap: false,
                slot_permutation: false,
                compaction: tenta_device::concurrency::CompactionMode::None,
                max_changes_per_step: 0,
                state_move: tenta_device::concurrency::StateMoveSemantics::RemapOnly,
                deterministic_mutation: true,
            },
        };

        execution
            .bind(&executable, &bind_info, &[input_binding, output_binding])
            .map_err(|refusal| io::Error::other(format!("bind: {refusal:?}")))?;
        let resources = ExecutionResourceOwner::new(
            execution,
            backend,
            opened,
            executable,
            input_allocation,
            output_allocation,
        )
        .map_err(DiagnosticError::ResourceOwner)?;
        let options = AdapterModelStepExecutorOptions {
            resources,
            vocabulary: VOCABULARY,
            declarations,
            versions: tenta_serving::fixture::versions(),
            security,
            attestation_provider: None,
            model: None,
            eos_token: Some(50256),
            // This probe holds no resident model, so it names no workspace and every group-15 method
            // keeps its default.
            model_binding: None,
            prefix_store_budget: None,
            observer: None,
            host_available: None,
        };
        let mut executor =
            AdapterModelStepExecutor::new(options).map_err(DiagnosticError::Executor)?;

        let slot = RequestSlotId::new(0);
        let tokens = [10_u32, 20, 30, 40];
        let first_position = 7_u64;

        let prefill = executor
            .prefill(slot, &tokens, first_position, true)
            .map_err(|refusal| io::Error::other(format!("prefill: {refusal:?}")))?
            .ok_or_else(|| io::Error::other("prefill with decide_next_token answered no row"))?;
        if prefill.len() != VOCABULARY as usize {
            return Err(DiagnosticError::Io(io::Error::other(format!(
                "prefill answered {} words for a vocabulary of {VOCABULARY}",
                prefill.len()
            ))));
        }
        let payload = input_payload(&tokens, first_position);
        let expected = transformed_row(&payload, row_bytes);
        for (word, bits) in prefill.iter().zip(expected.iter()) {
            if word.to_bits() != *bits {
                return Err(DiagnosticError::Io(io::Error::other(
                    "the prefill row is not the transform of the payload the executor sent",
                )));
            }
        }
        let occupancy = executor
            .last_device_occupancy()
            .ok_or_else(|| io::Error::other("the step recorded no device occupancy"))?;
        println!(
            "prefill tokens={tokens:?} position={first_position} words={} row=transform argmax={} occupancy_us={}",
            prefill.len(),
            argmax(&prefill),
            occupancy.as_micros()
        );

        let decode = executor
            .decode(slot, 42, 8)
            .map_err(|refusal| io::Error::other(format!("decode: {refusal:?}")))?;
        if decode.len() != VOCABULARY as usize {
            return Err(DiagnosticError::Io(io::Error::other(format!(
                "decode answered {} words for a vocabulary of {VOCABULARY}",
                decode.len()
            ))));
        }
        let decode_payload = input_payload(&[42], 8);
        for (word, bits) in decode
            .iter()
            .zip(transformed_row(&decode_payload, row_bytes).iter())
        {
            if word.to_bits() != *bits {
                return Err(DiagnosticError::Io(io::Error::other(
                    "the decode row is not the transform of the payload the executor sent",
                )));
            }
        }
        println!(
            "decode token=42 position=8 words={} row=transform argmax={}",
            decode.len(),
            argmax(&decode)
        );

        println!(
            "verdict=the_serving_executor_drives_this_backend_through_its_own_tables_and_the_row_is_a_byte_transform"
        );
        executor
            .into_resource_owner()
            .close()
            .map_err(DiagnosticError::Cleanup)?;
        original_hosting
            .take()
            .ok_or_else(|| io::Error::other("the original hosting outcome is absent"))?
            .shutdown()?;
        Ok(())
    })();
    match outcome {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(cause) => {
            eprintln!("{cause:?}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn execution_opening_retains_actual_registration_refusal_through_diagnostic() {
        let mut registry = AdapterRegistry::new();
        let mut original = tenta_device::plugin::registry::HostedBackendConstruction::prepare();
        let mut plugin_tables = tables::tables();
        plugin_tables.struct_size = 0;
        original.register(&mut registry, &hosting::declaration(&plugin_tables));
        let raw = original.cause().expect("the actual registration refused") as *const _;
        let retention = EventRetentionPolicy::new(NonZeroUsize::new(1).expect("nonzero"));
        let reply = build_execution(
            HostingSelection::InProcess,
            &mut registry,
            retention,
            &mut original,
        );
        let diagnostic = match reply {
            Err(cause) => cause,
            Ok(_) => panic!("the refused original construction cannot open execution"),
        };
        assert!(!format!("{diagnostic:?}").is_empty());
        assert_eq!(
            raw,
            original.cause().expect("the same raw refusal remains") as *const _
        );
        assert!(original.plugin().is_none());
        assert!(original.take_host().is_none());
    }
}
