// =============================================================================
// File: session_model_tests.rs
// Description: Tests for typed model guard ownership and gate admission.
// Example: cargo test -p tenta-device --features fixture session_model
// =============================================================================

// The fixtures of these tests are Unix sockets and processes: off Unix the tests that use them are not built, and what only they use is not either.
#![cfg_attr(not(unix), allow(dead_code, unused_imports))]

use super::*;
use crate::plugin::api::PluginTables;
use crate::plugin::bridge::{WorkerExit, serve};
use crate::plugin::fixture;
use crate::plugin::hosting::InProcessAdapter;
use crate::plugin::repr::{ContentHashRepr, SecurityEnvelope};
use crate::plugin::status::Status;
use crate::plugin::{GroupFunction, PluginRefusal, PluginResult};
use sha2::Digest;
use std::io::{self, Read, Write};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};

use super::super::EventRetentionPolicy;
use super::super::{ExecutionFront, SessionInner};
use std::num::NonZeroUsize;

fn test_event_policy() -> EventRetentionPolicy {
    EventRetentionPolicy::new(NonZeroUsize::new(128).expect("positive test retention policy"))
}

fn session() -> Rc<SessionInner> {
    let adapter = InProcessAdapter::new(fixture::conforming_tables(), 1).expect("fixture tables");
    SessionInner::new(Box::new(adapter), 1, test_event_policy())
}

fn opened_model_with_tables(
    tables: PluginTables,
) -> (
    Rc<SessionInner>,
    ExecutionFront,
    super::super::BackendFront,
    ModelPort,
    DeviceFront,
    SecurityEnvelope,
) {
    let world = crate::plugin::conformance::ConformanceWorld::fixed();
    let adapter = InProcessAdapter::new(tables, 1).expect("fixture tables");
    let session = SessionInner::new(Box::new(adapter), 1, test_event_policy());
    let execution = ExecutionFront {
        session: Rc::clone(&session),
    };
    let backend = execution
        .create(world.create_info(1))
        .expect("backend created");
    let device = execution
        .open_device(&backend, world.physical_device, world.security)
        .expect("device opened");
    (
        Rc::clone(&session),
        execution,
        backend,
        ModelPort::from_session(session),
        device,
        world.security,
    )
}

fn opened_model() -> (
    Rc<SessionInner>,
    ExecutionFront,
    super::super::BackendFront,
    ModelPort,
    DeviceFront,
    SecurityEnvelope,
) {
    opened_model_with_tables(fixture::conforming_tables())
}

/// How a worker ended, without the adapter it retained.
#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkerExitClass {
    CleanShutdown,
    PeerClosed,
    Refused,
    Quarantined,
}

/// The pointer-free record a worker sends while retaining its original body: the disposition, the
/// copied refusal code and status, and the worker generation.
#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WorkerExitSummary {
    class: WorkerExitClass,
    cause: Option<(crate::plugin::error::RefusalCode, Status)>,
    generation: u64,
}

/// The parent's acknowledgement that it observed the worker's summary.
#[cfg(unix)]
struct WorkerExitAck;

/// How the worker side of the completion protocol ended. Anything but `Acknowledged` is a
/// quarantined completion.
#[cfg(unix)]
#[derive(Debug, PartialEq, Eq)]
enum WorkerCompletion {
    Acknowledged,
}

/// The bound on every wait of the thread completion protocol (design r3: the parent "receives with
/// a bounded timeout" and the worker waits "with a bounded `recv_timeout`"). It matches the
/// accepted `tests.rs` fixture and is generous so a loaded host is not mistaken for a lost worker.
#[cfg(unix)]
const WORKER_EXIT_DEADLINE: std::time::Duration = std::time::Duration::from_secs(60);

#[cfg(unix)]
struct WorkerJoin {
    thread: Option<std::thread::JoinHandle<WorkerCompletion>>,
    summary: Receiver<WorkerExitSummary>,
    ack: Option<SyncSender<WorkerExitAck>>,
    /// A clone of the client endpoint, read after the exit to prove no further traffic follows it.
    observer: Option<std::os::unix::net::UnixStream>,
    generation: u64,
}

/// Sends the pointer-free summary and retains the original body through acknowledgement. A missing
/// acknowledgement or undelivered summary keeps the same body in Closing.
#[cfg(unix)]
fn retain_worker_exit(
    exit: WorkerExit<'_, InProcessAdapter, std::os::unix::net::UnixStream>,
    summary: SyncSender<WorkerExitSummary>,
    ack: Receiver<WorkerExitAck>,
) -> WorkerCompletion {
    let class = match &exit {
        WorkerExit::CleanShutdown { .. } => WorkerExitClass::CleanShutdown,
        WorkerExit::PeerClosed { .. } => WorkerExitClass::PeerClosed,
        WorkerExit::Refused { .. } => WorkerExitClass::Refused,
        WorkerExit::Quarantined { .. } => WorkerExitClass::Quarantined,
    };
    let original = exit.original();
    let record = WorkerExitSummary {
        class,
        cause: original
            .dispatch_refusal()
            .or(original.preparation_refusal())
            .map(|error| (error.code(), error.status())),
        generation: original.generation(),
    };
    let mut summary_failure = None;
    let mut acknowledgement_failure = None;
    let write_shutdown_failure = original
        .stream()
        .shutdown(std::net::Shutdown::Write)
        .err()
        .filter(|error| {
            // macOS answers a write shutdown of a socket whose peer already closed with ENOTCONN.
            !(cfg!(target_os = "macos") && error.kind() == std::io::ErrorKind::NotConnected)
        });
    if write_shutdown_failure.is_none() {
        if let Err(error) = summary.send(record) {
            summary_failure = Some(error);
        } else if let Err(error) = ack.recv_timeout(WORKER_EXIT_DEADLINE) {
            acknowledgement_failure = Some(error);
        } else {
            return WorkerCompletion::Acknowledged;
        }
    }
    let _closing = (
        exit,
        write_shutdown_failure,
        summary_failure,
        acknowledgement_failure,
    );
    loop {
        std::thread::park();
    }
}

#[cfg(unix)]
impl WorkerJoin {
    /// Closes the client's sending half, receives the summary, verifies no further client traffic,
    /// acknowledges, joins in bounds and asserts the disposition.
    ///
    /// Every caller names the exit it expects: a fixture that shuts its host down expects
    /// `CleanShutdown` with no cause, and no other disposition passes for it. The close comes first,
    /// even while the parent's session still holds the endpoint, so a worker that did not end on
    /// its last request ends at that boundary and reports at once instead of at the deadline.
    fn join(
        mut self,
        expected: WorkerExitClass,
        cause: Option<(crate::plugin::error::RefusalCode, Status)>,
    ) {
        if let Some(observer) = &self.observer {
            observer
                .shutdown(std::net::Shutdown::Write)
                .or_else(|error| {
                    // macOS answers a write shutdown of a socket whose peer already closed with ENOTCONN.
                    if cfg!(target_os = "macos") && error.kind() == std::io::ErrorKind::NotConnected
                    {
                        Ok(())
                    } else {
                        Err(error)
                    }
                })
                .expect("client sending half closed");
        }
        let summary = self
            .summary
            .recv_timeout(WORKER_EXIT_DEADLINE)
            .unwrap_or_else(|error| panic!("the worker did not report its retained exit: {error}"));
        if let Some(mut observer) = self.observer.take() {
            // macOS refuses `SO_RCVTIMEO` with EINVAL on a socket whose peer has already closed;
            // that socket reads end-of-file at once, so the bound the timeout gives is not needed.
            if let Err(error) = observer.set_read_timeout(Some(WORKER_EXIT_DEADLINE)) {
                assert!(
                    cfg!(target_os = "macos") && error.kind() == std::io::ErrorKind::InvalidInput,
                    "observer read timeout: {error}"
                );
            }
            let mut byte = [0_u8; 1];
            assert_eq!(
                observer.read(&mut byte).expect("observer read"),
                0,
                "the worker endpoint sent traffic after its exit"
            );
        }
        self.ack
            .take()
            .expect("the worker acknowledgement is still owned")
            .send(WorkerExitAck)
            .unwrap_or_else(|_| panic!("the worker stopped waiting for acknowledgement"));
        let thread = self
            .thread
            .take()
            .expect("the worker thread is still owned");
        let deadline = std::time::Instant::now() + WORKER_EXIT_DEADLINE;
        while !thread.is_finished() {
            assert!(
                std::time::Instant::now() < deadline,
                "the worker did not finish after acknowledgement"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let completion = thread
            .join()
            .unwrap_or_else(|_| panic!("the worker thread panicked"));
        assert_eq!(
            completion,
            WorkerCompletion::Acknowledged,
            "the worker completion was quarantined"
        );
        assert_eq!(
            summary,
            WorkerExitSummary {
                class: expected,
                cause,
                generation: self.generation,
            },
            "the worker exited with an unexpected disposition"
        );
    }
}

#[cfg(unix)]
impl Drop for WorkerJoin {
    fn drop(&mut self) {
        if self.thread.is_none() {
            return;
        }
        // Lenient only while the test is already unwinding: the parent's session may still own
        // the client endpoint, so no exit can be observed yet, and a second panic here would abort
        // the process and hide the original failure. The detached worker ends when that endpoint
        // is dropped.
        if std::thread::panicking() {
            return;
        }
        panic!("a worker fixture was dropped without joining it against an expected exit");
    }
}

#[cfg(unix)]
fn opened_worker_model() -> (
    Rc<SessionInner>,
    ExecutionFront,
    super::super::BackendFront,
    ModelPort,
    DeviceFront,
    SecurityEnvelope,
    WorkerJoin,
) {
    opened_worker_model_with_tables(fixture::conforming_tables(), false)
}

#[cfg(unix)]
fn opened_worker_model_with_tables(
    tables: PluginTables,
    inject_seal_reservation: bool,
) -> (
    Rc<SessionInner>,
    ExecutionFront,
    super::super::BackendFront,
    ModelPort,
    DeviceFront,
    SecurityEnvelope,
    WorkerJoin,
) {
    let world = crate::plugin::conformance::ConformanceWorld::fixed();
    let (client_stream, worker_stream) =
        std::os::unix::net::UnixStream::pair().expect("worker stream pair");
    let (summary_sender, summary) = mpsc::sync_channel(1);
    let (ack_sender, ack) = mpsc::sync_channel(1);
    let observer = client_stream.try_clone().expect("observer endpoint clone");
    let worker_thread = std::thread::spawn(move || {
        let mut original = crate::plugin::bridge::WorkerServeBody::holding(
            crate::plugin::bridge::WorkerAdapterInput::Construct,
            worker_stream,
            1,
        );
        original.construct(|| InProcessAdapter::new(tables, 1));
        if inject_seal_reservation {
            crate::plugin::hosting::fail_next_reservation(GroupFunction::SealModel);
        }
        let exit = serve(std::pin::Pin::new(&mut original));
        retain_worker_exit(exit, summary_sender, ack)
    });
    let client = crate::plugin::bridge::BridgeClient::new(client_stream, 1);
    let session = SessionInner::new(Box::new(client), 1, test_event_policy());
    let execution = ExecutionFront {
        session: Rc::clone(&session),
    };
    let backend = execution
        .create(world.create_info(1))
        .expect("worker backend created");
    let device = execution
        .open_device(&backend, world.physical_device, world.security)
        .expect("worker device opened");
    (
        Rc::clone(&session),
        execution,
        backend,
        ModelPort::from_session(session),
        device,
        world.security,
        WorkerJoin {
            thread: Some(worker_thread),
            summary,
            ack: Some(ack_sender),
            observer: Some(observer),
            generation: 1,
        },
    )
}

fn span_hash(bytes: &[u8]) -> ContentHashRepr {
    let domain = b"tentaforge-model-chunk";
    let mut schema_name = [0_u8; ContentHashRepr::SCHEMA_NAME_CAPACITY];
    schema_name[..domain.len()].copy_from_slice(domain);
    ContentHashRepr {
        digest: sha2::Sha256::digest(bytes).into(),
        schema_name,
        schema_version: 1,
        schema_name_len: domain.len() as u32,
    }
}

extern "C" fn seal_without_writing(
    _load: crate::plugin::repr::ModelLoadHandle,
    _workspace: crate::plugin::repr::WorkspaceHandle,
    _context: *const crate::plugin::repr::ModelLoadContextRepr,
    _out: *mut crate::plugin::repr::ModelHandle,
) -> Status {
    Status::OK
}

static SEAL_CALLBACKS: AtomicUsize = AtomicUsize::new(0);
static DEFINITE_SEAL_CALLBACKS: AtomicUsize = AtomicUsize::new(0);
static ABORT_CALLBACKS: AtomicUsize = AtomicUsize::new(0);
static REPLAY_SEAL_CALLS: AtomicUsize = AtomicUsize::new(0);
static MISMATCH_SEAL_CALLS: AtomicUsize = AtomicUsize::new(0);

extern "C" fn counting_seal(
    load: crate::plugin::repr::ModelLoadHandle,
    workspace: crate::plugin::repr::WorkspaceHandle,
    context: *const crate::plugin::repr::ModelLoadContextRepr,
    out: *mut crate::plugin::repr::ModelHandle,
) -> Status {
    SEAL_CALLBACKS.fetch_add(1, Ordering::SeqCst);
    fixture::model_artifact_load_table()
        .seal_model
        .expect("fixture seal callback")(load, workspace, context, out)
}

extern "C" fn definite_seal_refusal_once(
    load: crate::plugin::repr::ModelLoadHandle,
    workspace: crate::plugin::repr::WorkspaceHandle,
    context: *const crate::plugin::repr::ModelLoadContextRepr,
    out: *mut crate::plugin::repr::ModelHandle,
) -> Status {
    if DEFINITE_SEAL_CALLBACKS.fetch_add(1, Ordering::SeqCst) == 0 {
        Status::INVALID
    } else {
        fixture::model_artifact_load_table()
            .seal_model
            .expect("fixture seal callback")(load, workspace, context, out)
    }
}

extern "C" fn definite_abort_refusal_once(
    load: crate::plugin::repr::ModelLoadHandle,
    workspace: crate::plugin::repr::WorkspaceHandle,
    context: *const crate::plugin::repr::ModelLoadContextRepr,
) -> Status {
    if ABORT_CALLBACKS.fetch_add(1, Ordering::SeqCst) == 0 {
        Status::INVALID
    } else {
        fixture::model_artifact_load_table()
            .abort_model_load
            .expect("fixture abort callback")(load, workspace, context)
    }
}

extern "C" fn refuse_seal_replay(
    load: crate::plugin::repr::ModelLoadHandle,
    workspace: crate::plugin::repr::WorkspaceHandle,
    context: *const crate::plugin::repr::ModelLoadContextRepr,
    out: *mut crate::plugin::repr::ModelHandle,
) -> Status {
    if REPLAY_SEAL_CALLS.fetch_add(1, Ordering::SeqCst) == 0 {
        fixture::model_artifact_load_table()
            .seal_model
            .expect("fixture seal callback")(load, workspace, context, out)
    } else {
        Status::DENIED
    }
}

extern "C" fn mismatch_seal_replay(
    load: crate::plugin::repr::ModelLoadHandle,
    workspace: crate::plugin::repr::WorkspaceHandle,
    context: *const crate::plugin::repr::ModelLoadContextRepr,
    out: *mut crate::plugin::repr::ModelHandle,
) -> Status {
    if MISMATCH_SEAL_CALLS.fetch_add(1, Ordering::SeqCst) == 0 {
        fixture::model_artifact_load_table()
            .seal_model
            .expect("fixture seal callback")(load, workspace, context, out)
    } else {
        crate::plugin::ffi::write_out_within_call(
            GroupFunction::SealModel,
            out,
            crate::plugin::repr::ModelHandle::new(999, 1),
        )
        .map_or(Status::INVALID, |_| Status::OK)
    }
}

fn begin_pair(
    source: &CurrentSourceOperation<'_, ()>,
    model: &ModelPort,
    device: &DeviceFront,
    security: SecurityEnvelope,
) -> ModelLoadWorkspacePairFront {
    let manifest = fixture::canonical_fixture_manifest();
    let snapshot = fixture::canonical_fixture_snapshot();
    let policy = fixture::canonical_fixture_policy();
    match model
        .try_begin_call(ModelOperation::BeginModelLoad)
        .expect("begin call admitted")
    {
        ModelCall::BeginModelLoad(call) => {
            let mut prepared = call
                .prepare(
                    source,
                    security,
                    device,
                    &manifest,
                    fixture::canonical_fixture_hash(&manifest),
                    &snapshot,
                    &policy,
                )
                .expect("begin prepared");
            prepared
                .check_authenticated_owner()
                .expect("begin owner authenticated");
            prepared
                .dispatch()
                .settle_with(|result| result.expect("begin succeeded"))
        }
        _ => panic!("wrong begin guard"),
    }
}

fn write_pair_chunk(
    source: &CurrentSourceOperation<'_, ()>,
    model: &ModelPort,
    load: &ModelLoadFront,
    security: SecurityEnvelope,
) {
    let payload = fixture::canonical_fixture_payload();
    let call = model
        .try_begin_call(ModelOperation::WriteModelChunk)
        .expect("write call admitted");
    let mut prepared = match call {
        ModelCall::WriteModelChunk(call) => call
            .prepare(source, security, load, 0, 0, &payload, span_hash(&payload))
            .expect("write prepared"),
        _ => panic!("wrong write guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("write owner authenticated");
    prepared
        .dispatch()
        .settle_with(|result| result.expect("write succeeded"));
}

fn seal_pair(
    source: &CurrentSourceOperation<'_, ()>,
    model: &ModelPort,
    load: &ModelLoadFront,
    workspace: &WorkspaceFront,
    security: SecurityEnvelope,
) -> ModelFront {
    let call = model
        .try_begin_call(ModelOperation::SealModel)
        .expect("seal call admitted");
    let mut prepared = match call {
        ModelCall::SealModel(call) => call
            .prepare(source, security, load, workspace)
            .expect("seal prepared"),
        _ => panic!("wrong seal guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("seal owner authenticated");
    prepared
        .dispatch()
        .settle_with(|result| result.expect("seal succeeded"))
}

fn abort_pair(
    source: &CurrentSourceOperation<'_, ()>,
    model: &ModelPort,
    load: &ModelLoadFront,
    workspace: &WorkspaceFront,
    security: SecurityEnvelope,
) {
    let call = model
        .try_begin_call(ModelOperation::AbortModelLoad)
        .expect("abort call admitted");
    let mut prepared = match call {
        ModelCall::AbortModelLoad(call) => call
            .prepare(source, security, load, workspace)
            .expect("abort prepared"),
        _ => panic!("wrong abort guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("abort owner authenticated");
    prepared
        .dispatch()
        .settle_with(|result| result.expect("abort succeeded"));
}

fn release_workspace(
    source: &CurrentSourceOperation<'_, ()>,
    model: &ModelPort,
    workspace: &WorkspaceFront,
    security: SecurityEnvelope,
) {
    let call = model
        .try_begin_call(ModelOperation::ReleaseWorkspace)
        .expect("workspace release call admitted");
    let mut prepared = match call {
        ModelCall::ReleaseWorkspace(call) => call
            .prepare(source, security, workspace)
            .expect("workspace release prepared"),
        _ => panic!("wrong workspace release guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("workspace release owner authenticated");
    prepared
        .dispatch()
        .settle_with(|result| result.expect("workspace released"));
}

fn release_model(
    source: &CurrentSourceOperation<'_, ()>,
    model: &ModelPort,
    sealed: &ModelFront,
    security: SecurityEnvelope,
) {
    let call = model
        .try_begin_call(ModelOperation::ReleaseModel)
        .expect("model release call admitted");
    let mut prepared = match call {
        ModelCall::ReleaseModel(call) => call
            .prepare(source, security, sealed)
            .expect("model release prepared"),
        _ => panic!("wrong model release guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("model release owner authenticated");
    prepared
        .dispatch()
        .settle_with(|result| result.expect("model released"));
}

struct ScriptedWorkerStream {
    input: std::io::Cursor<Vec<u8>>,
    writes: Rc<AtomicUsize>,
}

impl Read for ScriptedWorkerStream {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.input.read(buffer)
    }
}

impl Write for ScriptedWorkerStream {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        self.writes.fetch_add(1, Ordering::SeqCst);
        Ok(buffer.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn all_nine_model_operations_keep_their_declared_group_function() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let model = ModelPort::from_session(session());
    let operations = [
        ModelOperation::GetModelLoadCapability,
        ModelOperation::BeginModelLoad,
        ModelOperation::WriteModelChunk,
        ModelOperation::SealModel,
        ModelOperation::AbortModelLoad,
        ModelOperation::ReleaseModel,
        ModelOperation::AttachWorkspace,
        ModelOperation::GetWorkspaceCapacity,
        ModelOperation::ReleaseWorkspace,
    ];
    let functions = [
        GroupFunction::GetModelLoadCapability,
        GroupFunction::BeginModelLoad,
        GroupFunction::WriteModelChunk,
        GroupFunction::SealModel,
        GroupFunction::AbortModelLoad,
        GroupFunction::ReleaseModel,
        GroupFunction::AttachWorkspace,
        GroupFunction::GetWorkspaceCapacity,
        GroupFunction::ReleaseWorkspace,
    ];
    for (operation, expected) in operations.into_iter().zip(functions) {
        let call = model.try_begin_call(operation).expect("operation admitted");
        assert_eq!(call.operation(), operation);
        assert_eq!(super::function(operation), expected);
        drop(call);
    }
}

#[test]
fn the_gate_refuses_reentry_until_the_prepared_guard_is_dropped() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let model = ModelPort::from_session(session());
    let first = model
        .try_begin_call(ModelOperation::GetModelLoadCapability)
        .expect("first call admitted");
    assert!(matches!(
        model.try_begin_call(ModelOperation::BeginModelLoad),
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::BeginModelLoad,
            status: crate::plugin::status::Status::BUSY,
        })
    ));
    drop(first);
    assert!(model.try_begin_call(ModelOperation::BeginModelLoad).is_ok());
}

#[test]
fn retained_owner_is_reported_before_a_foreign_envelope_is_refused() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (_session, _execution, _backend, model, device, actual) = opened_model();
    let parent = fixture::published_source_parent(&model, &[&device], true);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let foreign = SecurityEnvelope {
        security_context: 12,
        tenant: 23,
    };
    let call = model
        .try_begin_call(ModelOperation::GetModelLoadCapability)
        .expect("call admitted");
    let mut prepared = match call {
        ModelCall::GetModelLoadCapability(call) => call
            .prepare(
                &source,
                foreign,
                &device,
                fixture::canonical_fixture_profile(),
            )
            .expect("structural preparation admitted"),
        _ => panic!("wrong typed guard"),
    };
    assert_eq!(prepared.owner().security(), actual);
    assert_eq!(prepared.owner().device_incarnation(), 1);
    assert!(matches!(
        prepared.check_authenticated_owner(),
        Err(PluginRefusal::SecurityContextAltered { .. })
    ));
}

#[test]
fn a_model_guard_rejects_a_device_from_a_foreign_session() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (_session_a, _execution_a, _backend_a, _model_a, device_a, security_a) = opened_model();
    let (_session_b, _execution_b, _backend_b, model_b, device_b, _security_b) = opened_model();
    let parent = fixture::published_source_parent(&model_b, &[&device_b], true);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let call = model_b
        .try_begin_call(ModelOperation::GetModelLoadCapability)
        .expect("call admitted");
    let result = match call {
        ModelCall::GetModelLoadCapability(call) => call.prepare(
            &source,
            security_a,
            &device_a,
            fixture::canonical_fixture_profile(),
        ),
        _ => panic!("wrong typed guard"),
    };
    assert!(result.is_err(), "foreign session device must be rejected");
}

#[test]
fn authenticated_capability_dispatches_and_settles_with_the_gate_held() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (_session, _execution, _backend, model, device, security) = opened_model();
    let parent = fixture::published_source_parent(&model, &[&device], true);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let call = model
        .try_begin_call(ModelOperation::GetModelLoadCapability)
        .expect("call admitted");
    let mut prepared = match call {
        ModelCall::GetModelLoadCapability(call) => call
            .prepare(
                &source,
                security,
                &device,
                fixture::canonical_fixture_profile(),
            )
            .expect("prepared capability"),
        _ => panic!("wrong typed guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("owner authenticated");
    let result = prepared.dispatch().settle_with(|result| result);
    assert!(result.is_ok(), "fixture capability failed: {result:?}");
}

#[test]
fn dropping_an_unsettled_pending_result_fences_the_session() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (_session, _execution, _backend, model, device, security) = opened_model();
    let parent = fixture::published_source_parent(&model, &[&device], true);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let call = model
        .try_begin_call(ModelOperation::GetModelLoadCapability)
        .expect("call admitted");
    let mut prepared = match call {
        ModelCall::GetModelLoadCapability(call) => call
            .prepare(
                &source,
                security,
                &device,
                fixture::canonical_fixture_profile(),
            )
            .expect("prepared capability"),
        _ => panic!("wrong typed guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("owner authenticated");
    drop(prepared.dispatch());
    assert!(matches!(
        model.try_begin_call(ModelOperation::BeginModelLoad),
        Err(PluginRefusal::StatePoisoned)
    ));
}

#[test]
fn a_callback_panic_is_fenced_before_the_model_gate_is_released() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let session = session();
    let permit = session
        .enter(GroupFunction::GetModelLoadCapability)
        .expect("model gate entered");
    let result: PluginResult<()> =
        session.call_held(&permit, GroupFunction::GetModelLoadCapability, |_| {
            panic!("test callback panic")
        });
    assert!(matches!(
        result,
        Err(PluginRefusal::PluginPanicked {
            function: GroupFunction::GetModelLoadCapability
        })
    ));
    assert!(session.terminal.get());
    assert!(matches!(
        ModelPort::from_session(session).try_begin_call(ModelOperation::BeginModelLoad),
        Err(PluginRefusal::StatePoisoned)
    ));
}

#[test]
fn typed_model_fronts_cover_abort_seal_replay_attach_capacity_and_release() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (session, execution, backend, model, device, security) = opened_model();
    let second_device = execution
        .open_device(
            &backend,
            crate::plugin::conformance::ConformanceWorld::fixed().physical_device + 1,
            security,
        )
        .expect("second device opened");
    let parent = fixture::published_source_parent(&model, &[&device, &second_device], true);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");

    let manifest = fixture::canonical_fixture_manifest();
    let snapshot = fixture::canonical_fixture_snapshot();
    let policy = fixture::canonical_fixture_policy();
    let first_pair = match model
        .try_begin_call(ModelOperation::BeginModelLoad)
        .expect("begin call admitted")
    {
        ModelCall::BeginModelLoad(call) => {
            let mut prepared = call
                .prepare(
                    &source,
                    security,
                    &device,
                    &manifest,
                    fixture::canonical_fixture_hash(&manifest),
                    &snapshot,
                    &policy,
                )
                .expect("begin prepared");
            prepared
                .check_authenticated_owner()
                .expect("begin owner authenticated");
            prepared
                .dispatch()
                .settle_with(|result| result.expect("begin succeeded"))
        }
        _ => panic!("wrong begin guard"),
    };
    let (abort_load, abort_workspace) = first_pair.split();
    let before_loading_refusals = fixture::model_resource_snapshot();

    let call = model
        .try_begin_call(ModelOperation::ReleaseWorkspace)
        .expect("loading release call admitted");
    let release_result = match call {
        ModelCall::ReleaseWorkspace(call) => call.prepare(&source, security, &abort_workspace),
        _ => panic!("wrong release guard"),
    };
    assert!(matches!(
        release_result,
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::ReleaseWorkspace,
            status: crate::plugin::status::Status::INVALID,
        })
    ));
    drop(release_result);

    let call = model
        .try_begin_call(ModelOperation::GetWorkspaceCapacity)
        .expect("loading capacity call admitted");
    let capacity_result = match call {
        ModelCall::GetWorkspaceCapacity(call) => call.prepare(&source, security, &abort_workspace),
        _ => panic!("wrong capacity guard"),
    };
    assert!(matches!(
        capacity_result,
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::GetWorkspaceCapacity,
            status: crate::plugin::status::Status::INVALID,
        })
    ));
    drop(capacity_result);
    assert_eq!(fixture::model_resource_snapshot(), before_loading_refusals);

    for _ in 0..2 {
        let call = model
            .try_begin_call(ModelOperation::AbortModelLoad)
            .expect("abort call admitted");
        let mut prepared = match call {
            ModelCall::AbortModelLoad(call) => call
                .prepare(&source, security, &abort_load, &abort_workspace)
                .expect("abort prepared"),
            _ => panic!("wrong abort guard"),
        };
        prepared
            .check_authenticated_owner()
            .expect("abort owner authenticated");
        prepared
            .dispatch()
            .settle_with(|result| result.expect("abort succeeded"));
    }

    let before_aborted_capacity = fixture::model_resource_snapshot();
    let call = model
        .try_begin_call(ModelOperation::GetWorkspaceCapacity)
        .expect("aborted capacity call admitted");
    let capacity_result = match call {
        ModelCall::GetWorkspaceCapacity(call) => call.prepare(&source, security, &abort_workspace),
        _ => panic!("wrong capacity guard"),
    };
    assert!(matches!(
        capacity_result,
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::GetWorkspaceCapacity,
            status: crate::plugin::status::Status::INVALID,
        })
    ));
    drop(capacity_result);
    assert_eq!(fixture::model_resource_snapshot(), before_aborted_capacity);

    let call = model
        .try_begin_call(ModelOperation::ReleaseWorkspace)
        .expect("aborted workspace release admitted");
    let mut prepared = match call {
        ModelCall::ReleaseWorkspace(call) => call
            .prepare(&source, security, &abort_workspace)
            .expect("aborted workspace release prepared"),
        _ => panic!("wrong release workspace guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("release owner authenticated");
    prepared
        .dispatch()
        .settle_with(|result| result.expect("aborted workspace released"));

    loan.settle()
        .unwrap_or_else(|_| panic!("the first source loan settles"));
    let loan = parent.issue(1).expect("a source loan for row 1");
    let source = loan.current().expect("the current source operation");
    let second_pair = match model
        .try_begin_call(ModelOperation::BeginModelLoad)
        .expect("second begin call admitted")
    {
        ModelCall::BeginModelLoad(call) => {
            let mut prepared = call
                .prepare(
                    &source,
                    security,
                    &second_device,
                    &manifest,
                    fixture::canonical_fixture_hash(&manifest),
                    &snapshot,
                    &policy,
                )
                .expect("second begin prepared");
            prepared
                .check_authenticated_owner()
                .expect("second begin owner authenticated");
            prepared
                .dispatch()
                .settle_with(|result| result.expect("second begin succeeded"))
        }
        _ => panic!("wrong second begin guard"),
    };
    let (load, workspace) = second_pair.split();
    let payload = fixture::canonical_fixture_payload();
    let call = model
        .try_begin_call(ModelOperation::WriteModelChunk)
        .expect("write call admitted");
    let mut prepared = match call {
        ModelCall::WriteModelChunk(call) => call
            .prepare(
                &source,
                security,
                &load,
                0,
                0,
                &payload,
                span_hash(&payload),
            )
            .expect("write prepared"),
        _ => panic!("wrong write guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("write owner authenticated");
    prepared
        .dispatch()
        .settle_with(|result| result.expect("write succeeded"));

    let call = model
        .try_begin_call(ModelOperation::SealModel)
        .expect("seal call admitted");
    let mut prepared = match call {
        ModelCall::SealModel(call) => call
            .prepare(&source, security, &load, &workspace)
            .expect("seal prepared"),
        _ => panic!("wrong seal guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("seal owner authenticated");
    let sealed_model = prepared
        .dispatch()
        .settle_with(|result| result.expect("seal succeeded"));

    let call = model
        .try_begin_call(ModelOperation::SealModel)
        .expect("seal replay admitted");
    let mut prepared = match call {
        ModelCall::SealModel(call) => call
            .prepare(&source, security, &load, &workspace)
            .expect("seal replay prepared"),
        _ => panic!("wrong seal replay guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("seal replay owner authenticated");
    let replayed_model = prepared
        .dispatch()
        .settle_with(|result| result.expect("seal replay succeeded"));
    drop(replayed_model);

    let call = model
        .try_begin_call(ModelOperation::AttachWorkspace)
        .expect("attach call admitted");
    let mut prepared = match call {
        ModelCall::AttachWorkspace(call) => call
            .prepare(&source, security, &sealed_model, &policy)
            .expect("attach prepared"),
        _ => panic!("wrong attach guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("attach owner authenticated");
    let attached_workspace = prepared
        .dispatch()
        .settle_with(|result| result.expect("attach succeeded"));

    let call = model
        .try_begin_call(ModelOperation::GetWorkspaceCapacity)
        .expect("capacity call admitted");
    let mut prepared = match call {
        ModelCall::GetWorkspaceCapacity(call) => call
            .prepare(&source, security, &attached_workspace)
            .expect("capacity prepared"),
        _ => panic!("wrong capacity guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("capacity owner authenticated");
    prepared
        .dispatch()
        .settle_with(|result| result.expect("capacity succeeded"));

    let call = model
        .try_begin_call(ModelOperation::ReleaseWorkspace)
        .expect("attached workspace release admitted");
    let mut prepared = match call {
        ModelCall::ReleaseWorkspace(call) => call
            .prepare(&source, security, &attached_workspace)
            .expect("attached workspace release prepared"),
        _ => panic!("wrong attached release guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("attached release owner authenticated");
    prepared
        .dispatch()
        .settle_with(|result| result.expect("attached workspace released"));

    let call = model
        .try_begin_call(ModelOperation::ReleaseWorkspace)
        .expect("original workspace release admitted");
    let mut prepared = match call {
        ModelCall::ReleaseWorkspace(call) => call
            .prepare(&source, security, &workspace)
            .expect("original workspace release prepared"),
        _ => panic!("wrong release guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("original release owner authenticated");
    prepared
        .dispatch()
        .settle_with(|result| result.expect("original workspace released"));

    let call = model
        .try_begin_call(ModelOperation::ReleaseModel)
        .expect("model release admitted");
    let mut prepared = match call {
        ModelCall::ReleaseModel(call) => call
            .prepare(&source, security, &sealed_model)
            .expect("model release prepared"),
        _ => panic!("wrong model release guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("model release owner authenticated");
    prepared
        .dispatch()
        .settle_with(|result| result.expect("model released"));

    loan.settle()
        .unwrap_or_else(|_| panic!("the source loan settles"));
    parent.retire_row(0).expect("source row 0 retires");
    parent.retire_row(1).expect("source row 1 retires");
    execution
        .close_device(&second_device)
        .expect("second device closed");
    execution
        .close_device(&device)
        .expect("device closed after model lifecycle");
    execution
        .destroy(&backend)
        .expect("backend destroyed after model lifecycle");
    assert_eq!(session.live_children.get(), 0);
    let host = super::super::TrustedExecutionHost {
        session: Rc::clone(&session),
    };
    host.shutdown().expect("host shutdown after model cleanup");
}

#[test]
fn a_foreign_abort_replay_is_prepared_structurally_and_refused_at_the_owner_check() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (_session, _execution, _backend, model, device, security) = opened_model();
    let parent = fixture::published_source_parent(&model, &[&device], true);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let pair = begin_pair(&source, &model, &device, security);
    let (load, workspace) = pair.split();
    for _ in 0..2 {
        abort_pair(&source, &model, &load, &workspace, security);
    }
    let foreign = SecurityEnvelope {
        security_context: security.security_context + 1,
        tenant: security.tenant,
    };
    let call = model
        .try_begin_call(ModelOperation::AbortModelLoad)
        .expect("foreign abort replay call admitted");
    let mut prepared = match call {
        ModelCall::AbortModelLoad(call) => call
            .prepare(&source, foreign, &load, &workspace)
            .expect("foreign abort replay structurally prepared"),
        _ => panic!("wrong abort guard"),
    };
    assert!(matches!(
        prepared.check_authenticated_owner(),
        Err(PluginRefusal::SecurityContextAltered { .. })
    ));
    drop(prepared);
}

#[test]
fn a_foreign_seal_replay_is_prepared_structurally_and_refused_at_the_owner_check() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (_session, _execution, _backend, model, device, security) = opened_model();
    let parent = fixture::published_source_parent(&model, &[&device], true);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let pair = begin_pair(&source, &model, &device, security);
    let (load, workspace) = pair.split();
    write_pair_chunk(&source, &model, &load, security);
    let _sealed = seal_pair(&source, &model, &load, &workspace, security);
    let foreign = SecurityEnvelope {
        security_context: security.security_context + 1,
        tenant: security.tenant,
    };
    let call = model
        .try_begin_call(ModelOperation::SealModel)
        .expect("foreign replay call admitted");
    let mut prepared = match call {
        ModelCall::SealModel(call) => call
            .prepare(&source, foreign, &load, &workspace)
            .expect("foreign replay structurally prepared"),
        _ => panic!("wrong seal guard"),
    };
    assert!(matches!(
        prepared.check_authenticated_owner(),
        Err(PluginRefusal::SecurityContextAltered { .. })
    ));
    drop(prepared);
}

#[test]
fn a_pre_callback_seal_refusal_reconciles_its_new_provisional_model_on_abort() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    SEAL_CALLBACKS.store(0, Ordering::SeqCst);
    let mut tables = fixture::conforming_tables();
    tables.model_artifact_load.table.seal_model = Some(counting_seal);
    let (session, execution, backend, model, device, security) = opened_model_with_tables(tables);
    let second_device = execution
        .open_device(
            &backend,
            crate::plugin::conformance::ConformanceWorld::fixed().physical_device + 1,
            security,
        )
        .expect("second device opened");
    let parent = fixture::published_source_parent(&model, &[&device, &second_device], true);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let manifest = fixture::canonical_fixture_manifest();
    let snapshot = fixture::canonical_fixture_snapshot();
    let policy = fixture::canonical_fixture_policy();
    let pair = match model
        .try_begin_call(ModelOperation::BeginModelLoad)
        .expect("begin call admitted")
    {
        ModelCall::BeginModelLoad(call) => {
            let mut prepared = call
                .prepare(
                    &source,
                    security,
                    &device,
                    &manifest,
                    fixture::canonical_fixture_hash(&manifest),
                    &snapshot,
                    &policy,
                )
                .expect("begin prepared");
            prepared
                .check_authenticated_owner()
                .expect("begin owner authenticated");
            prepared
                .dispatch()
                .settle_with(|result| result.expect("begin succeeded"))
        }
        _ => panic!("wrong begin guard"),
    };
    let (load, workspace) = pair.split();
    let children_before_seal = session.live_children.get();
    let fixture_before_seal = fixture::model_resource_snapshot();
    let call = model
        .try_begin_call(ModelOperation::SealModel)
        .expect("seal call admitted");
    let mut prepared = match call {
        ModelCall::SealModel(call) => call
            .prepare(&source, security, &load, &workspace)
            .expect("seal prepared"),
        _ => panic!("wrong seal guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("seal owner authenticated");
    crate::plugin::hosting::fail_next_reservation(GroupFunction::SealModel);
    let result = prepared.dispatch().settle_with(|result| result);
    assert!(matches!(
        result,
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::SealModel
        })
    ));
    assert_eq!(session.live_children.get(), children_before_seal + 1);
    assert!(
        load.model_state
            .borrow()
            .as_ref()
            .is_some_and(|state| state.get() == ChildState::Live)
    );
    assert_eq!(fixture::model_resource_snapshot(), fixture_before_seal);
    assert_eq!(SEAL_CALLBACKS.load(Ordering::SeqCst), 0);

    let call = model
        .try_begin_call(ModelOperation::AbortModelLoad)
        .expect("abort call admitted after seal refusal");
    let mut prepared = match call {
        ModelCall::AbortModelLoad(call) => call
            .prepare(&source, security, &load, &workspace)
            .expect("abort prepared after seal refusal"),
        _ => panic!("wrong abort guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("abort owner authenticated");
    let records = session.events.borrow_mut();
    prepared
        .dispatch()
        .settle_with(|result| result.expect("abort succeeded after seal refusal"));
    drop(records);
    assert_eq!(session.live_children.get(), children_before_seal - 1);
    assert!(load.model_state.borrow().is_none());

    let call = model
        .try_begin_call(ModelOperation::ReleaseWorkspace)
        .expect("release call admitted after abort");
    let mut prepared = match call {
        ModelCall::ReleaseWorkspace(call) => call
            .prepare(&source, security, &workspace)
            .expect("release prepared after abort"),
        _ => panic!("wrong release guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("release owner authenticated");
    prepared
        .dispatch()
        .settle_with(|result| result.expect("workspace released after abort"));

    loan.settle()
        .unwrap_or_else(|_| panic!("the first source loan settles"));
    let loan = parent.issue(1).expect("a source loan for row 1");
    let source = loan.current().expect("the current source operation");
    let second_pair = match model
        .try_begin_call(ModelOperation::BeginModelLoad)
        .expect("second begin call admitted")
    {
        ModelCall::BeginModelLoad(call) => {
            let mut prepared = call
                .prepare(
                    &source,
                    security,
                    &second_device,
                    &manifest,
                    fixture::canonical_fixture_hash(&manifest),
                    &snapshot,
                    &policy,
                )
                .expect("second begin prepared");
            prepared
                .check_authenticated_owner()
                .expect("second begin owner authenticated");
            prepared
                .dispatch()
                .settle_with(|result| result.expect("second begin succeeded"))
        }
        _ => panic!("wrong second begin guard"),
    };
    let (second_load, second_workspace) = second_pair.split();
    let payload = fixture::canonical_fixture_payload();
    let call = model
        .try_begin_call(ModelOperation::WriteModelChunk)
        .expect("second write call admitted");
    let mut prepared = match call {
        ModelCall::WriteModelChunk(call) => call
            .prepare(
                &source,
                security,
                &second_load,
                0,
                0,
                &payload,
                span_hash(&payload),
            )
            .expect("second write prepared"),
        _ => panic!("wrong second write guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("second write owner authenticated");
    prepared
        .dispatch()
        .settle_with(|result| result.expect("second write succeeded"));
    let call = model
        .try_begin_call(ModelOperation::SealModel)
        .expect("second seal call admitted");
    let mut prepared = match call {
        ModelCall::SealModel(call) => call
            .prepare(&source, security, &second_load, &second_workspace)
            .expect("second seal prepared"),
        _ => panic!("wrong second seal guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("second seal owner authenticated");
    let second_model = prepared
        .dispatch()
        .settle_with(|result| result.expect("second seal succeeded"));
    assert_eq!(SEAL_CALLBACKS.load(Ordering::SeqCst), 1);

    let call = model
        .try_begin_call(ModelOperation::ReleaseWorkspace)
        .expect("second workspace release admitted");
    let mut prepared = match call {
        ModelCall::ReleaseWorkspace(call) => call
            .prepare(&source, security, &second_workspace)
            .expect("second workspace release prepared"),
        _ => panic!("wrong second workspace release guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("second workspace release owner authenticated");
    prepared
        .dispatch()
        .settle_with(|result| result.expect("second workspace released"));
    let call = model
        .try_begin_call(ModelOperation::ReleaseModel)
        .expect("second model release admitted");
    let mut prepared = match call {
        ModelCall::ReleaseModel(call) => call
            .prepare(&source, security, &second_model)
            .expect("second model release prepared"),
        _ => panic!("wrong second model release guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("second model release owner authenticated");
    prepared
        .dispatch()
        .settle_with(|result| result.expect("second model released"));

    loan.settle()
        .unwrap_or_else(|_| panic!("the source loan settles"));
    parent.retire_row(0).expect("source row 0 retires");
    parent.retire_row(1).expect("source row 1 retires");
    execution
        .close_device(&second_device)
        .expect("second device closed");
    execution
        .close_device(&device)
        .expect("device closed after refusal recovery");
    execution
        .destroy(&backend)
        .expect("backend destroyed after refusal recovery");
    let host = super::super::TrustedExecutionHost { session };
    host.shutdown()
        .expect("host shutdown after refusal recovery");
}

#[test]
fn callback_entered_definite_seal_refusal_retains_the_provisional_model_for_replay() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    DEFINITE_SEAL_CALLBACKS.store(0, Ordering::SeqCst);
    ABORT_CALLBACKS.store(0, Ordering::SeqCst);
    let mut tables = fixture::conforming_tables();
    tables.model_artifact_load.table.seal_model = Some(definite_seal_refusal_once);
    tables.model_artifact_load.table.abort_model_load = Some(definite_abort_refusal_once);
    let (session, execution, backend, model, device, security) = opened_model_with_tables(tables);
    let parent = fixture::published_source_parent(&model, &[&device], true);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let pair = begin_pair(&source, &model, &device, security);
    let (load, workspace) = pair.split();
    write_pair_chunk(&source, &model, &load, security);
    let children_before_seal = session.live_children.get();
    let provisional = {
        let call = model
            .try_begin_call(ModelOperation::SealModel)
            .expect("seal call admitted");
        let mut prepared = match call {
            ModelCall::SealModel(call) => call
                .prepare(&source, security, &load, &workspace)
                .expect("seal prepared"),
            _ => panic!("wrong seal guard"),
        };
        prepared
            .check_authenticated_owner()
            .expect("seal owner authenticated");
        let result = prepared.dispatch().settle_with(|result| result);
        assert!(matches!(
            result,
            Err(PluginRefusal::PluginRefused {
                function: GroupFunction::SealModel,
                status: Status::INVALID
            })
        ));
        assert_eq!(DEFINITE_SEAL_CALLBACKS.load(Ordering::SeqCst), 1);
        assert_eq!(session.live_children.get(), children_before_seal + 1);
        load.model_state
            .borrow()
            .as_ref()
            .expect("provisional model retained")
            .clone()
    };

    let call = model
        .try_begin_call(ModelOperation::AbortModelLoad)
        .expect("abort call admitted");
    let mut prepared = match call {
        ModelCall::AbortModelLoad(call) => call
            .prepare(&source, security, &load, &workspace)
            .expect("abort prepared"),
        _ => panic!("wrong abort guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("abort owner authenticated");
    let abort_result = prepared.dispatch().settle_with(|result| result);
    assert!(matches!(
        abort_result,
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::AbortModelLoad,
            status: Status::INVALID,
        })
    ));
    assert_eq!(session.live_children.get(), children_before_seal + 1);
    assert_eq!(ABORT_CALLBACKS.load(Ordering::SeqCst), 1);
    assert!(Rc::ptr_eq(
        load.model_state
            .borrow()
            .as_ref()
            .expect("provisional model retained after refused abort"),
        &provisional
    ));

    let sealed = seal_pair(&source, &model, &load, &workspace, security);
    assert_eq!(DEFINITE_SEAL_CALLBACKS.load(Ordering::SeqCst), 2);
    assert!(Rc::ptr_eq(
        sealed
            .model_state
            .borrow()
            .as_ref()
            .expect("replay kept the provisional model"),
        &provisional
    ));
    release_workspace(&source, &model, &workspace, security);
    release_model(&source, &model, &sealed, security);
    loan.settle()
        .unwrap_or_else(|_| panic!("the source loan settles"));
    parent.retire_row(0).expect("source row 0 retires");
    execution
        .close_device(&device)
        .expect("device closed after replay reconciliation");
    execution
        .destroy(&backend)
        .expect("backend destroyed after replay reconciliation");
    let host = super::super::TrustedExecutionHost { session };
    host.shutdown()
        .expect("host shutdown after replay reconciliation");
}

#[test]
fn failed_abort_retains_a_provisional_model_until_abort_retries() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    ABORT_CALLBACKS.store(0, Ordering::SeqCst);
    let mut tables = fixture::conforming_tables();
    tables.model_artifact_load.table.abort_model_load = Some(definite_abort_refusal_once);
    let (session, execution, backend, model, device, security) = opened_model_with_tables(tables);
    let parent = fixture::published_source_parent(&model, &[&device], true);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let pair = begin_pair(&source, &model, &device, security);
    let (load, workspace) = pair.split();
    let children_before_seal = session.live_children.get();
    let call = model
        .try_begin_call(ModelOperation::SealModel)
        .expect("seal call admitted");
    let mut prepared = match call {
        ModelCall::SealModel(call) => call
            .prepare(&source, security, &load, &workspace)
            .expect("seal prepared"),
        _ => panic!("wrong seal guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("seal owner authenticated");
    crate::plugin::hosting::fail_next_reservation(GroupFunction::SealModel);
    prepared
        .dispatch()
        .settle_with(|result| result)
        .expect_err("seal refused");
    assert_eq!(session.live_children.get(), children_before_seal + 1);

    let call = model
        .try_begin_call(ModelOperation::AbortModelLoad)
        .expect("abort call admitted");
    let mut prepared = match call {
        ModelCall::AbortModelLoad(call) => call
            .prepare(&source, security, &load, &workspace)
            .expect("abort prepared"),
        _ => panic!("wrong abort guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("abort owner authenticated");
    let result = prepared.dispatch().settle_with(|result| result);
    assert!(matches!(
        result,
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::AbortModelLoad,
            status: Status::INVALID
        })
    ));
    assert_eq!(ABORT_CALLBACKS.load(Ordering::SeqCst), 1);
    assert_eq!(session.live_children.get(), children_before_seal + 1);
    assert!(load.model_state.borrow().is_some());

    abort_pair(&source, &model, &load, &workspace, security);
    assert_eq!(ABORT_CALLBACKS.load(Ordering::SeqCst), 2);
    assert_eq!(session.live_children.get(), children_before_seal - 1);
    assert!(load.model_state.borrow().is_none());
    release_workspace(&source, &model, &workspace, security);
    loan.settle()
        .unwrap_or_else(|_| panic!("the source loan settles"));
    parent.retire_row(0).expect("source row 0 retires");
    execution
        .close_device(&device)
        .expect("device closed after abort reconciliation");
    execution
        .destroy(&backend)
        .expect("backend destroyed after abort reconciliation");
    let host = super::super::TrustedExecutionHost { session };
    host.shutdown()
        .expect("host shutdown after abort reconciliation");
}

#[test]
fn seal_without_authenticated_context_reclaims_the_uninvoked_provisional_model() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    SEAL_CALLBACKS.store(0, Ordering::SeqCst);
    let mut tables = fixture::conforming_tables();
    tables.model_artifact_load.table.seal_model = Some(counting_seal);
    let (session, execution, backend, model, device, security) = opened_model_with_tables(tables);
    let parent = fixture::published_source_parent(&model, &[&device], true);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let pair = begin_pair(&source, &model, &device, security);
    let (load, workspace) = pair.split();
    write_pair_chunk(&source, &model, &load, security);
    let children_before_seal = session.live_children.get();
    let call = model
        .try_begin_call(ModelOperation::SealModel)
        .expect("seal call admitted");
    let prepared = match call {
        ModelCall::SealModel(call) => call
            .prepare(&source, security, &load, &workspace)
            .expect("seal prepared"),
        _ => panic!("wrong seal guard"),
    };
    let result = prepared.dispatch().settle_with(|result| result);
    assert!(matches!(
        result,
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::SealModel
        })
    ));
    assert_eq!(SEAL_CALLBACKS.load(Ordering::SeqCst), 0);
    assert_eq!(session.live_children.get(), children_before_seal);
    assert!(load.model_state.borrow().is_none());
    // The unchecked dispatch abandoned its owner binding, which fenced the source parent: a later
    // source-bearing prepare is refused, so the load cannot be aborted through it.
    let call = model
        .try_begin_call(ModelOperation::AbortModelLoad)
        .expect("abort call admitted");
    let refused = match call {
        ModelCall::AbortModelLoad(call) => call.prepare(&source, security, &load, &workspace),
        _ => panic!("wrong abort guard"),
    };
    assert!(matches!(
        refused,
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::AbortModelLoad
        })
    ));
    drop(refused);
    let _ = (execution, backend, device);
}

#[test]
fn an_uncertain_seal_result_retains_the_provisional_model_and_fences() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.model_artifact_load.table.seal_model = Some(seal_without_writing);
    let (session, _execution, _backend, model, device, security) = opened_model_with_tables(tables);
    let parent = fixture::published_source_parent(&model, &[&device], true);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let manifest = fixture::canonical_fixture_manifest();
    let snapshot = fixture::canonical_fixture_snapshot();
    let policy = fixture::canonical_fixture_policy();
    let pair = match model
        .try_begin_call(ModelOperation::BeginModelLoad)
        .expect("begin call admitted")
    {
        ModelCall::BeginModelLoad(call) => {
            let mut prepared = call
                .prepare(
                    &source,
                    security,
                    &device,
                    &manifest,
                    fixture::canonical_fixture_hash(&manifest),
                    &snapshot,
                    &policy,
                )
                .expect("begin prepared");
            prepared
                .check_authenticated_owner()
                .expect("begin owner authenticated");
            prepared
                .dispatch()
                .settle_with(|result| result.expect("begin succeeded"))
        }
        _ => panic!("wrong begin guard"),
    };
    let (load, workspace) = pair.split();
    let children_before_seal = session.live_children.get();
    let call = model
        .try_begin_call(ModelOperation::SealModel)
        .expect("seal call admitted");
    let mut prepared = match call {
        ModelCall::SealModel(call) => call
            .prepare(&source, security, &load, &workspace)
            .expect("seal prepared"),
        _ => panic!("wrong seal guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("seal owner authenticated");
    let result = prepared.dispatch().settle_with(|result| result);
    assert!(matches!(
        result,
        Err(PluginRefusal::MissingOutput {
            function: GroupFunction::SealModel
        })
    ));
    assert!(session.terminal.get());
    assert_eq!(session.live_children.get(), children_before_seal + 1);
    drop(load);
    drop(workspace);
}

#[test]
fn a_settlement_panic_fences_the_model_session() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (_session, _execution, _backend, model, device, security) = opened_model();
    let parent = fixture::published_source_parent(&model, &[&device], true);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let call = model
        .try_begin_call(ModelOperation::GetModelLoadCapability)
        .expect("capability call admitted");
    let mut prepared = match call {
        ModelCall::GetModelLoadCapability(call) => call
            .prepare(
                &source,
                security,
                &device,
                fixture::canonical_fixture_profile(),
            )
            .expect("capability prepared"),
        _ => panic!("wrong capability guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("capability owner authenticated");
    let pending = prepared.dispatch();
    let panic_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pending.settle_with(|_| panic!("settlement panic"));
    }));
    assert!(panic_result.is_err());
    assert!(matches!(
        model.try_begin_call(ModelOperation::BeginModelLoad),
        Err(PluginRefusal::StatePoisoned)
    ));
}

#[test]
fn an_abandoned_effectful_begin_result_fences_and_retains_fixture_state() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (session, _execution, _backend, model, device, security) = opened_model();
    let parent = fixture::published_source_parent(&model, &[&device], true);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let before = fixture::model_resource_snapshot();
    let manifest = fixture::canonical_fixture_manifest();
    let snapshot = fixture::canonical_fixture_snapshot();
    let policy = fixture::canonical_fixture_policy();
    let call = model
        .try_begin_call(ModelOperation::BeginModelLoad)
        .expect("begin call admitted");
    let mut prepared = match call {
        ModelCall::BeginModelLoad(call) => call
            .prepare(
                &source,
                security,
                &device,
                &manifest,
                fixture::canonical_fixture_hash(&manifest),
                &snapshot,
                &policy,
            )
            .expect("begin prepared"),
        _ => panic!("wrong begin guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("begin owner authenticated");
    drop(prepared.dispatch());
    let after = fixture::model_resource_snapshot();
    assert_eq!(after.sessions, before.sessions + 1);
    assert!(session.terminal.get());
    assert!(matches!(
        model.try_begin_call(ModelOperation::BeginModelLoad),
        Err(PluginRefusal::StatePoisoned)
    ));
}

#[test]
fn a_replay_refusal_preserves_the_accepted_model_record() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    REPLAY_SEAL_CALLS.store(0, Ordering::SeqCst);
    let mut tables = fixture::conforming_tables();
    tables.model_artifact_load.table.seal_model = Some(refuse_seal_replay);
    let (session, execution, backend, model, device, security) = opened_model_with_tables(tables);
    let parent = fixture::published_source_parent(&model, &[&device], true);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let pair = begin_pair(&source, &model, &device, security);
    let (load, workspace) = pair.split();
    write_pair_chunk(&source, &model, &load, security);
    let sealed = seal_pair(&source, &model, &load, &workspace, security);
    let call = model
        .try_begin_call(ModelOperation::SealModel)
        .expect("replay call admitted");
    let mut prepared = match call {
        ModelCall::SealModel(call) => call
            .prepare(&source, security, &load, &workspace)
            .expect("replay prepared"),
        _ => panic!("wrong replay guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("replay owner authenticated");
    let result = prepared.dispatch().settle_with(|result| result);
    assert!(matches!(
        result,
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::SealModel,
            status: Status::DENIED,
        })
    ));
    assert_eq!(REPLAY_SEAL_CALLS.load(Ordering::SeqCst), 2);

    let call = model
        .try_begin_call(ModelOperation::ReleaseWorkspace)
        .expect("workspace release admitted");
    let mut prepared = match call {
        ModelCall::ReleaseWorkspace(call) => call
            .prepare(&source, security, &workspace)
            .expect("workspace release prepared"),
        _ => panic!("wrong release guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("release owner authenticated");
    prepared
        .dispatch()
        .settle_with(|result| result.expect("workspace released"));
    let call = model
        .try_begin_call(ModelOperation::ReleaseModel)
        .expect("model release admitted");
    let mut prepared = match call {
        ModelCall::ReleaseModel(call) => call
            .prepare(&source, security, &sealed)
            .expect("model release prepared"),
        _ => panic!("wrong release model guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("model release owner authenticated");
    prepared
        .dispatch()
        .settle_with(|result| result.expect("model released"));
    loan.settle()
        .unwrap_or_else(|_| panic!("the source loan settles"));
    parent.retire_row(0).expect("source row 0 retires");
    execution
        .close_device(&device)
        .expect("device closed after replay refusal");
    execution
        .destroy(&backend)
        .expect("backend destroyed after replay refusal");
    let host = super::super::TrustedExecutionHost { session };
    host.shutdown().expect("host shutdown after replay refusal");
}

#[test]
fn a_mismatched_successful_replay_fences_and_preserves_the_accepted_model() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    MISMATCH_SEAL_CALLS.store(0, Ordering::SeqCst);
    let mut tables = fixture::conforming_tables();
    tables.model_artifact_load.table.seal_model = Some(mismatch_seal_replay);
    let (session, _execution, _backend, model, device, security) = opened_model_with_tables(tables);
    let parent = fixture::published_source_parent(&model, &[&device], true);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let pair = begin_pair(&source, &model, &device, security);
    let (load, workspace) = pair.split();
    write_pair_chunk(&source, &model, &load, security);
    let _sealed = seal_pair(&source, &model, &load, &workspace, security);
    let call = model
        .try_begin_call(ModelOperation::SealModel)
        .expect("replay call admitted");
    let mut prepared = match call {
        ModelCall::SealModel(call) => call
            .prepare(&source, security, &load, &workspace)
            .expect("replay prepared"),
        _ => panic!("wrong replay guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("replay owner authenticated");
    let result = prepared.dispatch().settle_with(|result| result);
    assert!(matches!(
        result,
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::SealModel
        })
    ));
    assert_eq!(MISMATCH_SEAL_CALLS.load(Ordering::SeqCst), 2);
    assert!(session.terminal.get());
    let snapshot = fixture::model_resource_snapshot();
    assert_eq!(snapshot.models, 1);
    assert_eq!(snapshot.sealed_sessions, 1);
}

#[test]
fn worker_model_guards_fence_and_emit_no_followup_ipc_after_transport_loss() {
    use crate::plugin::bridge::{Encoder, Wire};

    fn reply<T: Wire>(value: &T) -> Vec<u8> {
        let mut encoder = Encoder::new();
        encoder.u32(0);
        value.encode(&mut encoder);
        let payload = encoder.finish().expect("worker reply encoded");
        let mut frame = (payload.len() as u32).to_le_bytes().to_vec();
        frame.extend_from_slice(&payload);
        frame
    }

    let writes = Rc::new(AtomicUsize::new(0));
    let world = crate::plugin::conformance::ConformanceWorld::fixed();
    let mut input = reply(&crate::plugin::repr::BackendHandle::new(1, 1));
    input.extend_from_slice(&reply(&crate::plugin::repr::DeviceHandle::new(2, 1)));
    let adapter = crate::plugin::bridge::BridgeClient::new(
        ScriptedWorkerStream {
            input: std::io::Cursor::new(input),
            writes: Rc::clone(&writes),
        },
        1,
    );
    let session = SessionInner::new(Box::new(adapter), 1, test_event_policy());
    let execution = ExecutionFront {
        session: Rc::clone(&session),
    };
    let backend = execution
        .create(world.create_info(1))
        .expect("worker backend created");
    let device = execution
        .open_device(&backend, world.physical_device, world.security)
        .expect("worker device opened");
    let model = ModelPort::from_session(Rc::clone(&session));
    let security = world.security;
    let parent = fixture::published_source_parent(&model, &[&device], false);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let call = model
        .try_begin_call(ModelOperation::GetModelLoadCapability)
        .expect("worker capability call admitted");
    let mut prepared = match call {
        ModelCall::GetModelLoadCapability(call) => call
            .prepare(
                &source,
                security,
                &device,
                fixture::canonical_fixture_profile(),
            )
            .expect("worker capability prepared"),
        _ => panic!("wrong capability guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("worker capability owner authenticated");
    let worker_result = prepared.dispatch().settle_with(|result| result);
    assert!(matches!(
        worker_result,
        Err(PluginRefusal::WorkerLost { incarnation: 1 })
    ));
    let writes_after_loss = writes.load(Ordering::SeqCst);
    assert!(writes_after_loss > 0);
    assert!(matches!(
        model.try_begin_call(ModelOperation::BeginModelLoad),
        Err(PluginRefusal::WorkerLost { incarnation: 1 })
    ));
    assert_eq!(writes.load(Ordering::SeqCst), writes_after_loss);
}

#[cfg(unix)]
#[test]
fn worker_callback_entered_definite_seal_refusal_replays_the_same_provisional_model() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    DEFINITE_SEAL_CALLBACKS.store(0, Ordering::SeqCst);
    ABORT_CALLBACKS.store(0, Ordering::SeqCst);
    let mut tables = fixture::conforming_tables();
    tables.model_artifact_load.table.seal_model = Some(definite_seal_refusal_once);
    tables.model_artifact_load.table.abort_model_load = Some(definite_abort_refusal_once);
    let (session, execution, backend, model, device, security, worker_thread) =
        opened_worker_model_with_tables(tables, false);
    let parent = fixture::published_source_parent(&model, &[&device], false);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let pair = begin_pair(&source, &model, &device, security);
    let (load, workspace) = pair.split();
    write_pair_chunk(&source, &model, &load, security);
    let provisional = {
        let call = model
            .try_begin_call(ModelOperation::SealModel)
            .expect("worker seal call admitted");
        let mut prepared = match call {
            ModelCall::SealModel(call) => call
                .prepare(&source, security, &load, &workspace)
                .expect("worker seal prepared"),
            _ => panic!("wrong worker seal guard"),
        };
        prepared
            .check_authenticated_owner()
            .expect("worker seal owner authenticated");
        let result = prepared.dispatch().settle_with(|result| result);
        assert!(matches!(
            result,
            Err(PluginRefusal::PluginRefused {
                function: GroupFunction::SealModel,
                status: Status::INVALID
            })
        ));
        assert_eq!(DEFINITE_SEAL_CALLBACKS.load(Ordering::SeqCst), 1);
        load.model_state
            .borrow()
            .as_ref()
            .expect("worker provisional model retained")
            .clone()
    };
    let call = model
        .try_begin_call(ModelOperation::AbortModelLoad)
        .expect("worker abort call admitted");
    let mut prepared = match call {
        ModelCall::AbortModelLoad(call) => call
            .prepare(&source, security, &load, &workspace)
            .expect("worker abort prepared"),
        _ => panic!("wrong worker abort guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("worker abort owner authenticated");
    let result = prepared.dispatch().settle_with(|result| result);
    assert!(matches!(
        result,
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::AbortModelLoad,
            status: Status::INVALID,
        })
    ));
    assert_eq!(ABORT_CALLBACKS.load(Ordering::SeqCst), 1);
    assert!(Rc::ptr_eq(
        load.model_state
            .borrow()
            .as_ref()
            .expect("worker provisional model retained after refused abort"),
        &provisional
    ));
    let sealed = seal_pair(&source, &model, &load, &workspace, security);
    assert_eq!(DEFINITE_SEAL_CALLBACKS.load(Ordering::SeqCst), 2);
    assert!(Rc::ptr_eq(
        sealed
            .model_state
            .borrow()
            .as_ref()
            .expect("worker replay kept the provisional model"),
        &provisional
    ));
    release_workspace(&source, &model, &workspace, security);
    release_model(&source, &model, &sealed, security);
    loan.settle()
        .unwrap_or_else(|_| panic!("the source loan settles"));
    parent.retire_row(0).expect("source row 0 retires");
    execution
        .close_device(&device)
        .expect("worker device closed after replay");
    execution
        .destroy(&backend)
        .expect("worker backend destroyed after replay");
    let host = super::super::TrustedExecutionHost { session };
    host.shutdown().expect("worker host shutdown after replay");
    worker_thread.join(WorkerExitClass::CleanShutdown, None);
}

#[cfg(unix)]
#[test]
fn worker_pre_callback_seal_refusal_reconciles_on_abort_in_the_worker_thread() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    SEAL_CALLBACKS.store(0, Ordering::SeqCst);
    let mut tables = fixture::conforming_tables();
    tables.model_artifact_load.table.seal_model = Some(counting_seal);
    let (session, execution, backend, model, device, security, worker_thread) =
        opened_worker_model_with_tables(tables, true);
    let parent = fixture::published_source_parent(&model, &[&device], false);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let pair = begin_pair(&source, &model, &device, security);
    let (load, workspace) = pair.split();
    write_pair_chunk(&source, &model, &load, security);
    let children_before_seal = session.live_children.get();
    let call = model
        .try_begin_call(ModelOperation::SealModel)
        .expect("worker seal call admitted");
    let mut prepared = match call {
        ModelCall::SealModel(call) => call
            .prepare(&source, security, &load, &workspace)
            .expect("worker seal prepared"),
        _ => panic!("wrong worker seal guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("worker seal owner authenticated");
    let result = prepared.dispatch().settle_with(|result| result);
    assert!(matches!(
        result,
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::SealModel
        })
    ));
    assert_eq!(SEAL_CALLBACKS.load(Ordering::SeqCst), 0);
    assert_eq!(session.live_children.get(), children_before_seal + 1);
    assert!(load.model_state.borrow().is_some());
    abort_pair(&source, &model, &load, &workspace, security);
    assert_eq!(session.live_children.get(), children_before_seal - 1);
    assert!(load.model_state.borrow().is_none());
    assert_eq!(SEAL_CALLBACKS.load(Ordering::SeqCst), 0);
    release_workspace(&source, &model, &workspace, security);
    loan.settle()
        .unwrap_or_else(|_| panic!("the source loan settles"));
    parent.retire_row(0).expect("source row 0 retires");
    execution
        .close_device(&device)
        .expect("worker device closed after abort");
    execution
        .destroy(&backend)
        .expect("worker backend destroyed after abort");
    let host = super::super::TrustedExecutionHost { session };
    host.shutdown().expect("worker host shutdown after abort");
    worker_thread.join(WorkerExitClass::CleanShutdown, None);
}

#[cfg(unix)]
#[test]
fn worker_model_guards_cover_the_complete_nine_operation_lifecycle() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (session, execution, backend, model, device, security, worker_thread) =
        opened_worker_model();
    let parent = fixture::published_source_parent(&model, &[&device, &device], false);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let call = model
        .try_begin_call(ModelOperation::GetModelLoadCapability)
        .expect("worker capability call admitted");
    let mut prepared = match call {
        ModelCall::GetModelLoadCapability(call) => call
            .prepare(
                &source,
                security,
                &device,
                fixture::canonical_fixture_profile(),
            )
            .expect("worker capability prepared"),
        _ => panic!("wrong capability guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("worker capability owner authenticated");
    prepared
        .dispatch()
        .settle_with(|result| result.expect("worker capability succeeded"));

    let first_pair = begin_pair(&source, &model, &device, security);
    let (first_load, first_workspace) = first_pair.split();
    abort_pair(&source, &model, &first_load, &first_workspace, security);
    abort_pair(&source, &model, &first_load, &first_workspace, security);
    release_workspace(&source, &model, &first_workspace, security);

    loan.settle()
        .unwrap_or_else(|_| panic!("the first source loan settles"));
    let loan = parent.issue(1).expect("a source loan for row 1");
    let source = loan.current().expect("the current source operation");
    let pair = begin_pair(&source, &model, &device, security);
    let (load, workspace) = pair.split();
    write_pair_chunk(&source, &model, &load, security);
    let sealed = seal_pair(&source, &model, &load, &workspace, security);
    let policy = fixture::canonical_fixture_policy();
    let call = model
        .try_begin_call(ModelOperation::AttachWorkspace)
        .expect("worker attach call admitted");
    let mut prepared = match call {
        ModelCall::AttachWorkspace(call) => call
            .prepare(&source, security, &sealed, &policy)
            .expect("worker attach prepared"),
        _ => panic!("wrong attach guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("worker attach owner authenticated");
    let attached = prepared
        .dispatch()
        .settle_with(|result| result.expect("worker attach succeeded"));
    let call = model
        .try_begin_call(ModelOperation::GetWorkspaceCapacity)
        .expect("worker capacity call admitted");
    let mut prepared = match call {
        ModelCall::GetWorkspaceCapacity(call) => call
            .prepare(&source, security, &attached)
            .expect("worker capacity prepared"),
        _ => panic!("wrong capacity guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("worker capacity owner authenticated");
    prepared
        .dispatch()
        .settle_with(|result| result.expect("worker capacity succeeded"));
    release_workspace(&source, &model, &attached, security);
    release_workspace(&source, &model, &workspace, security);
    release_model(&source, &model, &sealed, security);
    loan.settle()
        .unwrap_or_else(|_| panic!("the source loan settles"));
    parent.retire_row(0).expect("source row 0 retires");
    parent.retire_row(1).expect("source row 1 retires");
    execution
        .close_device(&device)
        .expect("worker device closed");
    execution
        .destroy(&backend)
        .expect("worker backend destroyed");
    let host = super::super::TrustedExecutionHost { session };
    host.shutdown().expect("worker host shutdown");
    worker_thread.join(WorkerExitClass::CleanShutdown, None);
}

#[test]
fn dropping_a_live_model_does_not_claim_transport_retirement() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (session, _execution, _backend, model, device, security) = opened_model();
    let parent = fixture::published_source_parent(&model, &[&device], true);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let manifest = fixture::canonical_fixture_manifest();
    let snapshot = fixture::canonical_fixture_snapshot();
    let policy = fixture::canonical_fixture_policy();
    let pair = match model
        .try_begin_call(ModelOperation::BeginModelLoad)
        .expect("begin call admitted")
    {
        ModelCall::BeginModelLoad(call) => {
            let mut prepared = call
                .prepare(
                    &source,
                    security,
                    &device,
                    &manifest,
                    fixture::canonical_fixture_hash(&manifest),
                    &snapshot,
                    &policy,
                )
                .expect("begin prepared");
            prepared
                .check_authenticated_owner()
                .expect("begin owner authenticated");
            prepared
                .dispatch()
                .settle_with(|result| result.expect("begin succeeded"))
        }
        _ => panic!("wrong begin guard"),
    };
    let (load, workspace) = pair.split();
    let payload = fixture::canonical_fixture_payload();
    let call = model
        .try_begin_call(ModelOperation::WriteModelChunk)
        .expect("write call admitted");
    let mut prepared = match call {
        ModelCall::WriteModelChunk(call) => call
            .prepare(
                &source,
                security,
                &load,
                0,
                0,
                &payload,
                span_hash(&payload),
            )
            .expect("write prepared"),
        _ => panic!("wrong write guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("write owner authenticated");
    prepared
        .dispatch()
        .settle_with(|result| result.expect("write succeeded"));
    let call = model
        .try_begin_call(ModelOperation::SealModel)
        .expect("seal call admitted");
    let mut prepared = match call {
        ModelCall::SealModel(call) => call
            .prepare(&source, security, &load, &workspace)
            .expect("seal prepared"),
        _ => panic!("wrong seal guard"),
    };
    prepared
        .check_authenticated_owner()
        .expect("seal owner authenticated");
    let sealed_model = prepared
        .dispatch()
        .settle_with(|result| result.expect("seal succeeded"));
    let live_children = session.live_children.get();
    drop(sealed_model);
    assert_eq!(session.live_children.get(), live_children);
}

// ---- the graph words (ADR-0045; TF-P02-080 S3, contract 8.1) ---------------------------------

#[test]
fn the_two_graph_operations_keep_their_declared_group_function() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let model = ModelPort::from_session(session());
    for (operation, expected) in [
        (
            ModelOperation::BeginGraphLoad,
            GroupFunction::BeginGraphLoad,
        ),
        (ModelOperation::RunGraph, GroupFunction::RunGraph),
    ] {
        let call = model.try_begin_call(operation).expect("operation admitted");
        assert_eq!(call.operation(), operation);
        assert_eq!(super::function(operation), expected);
        drop(call);
    }
}

#[test]
fn the_span_operation_keeps_its_declared_group_function() {
    // ABI 21, group 23: the span word rides the model port as the tiers word does.
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let model = ModelPort::from_session(session());
    let call = model
        .try_begin_call(ModelOperation::SpanModel)
        .expect("operation admitted");
    assert_eq!(call.operation(), ModelOperation::SpanModel);
    assert!(matches!(call, ModelCall::SpanModel(_)));
    assert_eq!(
        super::function(ModelOperation::SpanModel),
        GroupFunction::SpanModel
    );
}

/// One run of the fixture graph through the session's `RunGraph` word on `slot`: two identity rows
/// from 2.5 and `state`. Answers the identity output, the state out and the value-dependent output.
fn graph_output(port: u32, bytes: &mut [u8]) -> crate::plugin::graph::GraphOutput<'_> {
    crate::plugin::graph::GraphOutput {
        port,
        dtype: crate::plugin::graph::GRAPH_DTYPE_F32,
        bytes,
        rank: 0,
        shape: [0; 8],
        written: 0,
    }
}

fn run_graph_word(
    source: &CurrentSourceOperation<'_, ()>,
    model: &ModelPort,
    sealed: &ModelFront,
    workspace: &WorkspaceFront,
    security: SecurityEnvelope,
    slot: u32,
    state: f32,
) -> PluginResult<(Vec<f32>, f32, Vec<f32>)> {
    use crate::plugin::graph::{
        GRAPH_DTYPE_F32, GraphOutput, GraphRequest, GraphTensor, TensorStorage,
    };
    let function = GroupFunction::RunGraph;
    let words = |values: &[f32]| -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    };
    let floats = |output: &GraphOutput<'_>| -> Vec<f32> {
        output.bytes[..output.written as usize]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect()
    };
    let identity = TensorStorage::copied(&words(&[2.5, 3.5, 4.5, 5.5, 6.5, 7.5]), function)?;
    let state_in = TensorStorage::copied(&words(&[state]), function)?;
    let mut shape = [0_u64; 8];
    shape[..2].copy_from_slice(&[2, 3]);
    let mut one = [0_u64; 8];
    one[0] = 1;
    let inputs = [
        GraphTensor {
            port: 0,
            dtype: GRAPH_DTYPE_F32,
            rank: 2,
            shape,
            bytes: identity.as_bytes(),
        },
        GraphTensor {
            port: 1,
            dtype: GRAPH_DTYPE_F32,
            rank: 1,
            shape: one,
            bytes: state_in.as_bytes(),
        },
    ];
    let mut identity_out = TensorStorage::zeroed(24, function)?;
    let mut state_out = TensorStorage::zeroed(4, function)?;
    let mut values_out = TensorStorage::zeroed(32, function)?;
    let mut outputs = [
        graph_output(0, identity_out.as_bytes_mut()),
        graph_output(1, state_out.as_bytes_mut()),
        graph_output(2, values_out.as_bytes_mut()),
    ];
    let mut requests = [GraphRequest {
        inputs: &inputs,
        outputs: &mut outputs,
    }];
    let call = model.try_begin_call(ModelOperation::RunGraph)?;
    let ModelCall::RunGraph(call) = call else {
        panic!("wrong run guard");
    };
    let mut prepared = call.prepare(source, security, sealed, workspace, slot)?;
    prepared.check_authenticated_owner()?;
    let answered = prepared
        .dispatch(&mut requests)
        .settle_with(|result| result)?;
    assert_eq!(answered, 1);
    let [identity_answer, state_answer, values_answer] = &outputs;
    Ok((
        floats(identity_answer),
        floats(state_answer)[0],
        floats(values_answer),
    ))
}

fn begin_fixture_graph(
    source: &CurrentSourceOperation<'_, ()>,
    model: &ModelPort,
    device: &DeviceFront,
    security: SecurityEnvelope,
) -> GraphLoadFront {
    let (inputs, outputs) = fixture::canonical_fixture_graph_ports();
    let load = fixture::canonical_fixture_graph_load(&inputs, &outputs, 2, 4);
    let manifest = fixture::canonical_fixture_manifest();
    match model
        .try_begin_call(ModelOperation::BeginGraphLoad)
        .expect("graph begin admitted")
    {
        ModelCall::BeginGraphLoad(call) => {
            let mut prepared = call
                .prepare(
                    source,
                    security,
                    device,
                    &manifest,
                    fixture::canonical_fixture_hash(&manifest),
                    load,
                )
                .expect("graph begin prepared");
            prepared
                .check_authenticated_owner()
                .expect("graph begin owner authenticated");
            prepared
                .dispatch()
                .settle_with(|result| result.expect("graph begin succeeded"))
        }
        _ => panic!("wrong graph begin guard"),
    }
}

/// Loads, runs and releases the graph on its actual slot, preserving chained state.
fn graph_words_cover_the_fixture_graph(
    model: &ModelPort,
    device: &DeviceFront,
    security: SecurityEnvelope,
    install: bool,
) {
    let parent = fixture::published_source_parent(model, &[device], install);
    let loan = parent.issue(0).expect("a source loan for row 0");
    let source = loan.current().expect("the current source operation");
    let graph = begin_fixture_graph(&source, model, device, security);
    assert_eq!(graph.arena_bytes_per_seat(), 4096);
    let (load, workspace) = graph.split();
    write_pair_chunk(&source, model, &load, security);
    let sealed = seal_pair(&source, model, &load, &workspace, security);
    let first = run_graph_word(&source, model, &sealed, &workspace, security, 0, 0.0)
        .expect("the first run");
    assert_eq!(
        first,
        (vec![2.5, 3.5, 4.5, 5.5, 6.5, 7.5], 1.0, vec![2.0, 2.0])
    );
    let second = run_graph_word(&source, model, &sealed, &workspace, security, 1, first.1)
        .expect("the chained run");
    assert_eq!(second.1, 2.0);
    assert!(
        run_graph_word(&source, model, &sealed, &workspace, security, 2, 0.0).is_err(),
        "a slot past the seats"
    );
    release_workspace(&source, model, &workspace, security);
    release_model(&source, model, &sealed, security);
    assert!(
        run_graph_word(&source, model, &sealed, &workspace, security, 0, 0.0).is_err(),
        "a released graph"
    );
    loan.settle()
        .unwrap_or_else(|_| panic!("the source loan settles"));
    parent.retire_row(0).expect("source row 0 retires");
}

#[test]
fn the_session_graph_words_load_run_and_release_in_process() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (_session, execution, backend, model, device, security) = opened_model();
    graph_words_cover_the_fixture_graph(&model, &device, security, true);
    execution.close_device(&device).expect("device closed");
    execution.destroy(&backend).expect("backend destroyed");
}

#[cfg(unix)]
#[test]
fn the_session_graph_words_load_run_and_release_through_a_worker() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (session, execution, backend, model, device, security, worker_thread) =
        opened_worker_model();
    graph_words_cover_the_fixture_graph(&model, &device, security, false);
    execution
        .close_device(&device)
        .expect("worker device closed");
    execution
        .destroy(&backend)
        .expect("worker backend destroyed");
    let host = super::super::TrustedExecutionHost { session };
    host.shutdown().expect("worker host shutdown");
    worker_thread.join(WorkerExitClass::CleanShutdown, None);
}

fn graph_abort_retires_its_workspace_before_settlement_owner_returns(
    session: &Rc<SessionInner>,
    model: &ModelPort,
    device: &DeviceFront,
    security: SecurityEnvelope,
    install: bool,
) {
    let parent = fixture::published_source_parent(model, &[device], install);
    let loan = parent.issue(0).expect("a source loan");
    let source = loan.current().expect("the original source operation");
    let baseline = session.live_children.get();
    let workspaces_before = fixture::model_resource_snapshot().workspaces;
    let graph = begin_fixture_graph(&source, model, device, security);
    let (load, workspace) = graph.split();
    assert_eq!(session.live_children.get(), baseline + 2);
    let call = model
        .try_begin_call(ModelOperation::AbortModelLoad)
        .expect("graph abort admitted");
    let ModelCall::AbortModelLoad(call) = call else {
        panic!("the graph abort word");
    };
    let mut prepared = call
        .prepare(&source, security, &load, &workspace)
        .expect("the original graph owners");
    prepared
        .check_authenticated_owner()
        .expect("the actual owner");
    let pending = prepared.dispatch();
    assert_eq!(load.state.get(), ChildState::Live);
    assert_eq!(workspace.state.get(), ChildState::Live);
    assert_eq!(session.live_children.get(), baseline + 2);
    pending.settle_with(|answer| {
        answer.expect("the graph abort returned success");
        assert_eq!(load.state.get(), ChildState::Retired);
        assert_eq!(workspace.state.get(), ChildState::Retired);
        assert_eq!(session.live_children.get(), baseline);
        assert!(matches!(
            model.try_begin_call(ModelOperation::GetModelLoadCapability),
            Err(PluginRefusal::PluginRefused {
                function: GroupFunction::GetModelLoadCapability,
                status: Status::BUSY,
            })
        ));
    });
    let aborted = fixture::model_resource_snapshot();
    assert_eq!(
        aborted.workspaces,
        workspaces_before + 1,
        "the terminal record remains"
    );
    assert_eq!((aborted.manifest_capacity, aborted.arena_capacity), (0, 0));
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security,
        device_incarnation: device.handle.generation(),
        source_operation: *source.context(),
    };
    let table = fixture::model_artifact_load_table();
    assert_eq!(
        table.abort_model_load.expect("the native abort")(load.handle, workspace.handle, &context,),
        Status::OK
    );
    assert_eq!(
        table.release_workspace.expect("the native release")(workspace.handle, &context,),
        Status::ALREADY_RELEASED
    );
    abort_pair(&source, model, &load, &workspace, security);
    assert_eq!(
        session.live_children.get(),
        baseline,
        "the terminal acknowledgement is stable"
    );

    let ModelCall::ReleaseWorkspace(call) = model
        .try_begin_call(ModelOperation::ReleaseWorkspace)
        .expect("workspace call admitted")
    else {
        panic!("the workspace release word");
    };
    assert!(call.prepare(&source, security, &workspace).is_err());

    let resident = begin_pair(&source, model, device, security);
    let (resident_load, resident_workspace) = resident.split();
    assert!(
        match model
            .try_begin_call(ModelOperation::AbortModelLoad)
            .expect("abort word")
        {
            ModelCall::AbortModelLoad(call) => call
                .prepare(&source, security, &resident_load, &workspace)
                .is_err(),
            _ => panic!("the abort word"),
        },
        "another load cannot borrow the retired graph workspace"
    );
    let foreign_graph = begin_fixture_graph(&source, model, device, security);
    let (foreign_load, foreign_workspace) = foreign_graph.split();
    let before_foreign_abort = fixture::model_resource_snapshot();
    assert_eq!(
        table.abort_model_load.expect("the native abort")(
            foreign_load.handle,
            resident_workspace.handle,
            &context,
        ),
        Status::DENIED,
        "a decoder workspace cannot authorize graph abort"
    );
    assert_eq!(fixture::model_resource_snapshot(), before_foreign_abort);
    abort_pair(&source, model, &foreign_load, &foreign_workspace, security);
    let after_valid_abort = fixture::model_resource_snapshot();
    for terminal in [load.handle, foreign_load.handle] {
        assert_eq!(
            table.abort_model_load.expect("the native abort")(
                terminal,
                resident_workspace.handle,
                &context,
            ),
            Status::DENIED,
            "a foreign workspace cannot acknowledge a terminal graph load"
        );
        assert_eq!(fixture::model_resource_snapshot(), after_valid_abort);
    }
    assert_eq!(
        table.abort_model_load.expect("the native abort")(
            foreign_load.handle,
            foreign_workspace.handle,
            &context,
        ),
        Status::OK,
        "the original graph acknowledgement is stable"
    );
    assert_eq!(fixture::model_resource_snapshot(), after_valid_abort);
    assert_eq!(
        table.release_workspace.expect("the native release")(foreign_workspace.handle, &context,),
        Status::ALREADY_RELEASED,
        "the confirmed graph abort consumed its original workspace"
    );
    assert_eq!(resident_workspace.state.get(), ChildState::Live);
    abort_pair(
        &source,
        model,
        &resident_load,
        &resident_workspace,
        security,
    );
    assert_eq!(resident_load.state.get(), ChildState::Retired);
    assert_eq!(resident_workspace.state.get(), ChildState::Live);
    assert_eq!(session.live_children.get(), baseline + 1);
    abort_pair(
        &source,
        model,
        &resident_load,
        &resident_workspace,
        security,
    );
    release_workspace(&source, model, &resident_workspace, security);
    assert_eq!(session.live_children.get(), baseline);
    let following = begin_fixture_graph(&source, model, device, security);
    let (following_load, following_workspace) = following.split();
    write_pair_chunk(&source, model, &following_load, security);
    let following_model = seal_pair(
        &source,
        model,
        &following_load,
        &following_workspace,
        security,
    );
    assert_eq!(
        run_graph_word(
            &source,
            model,
            &following_model,
            &following_workspace,
            security,
            0,
            0.0
        )
        .expect("the following graph is usable")
        .1,
        1.0
    );
    release_workspace(&source, model, &following_workspace, security);
    release_model(&source, model, &following_model, security);
    assert_eq!(session.live_children.get(), baseline);
    loan.settle()
        .unwrap_or_else(|_| panic!("the original loan settles"));
    parent.retire_row(0).expect("the source row retires");
}

#[test]
fn graph_and_decoder_fixture_abort_preserve_their_distinct_custody_in_process() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (session, execution, backend, model, device, security) = opened_model();
    graph_abort_retires_its_workspace_before_settlement_owner_returns(
        &session, &model, &device, security, true,
    );
    execution.close_device(&device).expect("the device closes");
    execution.destroy(&backend).expect("the backend closes");
}

#[cfg(unix)]
#[test]
fn graph_and_decoder_fixture_abort_preserve_their_distinct_custody_through_a_worker() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (session, execution, backend, model, device, security, worker_thread) =
        opened_worker_model();
    graph_abort_retires_its_workspace_before_settlement_owner_returns(
        &session, &model, &device, security, false,
    );
    execution
        .close_device(&device)
        .expect("the worker device closes");
    execution
        .destroy(&backend)
        .expect("the worker backend closes");
    let host = super::super::TrustedExecutionHost { session };
    host.shutdown().expect("the worker shuts down");
    worker_thread.join(WorkerExitClass::CleanShutdown, None);
}

#[test]
fn a_model_port_borrows_the_original_callback_panic_after_authenticated_settlement() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let (session, _execution, _backend, model, device, security) = opened_model();
    let parent = fixture::published_source_parent(&model, &[&device], true);
    let loan = parent.issue(0).expect("the original source loan");
    let source = loan.current().expect("the original operation");
    let payload = Box::new(vec![29_u8, 41, 53]);
    let original_address = std::ptr::from_ref(payload.as_ref()).cast::<()>();
    {
        let ModelCall::GetModelLoadCapability(call) = model
            .try_begin_call(ModelOperation::GetModelLoadCapability)
            .expect("the capability word")
        else {
            panic!("the capability word");
        };
        let mut prepared = call
            .prepare(
                &source,
                security,
                &device,
                fixture::canonical_fixture_profile(),
            )
            .expect("the authentic operation prepares");
        prepared
            .check_authenticated_owner()
            .expect("the original owner");
        prepared.permit.pending();
        let result: PluginResult<ModelArtifactLoadCapabilityRepr> =
            prepared
                .permit
                .call(&source, GroupFunction::GetModelLoadCapability, |_| {
                    std::panic::resume_unwind(payload)
                });
        let pending = pending(prepared.permit, result, prepared.binding);
        assert_eq!(
            pending
                .retained_session_panic()
                .expect("the original panic")
                .expect("present")
                .view()
                .address(),
            original_address
        );
        pending.settle_with(|answer| {
            assert_eq!(
                answer,
                Err(PluginRefusal::PluginPanicked {
                    function: GroupFunction::GetModelLoadCapability,
                })
            )
        });
    }
    assert_eq!(
        model
            .retained_session_panic()
            .expect("the same retained panic")
            .expect("present")
            .view()
            .address(),
        original_address
    );
    assert!(session.terminal.get());
    assert!(matches!(
        model.try_begin_call(ModelOperation::GetModelLoadCapability),
        Err(PluginRefusal::StatePoisoned)
    ));
    assert!(loan.settle().is_ok(), "the actual pending result settled");
}

fn poisoned_seal_abort_custody_and_following_work(
    session: &Rc<SessionInner>,
    model: &ModelPort,
    device: &DeviceFront,
    security: SecurityEnvelope,
    in_process: bool,
) {
    let parent = fixture::published_source_parent(model, &[device], in_process);
    let loan = parent.issue(0).expect("the original source loan");
    let source = loan.current().expect("the original operation");
    for graph in [false, true] {
        ABORT_CALLBACKS.store(0, Ordering::SeqCst);
        let baseline = session.live_children.get();
        let (load, workspace) = if graph {
            begin_fixture_graph(&source, model, device, security).split()
        } else {
            begin_pair(&source, model, device, security).split()
        };
        let allocated = fixture::model_resource_snapshot();
        assert!(allocated.arena_capacity > 0);
        let ModelCall::SealModel(call) = model
            .try_begin_call(ModelOperation::SealModel)
            .expect("the genuine seal word")
        else {
            panic!("the seal word");
        };
        let mut prepared = call
            .prepare(&source, security, &load, &workspace)
            .expect("the original load and workspace");
        prepared
            .check_authenticated_owner()
            .expect("the authentic owner");
        assert_eq!(
            prepared.dispatch().settle_with(|answer| answer).err(),
            Some(PluginRefusal::PluginRefused {
                function: GroupFunction::SealModel,
                status: Status::INVALID,
            })
        );
        let poisoned = fixture::model_resource_snapshot();
        assert_eq!(
            (poisoned.manifest_capacity, poisoned.arena_capacity),
            (0, 0)
        );
        assert_eq!(poisoned.poisoned_sessions, allocated.poisoned_sessions + 1);
        assert!(!session.terminal.get());
        assert_eq!(session.live_children.get(), baseline + 3);
        let provisional = load
            .model_state
            .borrow()
            .as_ref()
            .expect("the actual provisional front")
            .clone();
        let ModelCall::AbortModelLoad(call) = model
            .try_begin_call(ModelOperation::AbortModelLoad)
            .expect("the cleanup word")
        else {
            panic!("the abort word");
        };
        let mut prepared = call
            .prepare(&source, security, &load, &workspace)
            .expect("the original cleanup owners");
        prepared
            .check_authenticated_owner()
            .expect("the authentic cleanup owner");
        assert_eq!(
            prepared.dispatch().settle_with(|answer| answer),
            Err(PluginRefusal::PluginRefused {
                function: GroupFunction::AbortModelLoad,
                status: Status::INVALID,
            })
        );
        assert_eq!(ABORT_CALLBACKS.load(Ordering::SeqCst), 1);
        assert_eq!(fixture::model_resource_snapshot(), poisoned);
        assert_eq!(session.live_children.get(), baseline + 3);
        assert_eq!(provisional.get(), ChildState::Live);
        assert_eq!(
            (load.state.get(), workspace.state.get()),
            (ChildState::Live, ChildState::Live)
        );
        abort_pair(&source, model, &load, &workspace, security);
        assert_eq!(ABORT_CALLBACKS.load(Ordering::SeqCst), 2);
        assert_eq!(provisional.get(), ChildState::Retired);
        assert_eq!(load.state.get(), ChildState::Retired);
        assert!(load.model_state.borrow().is_none());
        assert_eq!(
            fixture::model_resource_snapshot().poisoned_sessions,
            allocated.poisoned_sessions
        );
        if graph {
            assert_eq!(workspace.state.get(), ChildState::Retired);
            assert_eq!(session.live_children.get(), baseline);
        } else {
            assert_eq!(workspace.state.get(), ChildState::Live);
            assert_eq!(session.live_children.get(), baseline + 1);
        }
        abort_pair(&source, model, &load, &workspace, security);
        assert_eq!(
            ABORT_CALLBACKS.load(Ordering::SeqCst),
            2,
            "the stable terminal acknowledgement has no third callback"
        );
        if !graph {
            release_workspace(&source, model, &workspace, security);
        }
        assert_eq!(session.live_children.get(), baseline);
        let (following_load, following_workspace) =
            begin_fixture_graph(&source, model, device, security).split();
        write_pair_chunk(&source, model, &following_load, security);
        let following_model = seal_pair(
            &source,
            model,
            &following_load,
            &following_workspace,
            security,
        );
        assert_eq!(
            run_graph_word(
                &source,
                model,
                &following_model,
                &following_workspace,
                security,
                0,
                0.0
            )
            .expect("the following legal graph")
            .1,
            1.0
        );
        release_workspace(&source, model, &following_workspace, security);
        release_model(&source, model, &following_model, security);
        assert_eq!(session.live_children.get(), baseline);
    }
    loan.settle()
        .unwrap_or_else(|_| panic!("the original loan settles"));
    parent.retire_row(0).expect("the source row retires");
}

#[test]
fn known_poisoned_seal_refusal_allows_typed_abort_and_following_work_in_process() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.model_artifact_load.table.abort_model_load = Some(definite_abort_refusal_once);
    let (session, execution, backend, model, device, security) = opened_model_with_tables(tables);
    poisoned_seal_abort_custody_and_following_work(&session, &model, &device, security, true);
    execution.close_device(&device).expect("the device closes");
    execution.destroy(&backend).expect("the backend closes");
    let host = super::super::TrustedExecutionHost { session };
    host.shutdown().expect("the original host closes");
}

#[cfg(unix)]
#[test]
fn known_poisoned_seal_refusal_allows_typed_abort_and_following_work_through_a_worker() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.model_artifact_load.table.abort_model_load = Some(definite_abort_refusal_once);
    let (session, execution, backend, model, device, security, worker_thread) =
        opened_worker_model_with_tables(tables, false);
    poisoned_seal_abort_custody_and_following_work(&session, &model, &device, security, false);
    execution
        .close_device(&device)
        .expect("the worker device closes");
    execution
        .destroy(&backend)
        .expect("the worker backend closes");
    let host = super::super::TrustedExecutionHost { session };
    host.shutdown().expect("the original worker host closes");
    worker_thread.join(WorkerExitClass::CleanShutdown, None);
}
