// =============================================================================
// File: session_retention_worker_tests.rs
// Description: Verifies bounded typed event retention through the worker transport.
// Example: cargo test -p tenta-device --lib session_retention_worker
// =============================================================================

#![cfg(unix)]

use super::super::ExecutionBufferBinding;
use super::*;
use crate::plugin::bridge::{BridgeClient, WorkerExit, serve};
use crate::plugin::conformance::{self, ConformanceWorld};
use crate::plugin::error::{PluginRefusal, RefusalCode};
use crate::plugin::fixture;
use crate::plugin::groups::GroupFunction;
use crate::plugin::hosting::InProcessAdapter;
use crate::plugin::repr::{ArtifactRepr, DeviceHandle, EventHandle, SliceRepr};
use crate::plugin::status::Status;
use std::io::Read;
use std::num::NonZeroUsize;
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

static WORKER_COPY_CALLS: AtomicUsize = AtomicUsize::new(0);
static WORKER_SUBMIT_CALLS: AtomicUsize = AtomicUsize::new(0);

struct WorkerExecutionFixture {
    host: Option<TrustedExecutionHost>,
    owner: Option<ExecutionResourceOwner>,
    worker: Option<JoinHandle<WorkerCompletion>>,
    exit_summary: Receiver<WorkerExitSummary>,
    exit_ack: Option<SyncSender<WorkerExitAck>>,
    /// A clone of the client endpoint, read after the exit to prove no further traffic follows it.
    observer: Option<UnixStream>,
    generation: u64,
    /// Whether the parent already waited for the summary, so an unwinding release never waits twice.
    summary_awaited: bool,
    /// Whether that wait delivered the summary.
    summary_received: bool,
}

/// How a worker ended, without the adapter it retained.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WorkerExitClass {
    CleanShutdown,
    PeerClosed,
    Refused,
    Quarantined,
}

/// The pointer-free record a worker sends while retaining its original body: the disposition, the
/// copied refusal code and status, and the worker generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WorkerExitSummary {
    class: WorkerExitClass,
    cause: Option<(RefusalCode, Status)>,
    generation: u64,
}

/// The parent's acknowledgement that it observed the worker's summary.
struct WorkerExitAck;

/// How the worker side of the completion protocol ended. Anything but `Acknowledged` is a
/// quarantined completion.
#[derive(Debug, PartialEq, Eq)]
enum WorkerCompletion {
    Acknowledged,
}

/// The bound on every wait of the thread completion protocol (design r3: the parent "receives with
/// a bounded timeout" and the worker waits "with a bounded `recv_timeout`"). It matches the
/// accepted `tests.rs` fixture and is generous so a loaded host is not mistaken for a lost worker.
const WORKER_EXIT_DEADLINE: Duration = Duration::from_secs(60);

/// Sends the pointer-free summary and retains the original body through acknowledgement. A missing
/// acknowledgement or undelivered summary keeps the same body in Closing.
fn retain_worker_exit(
    exit: WorkerExit<'_, InProcessAdapter, UnixStream>,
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

impl WorkerExecutionFixture {
    /// Closes the resources, shuts the host down and requires the worker's `CleanShutdown`.
    fn finish(mut self) {
        self.finish_checked();
    }

    fn finish_checked(&mut self) {
        self.owner
            .take()
            .expect("the worker owner is still retained")
            .close()
            .expect("worker resources close cleanly");
        self.host
            .take()
            .expect("the worker host is still retained")
            .shutdown()
            .expect("worker host shuts down cleanly");
        self.finish_worker(WorkerExitClass::CleanShutdown, None);
    }

    /// Closes the client's sending half, receives the summary, verifies no further client traffic,
    /// acknowledges, joins in bounds and asserts the disposition.
    ///
    /// The close comes first, even while test locals still hold execution handles on the endpoint,
    /// so a worker that did not end on its last request ends at that boundary and reports at once.
    fn finish_worker(&mut self, expected: WorkerExitClass, cause: Option<(RefusalCode, Status)>) {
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
        self.summary_awaited = true;
        let summary = self
            .exit_summary
            .recv_timeout(WORKER_EXIT_DEADLINE)
            .unwrap_or_else(|error| panic!("the worker did not report its retained exit: {error}"));
        self.summary_received = true;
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
        self.exit_ack
            .take()
            .expect("the worker acknowledgement is still owned")
            .send(WorkerExitAck)
            .unwrap_or_else(|_| panic!("the worker stopped waiting for acknowledgement"));
        let worker = self
            .worker
            .take()
            .expect("the worker thread is still retained");
        let deadline = Instant::now() + WORKER_EXIT_DEADLINE;
        while !worker.is_finished() {
            assert!(
                Instant::now() < deadline,
                "the worker did not finish after acknowledgement"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        let completion = worker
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

    /// Releases the worker without asserting a disposition. Reached only while the test is already
    /// unwinding: a second panic would abort the process and hide the original failure, so every
    /// step is bounded and ignores its own failure.
    fn release_while_panicking(&mut self) {
        if let Some(owner) = self.owner.take() {
            let _ = owner.close();
        }
        if let Some(host) = self.host.take() {
            let _ = host.shutdown();
        }
        if let Some(observer) = self.observer.take() {
            let _ = observer.shutdown(std::net::Shutdown::Write);
        }
        // A summary wait that already expired is not repeated: the deadline is spent once.
        let reported = self.summary_received
            || (!self.summary_awaited
                && self.exit_summary.recv_timeout(WORKER_EXIT_DEADLINE).is_ok());
        if let Some(ack) = self.exit_ack.take() {
            let _ = ack.send(WorkerExitAck);
        }
        // A worker that never reported is left detached rather than waited for a second time.
        if let Some(worker) = self.worker.take().filter(|_| reported) {
            let deadline = Instant::now() + WORKER_EXIT_DEADLINE;
            while !worker.is_finished() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            if worker.is_finished() {
                let _ = worker.join();
            }
        }
    }
}

impl Drop for WorkerExecutionFixture {
    fn drop(&mut self) {
        if self.worker.is_none() {
            return;
        }
        if std::thread::panicking() {
            self.release_while_panicking();
            return;
        }
        // A fixture dropped without `finish` still owes the same checked teardown and exit.
        self.finish_checked();
    }
}

fn worker_event_policy(limit: usize) -> EventRetentionPolicy {
    EventRetentionPolicy::new(
        NonZeroUsize::new(limit).expect("worker test retention limit is positive"),
    )
}

fn worker_execution_fixture(
    tables: crate::plugin::api::PluginTables,
    limit: usize,
) -> WorkerExecutionFixture {
    let (client_stream, worker_stream) = UnixStream::pair().expect("worker stream pair");
    let (summary_sender, exit_summary) = mpsc::sync_channel(1);
    let (exit_ack, ack_receiver) = mpsc::sync_channel(1);
    let observer = client_stream.try_clone().expect("observer endpoint clone");
    let worker = std::thread::spawn(move || {
        let mut original = crate::plugin::bridge::WorkerServeBody::holding(
            crate::plugin::bridge::WorkerAdapterInput::Construct,
            worker_stream,
            1,
        );
        original.construct(|| InProcessAdapter::new(tables, 1));
        let exit = serve(std::pin::Pin::new(&mut original));
        retain_worker_exit(exit, summary_sender, ack_receiver)
    });
    let client = BridgeClient::new(client_stream, 1);
    let host = TrustedExecutionHost::from_owned(Box::new(client), 1, worker_event_policy(limit))
        .expect("worker host has a valid generation");
    let execution = host.execution();
    let world = ConformanceWorld::fixed();
    let backend = execution.create(world.create_info(1)).expect("backend");
    let device = execution
        .open_device(&backend, world.physical_device, world.security)
        .expect("device");
    let executable = execution
        .compile_region(
            &device,
            &ArtifactRepr::from_hash(conformance::region_address()),
        )
        .expect("executable");
    let input_allocation = execution.alloc(&device, 32).expect("input allocation");
    let output_allocation = execution.alloc(&device, 32).expect("output allocation");
    let input = ExecutionBufferBinding::new(
        &input_allocation,
        0,
        16,
        0,
        crate::plugin::repr::ExecutionBufferRepr::ACCESS_READ,
    )
    .expect("input binding");
    let output = ExecutionBufferBinding::new(
        &output_allocation,
        0,
        16,
        1,
        crate::plugin::repr::ExecutionBufferRepr::ACCESS_WRITE,
    )
    .expect("output binding");
    execution
        .bind(
            &executable,
            &conformance::bind_info(&world),
            &[input, output],
        )
        .expect("binding");
    let owner = ExecutionResourceOwner::new(
        execution,
        backend,
        device,
        executable,
        input_allocation,
        output_allocation,
    )
    .expect("execution owner");
    WorkerExecutionFixture {
        host: Some(host),
        owner: Some(owner),
        worker: Some(worker),
        exit_summary,
        exit_ack: Some(exit_ack),
        observer: Some(observer),
        generation: 1,
        summary_awaited: false,
        summary_received: false,
    }
}

extern "C" fn worker_copy_from_host(
    _device: DeviceHandle,
    _allocation: u64,
    _offset: u64,
    _source: SliceRepr<u8>,
    out: *mut EventHandle,
) -> Status {
    WORKER_COPY_CALLS.fetch_add(1, Ordering::SeqCst);
    super::ffi::write_out_within_call(GroupFunction::CopyFromHost, out, EventHandle::new(8100, 1))
        .map_or(Status::INVALID, |_| Status::OK)
}

extern "C" fn worker_submit(
    _queue: super::repr::QueueHandle,
    _identity: *const super::repr::BackendSubmitIdentity,
    out: *mut EventHandle,
) -> Status {
    let call = WORKER_SUBMIT_CALLS.fetch_add(1, Ordering::SeqCst);
    let handle = match call {
        0 => EventHandle::new(8200, 1),
        1 => EventHandle::new(8201, 1),
        _ => EventHandle::new(8202, 1),
    };
    super::ffi::write_out_within_call(GroupFunction::Submit, out, handle)
        .map_or(Status::INVALID, |_| Status::OK)
}

#[cfg(unix)]
#[test]
fn worker_capacity_refusal_preserves_credit_and_reclaims_after_wait_and_free() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    WORKER_COPY_CALLS.store(0, Ordering::SeqCst);
    let mut tables = fixture::conforming_tables();
    tables.memory.table.copy_from_host = Some(worker_copy_from_host);
    let fixture = worker_execution_fixture(tables, 1);
    let execution = fixture.owner.as_ref().expect("owner").execution().clone();
    let extra = execution
        .alloc(fixture.owner.as_ref().expect("owner").device(), 32)
        .expect("extra allocation");
    let first = execution
        .copy_from_host(&extra, 0, &[1])
        .expect("the final worker event credit is admitted");
    assert_eq!(WORKER_COPY_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(execution.session.events.borrow().len(), 1);
    let refused = execution.copy_from_host(&extra, 0, &[2]);
    assert!(matches!(
        refused,
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::CopyFromHost
        })
    ));
    assert_eq!(WORKER_COPY_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(execution.session.events.borrow().len(), 1);
    assert!(!execution.terminally_fenced());
    execution.wait_event(&first, 0).expect("worker event wait");
    execution.free(&extra).expect("producer cleanup");
    assert_eq!(execution.session.events.borrow().len(), 0);
    let replacement = execution
        .alloc(fixture.owner.as_ref().expect("owner").device(), 32)
        .expect("replacement allocation");
    let second = execution
        .copy_from_host(&replacement, 0, &[3])
        .expect("reclaimed worker event credit");
    assert_eq!(WORKER_COPY_CALLS.load(Ordering::SeqCst), 2);
    execution.wait_event(&second, 0).expect("replacement wait");
    execution
        .free(&replacement)
        .expect("replacement producer cleanup");
    fixture.finish();
}

#[cfg(unix)]
#[test]
fn worker_submit_replay_is_admitted_below_cap_and_refused_at_cap() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    WORKER_SUBMIT_CALLS.store(0, Ordering::SeqCst);
    let mut tables = fixture::conforming_tables();
    tables.queues_events.table.submit = Some(worker_submit);
    let fixture = worker_execution_fixture(tables, 2);
    let execution = fixture.owner.as_ref().expect("owner").execution().clone();
    let queue = execution
        .create_queue(fixture.owner.as_ref().expect("owner").device(), 0)
        .expect("queue");
    let world = ConformanceWorld::fixed();
    let identity = conformance::identity_for(&world, 41);
    let first = execution
        .submit(&queue, &identity, &[])
        .expect("first worker submit");
    let replay = execution
        .submit(&queue, &identity, &[])
        .expect("live replay below the typed cap");
    assert_eq!(WORKER_SUBMIT_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(execution.session.events.borrow().len(), 1);
    let second_identity = conformance::identity_for(&world, 42);
    let second = execution
        .submit(&queue, &second_identity, &[])
        .expect("second distinct worker submit");
    assert_eq!(execution.session.events.borrow().len(), 2);
    let refused = execution.submit(&queue, &identity, &[]);
    assert!(matches!(
        refused,
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::Submit
        })
    ));
    assert_eq!(WORKER_SUBMIT_CALLS.load(Ordering::SeqCst), 2);
    assert_eq!(execution.session.events.borrow().len(), 2);
    assert!(!execution.terminally_fenced());
    execution.wait_event(&first, 0).expect("first submit wait");
    assert!(matches!(
        execution.wait_event(&replay, 0),
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::WaitEvent,
            status: Status::ALREADY_RELEASED,
        })
    ));
    execution
        .wait_event(&second, 0)
        .expect("second submit wait");
    execution.destroy_queue(&queue).expect("queue cleanup");
    fixture.finish();
}

static WATERMARK_EXECUTE_CALLS: AtomicUsize = AtomicUsize::new(0);

extern "C" fn counted_execute(
    executable: crate::plugin::repr::ExecutableHandle,
    info: *const crate::plugin::api::ExecuteInfoRepr,
    out: *mut crate::plugin::api::ExecuteResultRepr,
) -> Status {
    WATERMARK_EXECUTE_CALLS.fetch_add(1, Ordering::SeqCst);
    fixture::conforming_tables()
        .executable
        .table
        .execute
        .expect("fixture execute callback")(executable, info, out)
}

/// One pass of the ADR-0036 execute rule over `execution`, the same in both hosting modes.
fn waited_execute_identity_is_a_terminal_duplicate(
    execution: &ExecutionFront,
    owner: &ExecutionResourceOwner,
) {
    let world = ConformanceWorld::fixed();
    let buffers = super::super::ExecutionBuffersFront::new(&[], &[]).expect("empty buffers");
    let execute = |intent: u64| {
        let (info, preconditions, contracts) = execute_info(&world, intent);
        execution.execute(
            owner.executable(),
            &info,
            &preconditions,
            &contracts,
            &[],
            &buffers,
        )
    };
    let first = execute(131).expect("the first execute");
    // A live repeat is the original event, with no second callback.
    let live = execute(131).expect("the live repeat");
    assert_eq!(live.event.handle, first.event.handle);
    assert_eq!(WATERMARK_EXECUTE_CALLS.load(Ordering::SeqCst), 1);
    execution
        .wait_event(first.event(), 0)
        .expect("the execute settles");
    // Nothing of the event is left but the watermark, and the repeat is refused before effect.
    let counts = execution.retained_record_counts();
    assert_eq!(counts.session_events, 0);
    assert_eq!(counts.transport.terminal, 0);
    assert_eq!(counts.transport.watermarks, 1);
    assert!(matches!(
        execute(131),
        Err(PluginRefusal::PluginRefused {
            function: GroupFunction::Execute,
            status: Status::BUSY,
        })
    ));
    assert_eq!(WATERMARK_EXECUTE_CALLS.load(Ordering::SeqCst), 1);
    assert!(!execution.terminally_fenced());
    // Both fronts of the retired event answer for themselves.
    for front in [first.event(), live.event()] {
        assert!(matches!(
            execution.query_event(front),
            Err(PluginRefusal::PluginRefused {
                function: GroupFunction::QueryEvent,
                status: Status::ALREADY_RELEASED,
            })
        ));
    }
    // The next intent is new work.
    let next = execute(132).expect("the next intent");
    assert_eq!(WATERMARK_EXECUTE_CALLS.load(Ordering::SeqCst), 2);
    execution.wait_event(next.event(), 0).expect("it settles");
    let counts = execution.retained_record_counts();
    assert_eq!(
        (counts.session_events, counts.transport.terminal),
        (0, 0),
        "a waited execute leaves no record"
    );
    assert_eq!(counts.transport.watermarks, 1);
}

/// **A waited execute identity is refused by its watermark, and nothing else of it is kept, in
/// both hosting modes** (ADR-0036).
///
/// **Mutation.** Skip the watermark raise in `retire_waited`: the repeat reaches the backend a
/// second time. Keep the terminal record on a front-retiring wait: the terminal count is one.
#[cfg(unix)]
#[test]
fn a_waited_execute_identity_is_refused_by_its_watermark_in_both_modes() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.executable.table.execute = Some(counted_execute);

    WATERMARK_EXECUTE_CALLS.store(0, Ordering::SeqCst);
    let in_process = execution_fixture_with_tables(tables);
    let execution = in_process.owner.execution().clone();
    waited_execute_identity_is_a_terminal_duplicate(&execution, &in_process.owner);
    in_process.owner.close().expect("in-process owner cleanup");
    in_process
        .host
        .shutdown()
        .expect("in-process host shutdown");

    WATERMARK_EXECUTE_CALLS.store(0, Ordering::SeqCst);
    let worker = worker_execution_fixture(tables, 4);
    let owner = worker.owner.as_ref().expect("owner");
    let execution = owner.execution().clone();
    waited_execute_identity_is_a_terminal_duplicate(&execution, owner);
    drop(execution);
    worker.finish();
}

/// **Every dedupe and watermark answer over a long sequence of executes, against an expectation
/// computed beside it** (ADR-0018 exact replay, ADR-0036 bounded records).
///
/// The property, stated once and checked two hundred times: a fresh submission intent reaches the
/// backend exactly once; a repeat of it while its event is live is the *same* event and reaches the
/// backend not at all; once that event has been waited on, the same intent — and every intent below
/// it in the same attempt domain — is refused `BUSY` **before effect**; and what the registry keeps
/// for all of it is one watermark, no live event and no terminal record, however long the sequence
/// runs.
///
/// This is the H1 witness that the registry's hasher is a hasher and nothing else. Its maps are the
/// ones whose `RandomState` H1 replaced, every answer here is decided by a record comparison rather
/// than by a digest, and the count of backend calls is the independent expectation: it is computed
/// from the sequence, not read back from the registry.
///
/// **Mutation.** Give `HandleHasher::finish` a constant: every key collides, this still passes, and
/// it passes slowly — which is the point, a hasher cannot change an answer. Give `HandleHasher`
/// a `write_u64` that ignores the second word of a `(raw, generation)` key: the live repeat in
/// step 2 stops finding its event. Skip the watermark raise in `retire_waited`: step 4 reaches the
/// backend and the call count diverges on the first iteration.
#[cfg(unix)]
#[test]
fn dedupe_and_watermark_answer_the_same_over_a_long_sequence_of_executes() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(fixture::Behaviour::conforming());
    let mut tables = fixture::conforming_tables();
    tables.executable.table.execute = Some(counted_execute);
    WATERMARK_EXECUTE_CALLS.store(0, Ordering::SeqCst);

    let in_process = execution_fixture_with_tables(tables);
    let execution = in_process.owner.execution().clone();
    let owner = &in_process.owner;
    let world = ConformanceWorld::fixed();
    let buffers = super::super::ExecutionBuffersFront::new(&[], &[]).expect("empty buffers");
    let execute = |intent: u64| {
        let (info, preconditions, contracts) = execute_info(&world, intent);
        execution.execute(
            owner.executable(),
            &info,
            &preconditions,
            &contracts,
            &[],
            &buffers,
        )
    };

    const STEPS: u64 = 200;
    let mut expected_backend_calls = 0_usize;
    for intent in 1..=STEPS {
        // 1. A fresh intent is new work and reaches the backend exactly once.
        let first = execute(intent).expect("a fresh intent runs");
        expected_backend_calls += 1;
        assert_eq!(
            WATERMARK_EXECUTE_CALLS.load(Ordering::SeqCst),
            expected_backend_calls,
            "intent {intent} did not reach the backend exactly once"
        );

        // 2. A repeat while it is live is the same event, and reaches the backend not at all.
        let live = execute(intent).expect("a live repeat is the original event");
        assert_eq!(live.event.handle, first.event.handle, "intent {intent}");
        assert_eq!(
            WATERMARK_EXECUTE_CALLS.load(Ordering::SeqCst),
            expected_backend_calls,
            "the live repeat of intent {intent} reached the backend"
        );

        // 3. The wait retires the front and raises the domain's watermark.
        execution
            .wait_event(first.event(), 0)
            .expect("the execute settles");

        // 4. The same intent, and every intent below it, is refused before effect.
        for repeated in [intent, intent.saturating_sub(1).max(1), 1] {
            assert!(
                matches!(
                    execute(repeated),
                    Err(PluginRefusal::PluginRefused {
                        function: GroupFunction::Execute,
                        status: Status::BUSY,
                    })
                ),
                "intent {repeated} was not refused at watermark {intent}"
            );
            assert_eq!(
                WATERMARK_EXECUTE_CALLS.load(Ordering::SeqCst),
                expected_backend_calls,
                "the refusal of intent {repeated} was not before effect"
            );
        }

        // 5. One watermark, nothing else, whatever the sequence has done so far.
        let counts = execution.retained_record_counts();
        assert_eq!(
            (
                counts.session_events,
                counts.transport.live,
                counts.transport.pending,
                counts.transport.terminal,
                counts.transport.terminal_index,
                counts.transport.watermarks,
            ),
            (0, 0, 0, 0, 0, 1),
            "the registry kept something after intent {intent}"
        );
        drop(live);
        drop(first);
    }
    assert_eq!(expected_backend_calls, STEPS as usize);

    in_process.owner.close().expect("owner cleanup");
    in_process.host.shutdown().expect("host shutdown");
}
